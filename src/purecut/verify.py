"""Second look at the finished file: is it intact, were the edits made, is anything left?

Results are pass, fail, uncertain, not_run or not_applicable. "pass" means the check found
nothing wrong. It never means the film is guaranteed to be clean, and the report says so.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .adapters.ffmpeg.frames import fit, stream
from .analyzers import language, speech, visual
from .analyzers.scan import scan
from .analyzers.vision import Suite
from .core import edl as edlmod
from .core.lexicon import get_lexicon
from .core.media import FrameTable, MediaInfo, fingerprint, probe
from .core.policy import Policy
from .core.proc import Progress, ffmpeg_base, no_progress, run
from .core.resolve import RenderPlan, build_plan
from .core.timeline import CardItem, merge, overlap, subtract
from .core.workspace import Workspace, read_json, write_json
from .editors import subtitles as subs
from .editors.masks import MaskPainter, box_at

SR = 16000
STATUS = ("fail", "uncertain", "not_run", "pass", "not_applicable")


def verify(
    info: MediaInfo, ws: Workspace, policy: Policy, edl: dict, out_path: str | Path, *, suite: Suite | None = None,
    asr: speech.Transcriber | None = None, rate: float = 2.0, full_decode: bool = True, progress: Progress = no_progress,
) -> dict:  # fmt: skip
    plan = build_plan(edl, info, ws.frames(), policy)
    out = probe(out_path)
    out_ws = Workspace(out, ws.dir / "verify")
    v = _Verifier(info, ws, policy, edl, plan, out, out_ws, progress)
    checks = [v.original(), v.structure(full_decode), v.cuts(), v.blurs(), v.sounds(), v.untouched(), v.subtitles()]
    checks += [v.look_again(suite, rate), v.listen_again(asr)]
    report = {
        "output": str(out.path), "source": info.path, "result": min((c["status"] for c in checks), key=STATUS.index),
        "checks": checks, "statement": policy.data["claims"]["statement"],
        "unresolved": [d["id"] for d in edlmod.unresolved(edl)],
    }  # fmt: skip
    if v.new:
        _store(ws.path("signals", "verify.json"), v.new)
        report["new_findings"] = v.new
    write_json(ws.path("verify.json"), report)
    return report


def _store(path: Path, new: list[dict]) -> None:
    """Kept like any other finding, for the next `purecut plan`. What earlier checks found stays: only its edit keeps it hidden."""
    kept = read_json(path)["signals"] if path.is_file() else []

    def known(s: dict) -> bool:
        return any(k["label"] == s["label"] and ("regions" in k) == ("regions" in s) and k.get("audio_track") == s.get("audio_track")
                   and abs(k["start"] - s["start"]) < 0.3 and abs(k["end"] - s["end"]) < 0.3 for k in kept)  # fmt: skip

    write_json(path, {"version": "1.0", "source": {"provider": "verify"}, "signals": kept + [s for s in new if not known(s)]})


def _check(name: str, problems: list[str], what: str, *, unsure: Iterable[str] = (), **data) -> dict:
    unsure = list(unsure)
    status = "fail" if problems else "uncertain" if unsure else "pass"
    return {"check": name, "status": status, "detail": what, **({"problems": problems + unsure} if problems or unsure else {}), **data}


def _skip(name: str, status: str, why: str) -> dict:
    return {"check": name, "status": status, "detail": why}


def _pick(items: list, n: int) -> list:
    return items if len(items) <= n else [items[round(k)] for k in np.linspace(0, len(items) - 1, n)]


class _Verifier:
    def __init__(self, info, ws, policy, edl, plan: RenderPlan, out: MediaInfo, out_ws: Workspace, progress):
        self.info, self.ws, self.policy, self.edl, self.plan, self.out, self.progress = info, ws, policy, edl, plan, out, progress
        self.src_frames: FrameTable = ws.frames()
        self.out_ws, self.out_frames = out_ws, out_ws.frames()
        self.new: list[dict] = []
        self.pcm: dict[tuple[str, int], np.ndarray] = {}
        self.blocks: list[tuple[int, int, int]] = []  # (first output frame, first source frame, count)
        pos, fps = 0, float(self.src_frames.fps)
        for item in plan.timeline.items:
            n = round(item.duration * fps) if isinstance(item, CardItem) else item.f1 - item.f0
            if not isinstance(item, CardItem):
                self.blocks.append((pos, item.f0, n))
            pos += n
        self.expected_frames = pos

    # --- helpers ---

    def out_index(self, f: int) -> int | None:
        return next((o + f - s for o, s, n in self.blocks if s <= f < s + n), None)

    def pictures(self, f: int) -> tuple[np.ndarray, np.ndarray] | None:
        """The same moment in the source and in the output, small and grey."""
        o = self.out_index(f)
        if o is None or o >= len(self.out_frames):
            return None
        size = fit(self.info, 480)
        a, b = _frame(self.info, self.src_frames, f, size), _frame(self.out, self.out_frames, o, size)
        return None if a is None or b is None else (a, b)

    def sound(self, which: str, track: int) -> np.ndarray:
        """Mono 16 kHz. For the output, track is the position among the tracks that were kept."""
        if (which, track) not in self.pcm:
            m, w = (self.info, self.ws) if which == "source" else (self.out, self.out_ws)
            self.pcm[which, track] = speech.extract_pcm(m, m.audio[track], w)
        return self.pcm[which, track]

    def kept_tracks(self) -> list[tuple[int, int]]:
        return [(t, k) for k, t in enumerate(self.plan.audio_tracks) if k < len(self.out.audio)]

    @property
    def shift(self) -> float:
        """Constant offset a muxer may add to every stream."""
        t = self.plan.timeline.to_output(self.src_frames.time(self.blocks[0][1])) if self.blocks else 0.0
        return self.out_frames.time(0) - (t or 0.0)

    def _due(self, s: int, n: int) -> np.ndarray:
        """When n pictures from source frame s on have to appear. The first one may lie just before zero."""
        first = max(0.0, self.src_frames.time(s))
        return self.plan.timeline.to_output(first) + self.src_frames.times[s : s + n] - first

    # --- checks ---

    def original(self) -> dict:
        st = Path(self.info.path).stat()
        same = st.st_size == self.edl["source"].get("size", st.st_size) and fingerprint(self.info.path) == self.edl["source"]["fingerprint"]
        return _check("original_unchanged", [] if same else ["The source file is not the one the edit list was made for"], "Size and content fingerprint")

    def structure(self, full: bool) -> dict:
        problems, unsure = [], []
        if len(self.out_frames) != self.expected_frames:
            problems.append(f"{len(self.out_frames)} frames in the output, {self.expected_frames} expected")
        elif self.blocks:
            # Every frame at the time the plan gives it, apart from a shift the container gives to all streams.
            late = np.concatenate([self.out_frames.times[o : o + n] - self._due(s, n) for o, s, n in self.blocks])
            worst = float(np.abs(late - np.median(late)).max())
            if worst > 0.6 / float(self.src_frames.fps):
                problems.append(f"Pictures appear up to {worst * 1000:.0f} ms away from their time")
        want = self.plan.timeline.duration
        for a in self.out.audio:
            pass_len = len(self.sound("output", a.ordinal)) / SR
            source_len = max((len(self.sound("source", t)) / SR for t, k in self.kept_tracks() if k == a.ordinal), default=0.0)
            missing = min(want, source_len - (self.info.duration - want)) - pass_len
            if missing > 0.25:
                problems.append(f"Audio track {a.ordinal} ends {missing:.2f} s early")
        if len(self.out.audio) != len(self.plan.audio_tracks):
            problems.append(f"{len(self.out.audio)} audio tracks, {len(self.plan.audio_tracks)} expected")
        if full:
            self.progress("verify", 0.1, "decoding the whole output")
            err = run(ffmpeg_base() + ["-i", self.out.path, "-map", "0:v:0", "-map", "0:a?", "-fps_mode", "passthrough",
                                       "-enc_time_base:v", "1:90000", "-f", "null", "-"], check=False)
            lines = [x for x in err.stderr.splitlines() if x.strip()]
            if err.returncode or lines:
                # The same complaint about the source means it was there before.
                (problems if err.returncode else unsure).append(f"Decoder messages: {'; '.join(lines[:3])}")
        return _check("playable", problems, "Frame count, track lengths" + (", complete decode" if full else ""), unsure=unsure)

    def cuts(self) -> dict:
        if not self.plan.removed:
            return _skip("cuts", "not_applicable", "Nothing was removed")
        problems, edges = [], []
        for (_, s, n), (_, s2, _) in zip(self.blocks, self.blocks[1:]):
            edges += [s + n - 1, s2]
        for f in _pick(edges, 24):
            pair = self.pictures(f)
            if pair is None or _difference(*pair) > 9.0:
                problems.append(f"The picture next to the cut at {clock(self.src_frames.time(f))} is not the expected one")
        return _check("cuts", problems, f"{len(self.plan.removed)} cut(s): last picture before and first after each")

    def blurs(self) -> dict:
        ops = [op for op in self.plan.blurs if any(self.out_index(self.src_frames.index_shown_at(t)) is not None for t in (op.start, (op.start + op.end) / 2))]
        if not ops:
            return _skip("blurs", "not_applicable", "No blur")
        problems, checked = [], 0
        self.progress("verify", 0.3, "checking blurred areas")
        for op in _pick(ops, 40):
            for t in np.linspace(op.start + 0.02, max(op.start + 0.02, op.end - 0.06), 4):
                f = self.src_frames.index_shown_at(float(t))
                pair = self.pictures(f)
                if pair is None:
                    continue
                now = self.src_frames.time(f)
                live = [r for r in op.regions if r.get("start", 0) <= now <= r.get("end", 1e9)]
                for box in [box_at(r, now) for r in live] if op.regions else [(0, 0, 1, 1)]:
                    left = _detail_left(*pair, box)
                    checked += 1
                    if left is not None and left > 0.45:
                        problems.append(f"{op.decision}: {left:.0%} of the detail is still visible at {clock(now)}")
        return _check("blurs", problems, f"{checked} places inside {len(ops)} blurred range(s)")

    def sounds(self) -> dict:
        ops = [op for op in self.plan.audio if self.plan.timeline.to_output((op.start + op.end) / 2) is not None]
        if not ops:
            return _skip("mutes", "not_applicable", "No sound was edited")
        problems, unsure = [], []
        for op in ops:
            for t, k in self.kept_tracks():
                if not op.applies_to(t) or op.channels == "center":
                    continue
                a, b = op.start + 0.03, op.end - 0.03
                left = self._similar(t, k, a, b)
                if left is not None and left > 0.35:
                    (problems if left > 0.6 else unsure).append(f"{op.decision}: the original sound may still be audible at {clock(op.start)} ({left:.0%} alike)")
        return _check("mutes", problems, f"{len(ops)} muted or beeped range(s) no longer resemble the original", unsure=unsure)

    def untouched(self) -> dict:
        """Places without edits must match the source in picture and sound, and stay in sync."""
        busy = merge([(o.start - 0.5, o.end + 0.5) for o in [*self.plan.blurs, *self.plan.audio]] + [(a - 0.5, b + 0.5) for a, b in self.plan.removed])
        free = [r for r in subtract([(0.0, self.src_frames.end)], busy) if r[1] - r[0] > 1.6]
        points = _pick([float(t) for a, b in free for t in np.arange(a + 0.8, b - 0.79, max(1.0, (b - a) / 6))], 14)
        problems, lags = [], []
        for t in points:
            pair = self.pictures(self.src_frames.index_shown_at(t))
            if pair is None or _difference(*pair) > 6.0:
                problems.append(f"The picture at {clock(t)} differs from the source")
            for track, k in self.kept_tracks():
                lag = self._lag(track, k, t)
                if lag is not None:
                    lags.append(lag)
        if lags and max(map(abs, lags)) > 0.030:
            problems.append(f"Sound is off by up to {max(lags, key=abs) * 1000:.0f} ms")
        return _check("untouched_parts", problems, f"{len(points)} unedited places compared", max_sync_error_ms=round(1000 * max(map(abs, lags), default=0.0), 1))

    def _segment(self, track: int, k: int, a: float, b: float) -> tuple[np.ndarray, np.ndarray] | None:
        t = self.plan.timeline.to_output(a)
        if t is None:
            return None
        x = np.asarray(self.sound("source", track)[round(a * SR) : round(b * SR)], np.float32)
        t += self.shift
        y = np.asarray(self.sound("output", k)[max(0, round(t * SR)) : round(t * SR) + len(x)], np.float32)
        return (x, y) if len(x) == len(y) and len(x) > SR // 50 else None

    def _similar(self, track: int, k: int, a: float, b: float) -> float | None:
        """Largest normalised correlation within ±15 ms: 1 means the original sound is still there."""
        pair = self._segment(track, k, a, b)
        if pair is None or float(np.abs(pair[0]).max()) < 150:
            return None
        x, y = (v - v.mean() for v in pair)
        n, best = SR * 15 // 1000, 0.0
        for d in range(-n, n + 1, 4):
            p, q = (x[d:], y[: len(y) - d]) if d >= 0 else (x[:d], y[-d:])
            if len(p) > 200:
                best = max(best, abs(float(p @ q)) / (float(np.linalg.norm(p) * np.linalg.norm(q)) + 1e-6))
        # A quiet leftover does not matter even if its shape matches.
        loud = float(np.sqrt((y**2).mean()) / (np.sqrt((x**2).mean()) + 1e-6))
        return best if loud > 0.12 else best * loud

    def _lag(self, track: int, k: int, t: float) -> float | None:
        pair = self._segment(track, k, t - 0.5, t + 0.5)
        if pair is None or float(np.sqrt((pair[0] ** 2).mean())) < 60:
            return None
        x, y = (v - v.mean() for v in pair)
        n = 2 * len(x)
        c = np.fft.irfft(np.fft.rfft(y, n) * np.conj(np.fft.rfft(x, n)), n)
        c = np.concatenate([c[-SR // 4 :], c[: SR // 4]])
        if c.max() < 0.5 * np.linalg.norm(x) * np.linalg.norm(y):
            return None  # not the same sound: reported by the picture or mute checks
        return (int(c.argmax()) - SR // 4) / SR

    def subtitles(self) -> dict:
        lexicon = get_lexicon(self.policy.languages, self.plan.terms)
        files = [subs.extract(self.out, s, self.out_ws.path("tmp", "x").parent) for s in self.out.subtitles if s.text_based]
        files += [subs.load_file(p) for p in self.out.sidecars]
        if not files:
            return _skip("subtitles", "not_applicable", "No readable subtitles in the output")
        problems = []
        for f in files:
            rows = subs.scan(f, lexicon)
            if rows:
                problems.append(f"{f.source}: {len(rows)} cue(s) still contain profanity")
            late = [e for e in f.subs if e.start / 1000 > self.plan.timeline.duration + 1.0]
            if late:
                problems.append(f"{f.source}: {len(late)} cue(s) after the end of the video")
        return _check("subtitles", problems, f"{len(files)} track(s) read again")

    def look_again(self, suite: Suite | None, rate: float) -> dict:
        name = "second_look"
        if suite is None or not suite.frame_models:
            return _skip(name, "not_run", "No picture model was used. purecut doctor shows what is missing")
        self.progress("verify", 0.5, "looking at the output again")
        seen = scan(self.out, self.out_frames, self.out_ws, suite.frame_models, rate, self.progress)
        samples = visual.labelled(seen["samples"], suite)
        decided = [(d["start"] - 0.6, d["end"] + 0.6) for d in self.edl["decisions"] if d["status"] in ("rejected", "pending")]
        edited = [(op.start - 0.6, op.end + 0.6) for op in self.plan.blurs] + [(s - 0.6, e + 0.6) for s, e in self.plan.removed]
        strong = []
        for rule in visual.RULES:
            found = [(a, b, values, False) for a, b, values in visual.ranges(samples, rule, seen["shots"], 1 / rate)]
            if rule.label == "nudity" and suite.nsfw:
                # Blurred skin still looks like skin to the model, so only what is not blurred counts.
                found = [r for f in found for r in self._visible(suite, rule, *f[:3])]
            for a, b, values, beside in found:
                src = [self.plan.timeline.to_source(max(0.0, t - self.shift)) for t in (a, (a + b) / 2, b)]
                if src[1] is None:
                    continue
                s, e = src[0] if src[0] is not None else src[1], src[2] if src[2] is not None else src[1]
                score = visual.confidence(rule, values)
                if any(overlap((s, e), x) >= 0.6 * (e - s) for x in decided):
                    continue  # somebody decided about it, or it is already on the review list
                if rule.label != "nudity" and any(overlap((s, e), x) > 0 for x in edited):
                    continue
                if score >= next(r for r in self.policy.rules if rule.label in r["labels"])["thresholds"]["review"]:
                    strong.append(f"{rule.label} {score:.2f} at {clock(s)}{' outside the blurred area' if beside else ''}")
                    s, e = round(s, 3), round(max(e, s + 0.1), 3)
                    whole = {"regions": [{"shape": "rect", "tracked": True, "keyframes": [{"t": s, "box": [0, 0, 1, 1]}]}]} if beside else {}
                    self.new.append({"label": rule.label, "start": s, "end": e, "score": score, "modality": "visual", "provider": "verify", **whole})
        return _check(name, [], f"{len(samples)} pictures of the output scored again", unsure=strong)

    def _visible(
        self, suite: Suite, rule: visual.Rule, a: float, b: float, values: list[float], step: float = 0.25
    ) -> list[tuple[float, float, list[float], bool]]:
        """The parts of [a, b) of the output where the model finds something in the picture that no blur covers.

        Each with its scores, and whether a blur was there but too small."""
        size = fit(self.out, visual.WIDTH)
        painter = MaskPainter(self.plan.blurs, size, float(self.src_frames.fps))
        rows, asked = [], []
        for n, f in enumerate(stream(self.out, size=size, start=a, duration=b - a, fps=1 / step)):
            t = self.plan.timeline.to_source(max(0.0, a + n * step - self.shift))
            if t is None:
                continue
            hidden = painter.paint(self.src_frames.time(self.src_frames.index_shown_at(t))) >= 128
            rows.append((a + n * step, bool(hidden.any())))
            asked.append(np.where(hidden[..., None], np.uint8(127), f))
        out, run = [], []
        for (t, beside), row in [*zip(rows, suite.nsfw.scores(asked) if asked else []), ((b, False), {})]:
            v = visual.raw_score(row, rule.label)
            if v >= rule.stay:
                run.append((t, v, beside))
                continue
            if run and max(v for _, v, _ in run) >= rule.enter:
                out.append((max(a, run[0][0] - step), min(b, run[-1][0] + step), [v for _, v, _ in run], any(x for *_, x in run)))
            run = []
        return out if out or any(beside for _, beside in rows) else [(a, b, values, False)]

    def listen_again(self, asr: speech.Transcriber | None) -> dict:
        name = "second_listening"
        if not self.out.audio:
            return _skip(name, "not_applicable", "No audio")
        if asr is None:
            return _skip(name, "not_run", "No speech recognition model was used. purecut doctor shows what is missing")
        lexicon = get_lexicon(self.policy.languages, self.plan.terms)
        analysis = self.ws.path("analysis.json")
        spoken = read_json(analysis)["options"].get("language") if analysis.is_file() else None
        problems, unsure = [], []
        used = set()
        for track, k in self.kept_tracks():
            heard = speech.transcribe_track(self.out, self.out.audio[k], self.out_ws, asr, spoken, self.progress)
            used.add(heard["provider"])
            if heard.get("sounds_like"):
                unsure.append(f"track {track} sounds like '{heard['sounds_like']}', but was listened to as '{heard['language']}'")
            elif language.lang2(heard["language"]) not in language.WORD_LISTS and heard["cues"]:
                unsure.append(f"track {track} is in '{heard['language']}', for which there is no word list")
            left = self._profanity_left(heard, track, k, lexicon)
            # The same model misses the same words twice, so a different one listens too. It alone never fails the check.
            other = asr.other(language.lang2(heard["language"])) if isinstance(asr, speech.Ears) else None
            if other:
                second = speech.transcribe_track(self.out, self.out.audio[k], self.out_ws, other, language.lang2(heard["language"]), self.progress)
                used.add(second["provider"])
                more = self._profanity_left(second, track, k, lexicon)
                left += [(s, "only the second model heard it") for s, _ in more if not any(overlap((s["start"], s["end"]), (o["start"], o["end"])) > 0 for o, _ in left)]
            for s, doubt in left:
                text = f"{s['evidence']['masked']} heard at {clock(s['start'])} (track {track}{', ' + doubt if doubt else ''})"
                (problems if s["score"] >= 0.85 and not doubt else unsure).append(text)
                self.new.append(s)
        return _check(name, problems, f"Output transcribed again with {', '.join(sorted(used)) or asr.id}", unsure=unsure)

    def _profanity_left(self, heard: dict, track: int, k: int, lexicon) -> list[tuple[dict, str]]:
        """Signals in source time for words that no sound edit covers."""
        out = []
        for s in language.spoken({**heard, "track": track}, lexicon, self.sound("output", k)):
            a, b = (self.plan.timeline.to_source(max(0.0, x - self.shift)) for x in (s["start"], s["end"]))
            if a is None or s["score"] < self.policy.rule("R6")["thresholds"]["review"]:
                continue
            b = b if b is not None and b > a else a + 0.3
            if any(op.applies_to(track) and overlap((a, b), (op.start, op.end)) >= 0.5 * (b - a) for op in self.plan.audio):
                # Recognisers guess beeped words from context; the mute check already compared the sound itself.
                continue
            evidence = {**{x: y for x, y in s["evidence"].items() if x not in ("prev_end", "next_start")}, "timing": "word"}
            out.append(({**s, "id": f"verify-{track}-{a:.2f}", "start": round(a, 3), "end": round(b, 3), "provider": f"verify:{heard['provider']}", "evidence": evidence}, ""))
        return out


def clock(t: float) -> str:
    return f"{int(t // 3600)}:{int(t // 60 % 60):02d}:{t % 60:05.2f}"


def _frame(info: MediaInfo, table: FrameTable, f: int, size: tuple[int, int]) -> np.ndarray | None:
    begin = table.begin(f)
    raw = run(ffmpeg_base() + [*begin.seek, "-i", info.path, "-map", f"0:{info.video.index}", "-frames:v", "1", "-an", "-sn",
                               "-vf", f"{begin.take(1)},scale={size[0]}:{size[1]}:flags=area,format=gray", "-f", "rawvideo", "pipe:1"], binary=True).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(size[1], size[0]) if len(raw) == size[0] * size[1] else None


def _difference(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def _detail_left(a: np.ndarray, b: np.ndarray, box) -> float | None:
    """Share of the fine detail inside the box that survived. None when there was none to begin with."""
    h, w = a.shape
    x0, y0, x1, y1 = (int(np.clip(v, 0, m)) for v, m in ((box[0] * w, w), (box[1] * h, h), ((box[0] + box[2]) * w, w), ((box[1] + box[3]) * h, h)))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    p, q = (v[y0:y1, x0:x1].astype(np.float32) for v in (a, b))
    fine = [v - cv2.GaussianBlur(v, (0, 0), 2.5) for v in (p, q)]
    before, after = (float(np.sqrt((v**2).mean())) for v in fine)
    return after / before if before > 1.5 else None
