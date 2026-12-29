"""Second look at the finished file: is it intact, were the edits made, is anything left?

Results are pass, fail, uncertain, not_run or not_applicable. "pass" means the check found
nothing wrong. It never means the film is guaranteed to be clean, and the report says so.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable

import cv2
import numpy as np

from .adapters.ffmpeg.frames import fit, stream
from .analyzers import evidence, language, speech, visual
from .analyzers.scan import Piece, cut_up, remembered, same_picture, scan, stepping
from .analyzers.vision import Suite
from .core import edl as edlmod
from .core.lexicon import get_lexicon
from .core.media import EDGE, FrameTable, MediaInfo, fingerprint, probe
from .core.policy import Policy
from .core.proc import Progress, ffmpeg_base, no_progress, run
from .core.resolve import RenderPlan, build_plan
from .core.timeline import CardItem, merge, overlap, subtract
from .core.workspace import Workspace, read_json, stable_hash, write_json
from .editors import subtitles as subs
from .editors.audio import CENTER
from .editors.masks import MaskPainter, box_at

SR = 16000
# How much of the shapes a blur may leave. Measured on 60 pictures of a film: 6 to 12% are normal for the blur of this version and
# 22% the most, while 36 to 47% are normal for one with 32 cells across, in which people still recognise a scene.
SHAPE, SHAPE_LEFT = 0.08, 0.23
STATUS = ("fail", "uncertain", "not_run", "pass", "not_applicable")


def verify(
    info: MediaInfo, ws: Workspace, policy: Policy, edl: dict, out_path: str | Path, *, suite: Suite | None = None,
    asr: speech.Transcriber | None = None, rate: float = 2.0, full_decode: bool = True, fresh: bool = False, audit_samples: int = 0, audit_tiles: int = 0, progress: Progress = no_progress,
) -> dict:  # fmt: skip
    """`fresh`: score every picture of the output again, also those that are the same as in the source."""
    plan = build_plan(edl, info, ws.frames(), policy)
    out = probe(out_path)
    out_ws = Workspace(out, ws.dir / "verify")
    v = _Verifier(info, ws, policy, edl, plan, out, out_ws, progress)
    checks = [v.original(), v.structure(full_decode), v.cuts(), v.blurs(), v.sounds(), v.untouched(), v.subtitles()]
    checks += [v.look_again(suite, rate, fresh), v.listen_again(asr)]
    if audit_samples:
        checks.append(v.audit(suite, audit_samples))
    if audit_tiles:
        checks.append(v.audit(suite, audit_tiles, tiles=True))
    report = {
        "output_fingerprint": out.fingerprint, "edl_hash": stable_hash(edl, 64),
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
        self.cards: list[tuple[int, int]] = []  # (first output frame, count)
        pos, fps = 0, float(self.src_frames.fps)
        for item in plan.timeline.items:
            n = round(item.duration * fps) if isinstance(item, CardItem) else item.f1 - item.f0
            if isinstance(item, CardItem):
                self.cards.append((pos, n))
            else:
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

    def _pairs(self, requests):
        """Compare source and output in small batches, preserving request order."""
        size = fit(self.info, 480)
        for group in _groups(requests):
            mapped = {f: o for f, _ in group if (o := self.out_index(f)) is not None and o < len(self.out_frames)}
            source = _frames(self.info, self.src_frames, list(mapped), size)
            output = _frames(self.out, self.out_frames, list(mapped.values()), size)
            pairs = {f: (source[f], output[o]) for f, o in mapped.items() if f in source and o in output}
            for f, item in group:
                yield f, item, pairs.get(f)

    def sound(self, which: str, track: int, center: bool = False) -> np.ndarray:
        """Mono 16 kHz. For the output, track is the position among the tracks that were kept."""
        key = (which + "_center" if center else which, track)
        if key not in self.pcm:
            m, w = (self.info, self.ws) if which == "source" else (self.out, self.out_ws)
            self.pcm[key] = speech.extract_pcm(m, m.audio[track], w, center=center)
        return self.pcm[key]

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
        painter = MaskPainter(self.plan.blurs, fit(self.info, 480), float(self.src_frames.fps))
        checked = hidden = 0
        for f, _, pair in self._pairs([(f, None) for f in _pick(edges, 24)]):
            if pair is not None:
                mask = painter.paint(self.src_frames.time(f), self.src_frames.time(f + 1))
                visible = cv2.dilate(mask, np.ones((5, 5), np.uint8)) == 0
                if not visible.any():
                    hidden += 1
                    continue  # checked as a blur, not a match to an unedited picture
                pair = tuple(p[visible] for p in pair)
                checked += 1
            if pair is None or _difference(*pair) > 9.0:
                problems.append(f"The picture next to the cut at {clock(self.src_frames.time(f))} is not the expected one")
        return _check("cuts", problems, f"{len(self.plan.removed)} cut(s), {checked} edge pictures compared, {hidden} fully masked")

    def blurs(self) -> dict:
        ops = [op for op in self.plan.blurs if subtract([(op.start, op.end)], self.plan.removed)]
        if not ops:
            return _skip("blurs", "not_applicable", "No blur")
        problems, unsure, checked = [], [], 0
        self.progress("verify", 0.3, "checking blurred areas")
        requests = []
        for op in ops:
            shown = subtract([(op.start, op.end)], self.plan.removed)
            if op.regions:
                covered = [(r.get("start", op.start), r.get("end", op.end)) for r in op.regions]
                for a, b in subtract(shown, covered):
                    if b - a > 0.001:
                        unsure.append(f"{op.decision}: no mask specified from {clock(a)} to {clock(b)}")
            frames = set()
            for a, b in shown:
                first, stop = self.src_frames.span(a, b)
                # A time rounded just past a picture's edge does not reach into it: the mask painter leaves the same slack.
                mine = [f for f in range(first, stop) if min(b, self.src_frames.time(f + 1)) - max(a, self.src_frames.time(f)) > EDGE]
                frames.update(_pick(mine, 4))
            requests.extend((f, op) for f in sorted(frames))
        # Decode nearby targets once, even when several masks share them.
        requests.sort(key=lambda request: request[0])
        for f, op, pair in self._pairs(requests):
            now = self.src_frames.time(f)
            if pair is None:
                unsure.append(f"{op.decision}: could not check blur at {clock(now)}")
                continue
            live = [r for r in op.regions if r.get("start", 0) < self.src_frames.time(f + 1) and now < r.get("end", 1e9)]
            for box in [box_at(r, now) for r in live] if op.regions else [(0, 0, 1, 1)]:
                left, shape = _detail_left(*pair, box), _detail_left(*pair, box, SHAPE)
                checked += 1
                if left is not None and left > 0.45:
                    problems.append(f"{op.decision}: {left:.0%} of the detail is still visible at {clock(now)}")
                elif shape is not None and shape > SHAPE_LEFT:
                    unsure.append(f"{op.decision}: too soft a blur at {clock(now)}, shapes can still be recognised ({shape:.0%} of them left)")
        return _check("blurs", problems, f"{checked} places inside {len(ops)} blurred range(s)", unsure=unsure)

    def sounds(self) -> dict:
        problems, unsure, checked = [], [], 0
        timeline = self.plan.timeline
        # Each surviving piece has its own output offset. Cards may replay removed audio.
        spans = []
        for item, pos in zip(timeline.items, timeline.starts):
            if isinstance(item, CardItem):
                if item.audio:
                    a, b = item.audio
                    spans.append((a, min(b, a + item.duration), pos))
            else:
                spans.append((item.start, item.end + (timeline.tail if item is timeline.items[-1] else 0), pos))
        for op in self.plan.audio:
            for t, k in self.kept_tracks():
                if not op.applies_to(t):
                    continue
                for start, end, pos in spans:
                    a, b = max(start, op.start), min(end, op.end)
                    if b <= a:
                        continue
                    where = f"{op.decision} track {t} at {clock(a)}"
                    center = op.channels == "center"
                    if center and (getattr(self.out.audio[k], "layout", "") not in CENTER or self.info.audio[t].layout not in CENTER):
                        unsure.append(f"{where}: mono comparison cannot isolate the center channel")
                        continue
                    pad = min(0.03, (b - a) / 5)
                    left = self._similar(t, k, a + pad, b - pad, pos + (a - start) + pad, center=center)
                    if left is None:
                        unsure.append(f"{where}: too short, quiet or incomplete for comparison")
                        continue
                    checked += 1
                    if left > 0.35:
                        (problems if left > 0.6 else unsure).append(f"{where}: the original sound may still be audible ({left:.0%} alike)")
        if not checked and not unsure:
            return _skip("mutes", "not_applicable", "No sound edit on retained audio")
        return _check("mutes", problems, f"{checked} muted or beeped track intervals compared", unsure=unsure)

    def untouched(self) -> dict:
        """Places without edits must match the source in picture and sound, and stay in sync."""
        busy = merge([(o.start - 0.5, o.end + 0.5) for o in [*self.plan.blurs, *self.plan.audio]] + [(a - 0.5, b + 0.5) for a, b in self.plan.removed])
        free = [r for r in subtract([(0.0, self.src_frames.end)], busy) if r[1] - r[0] > 1.6]
        points = _pick([float(t) for a, b in free for t in np.arange(a + 0.8, b - 0.79, max(1.0, (b - a) / 6))], 14)
        problems, lags = [], []
        requests = [(self.src_frames.index_shown_at(t), t) for t in points]
        for _, t, pair in self._pairs(requests):
            if pair is None or _difference(*pair) > 6.0:
                problems.append(f"The picture at {clock(t)} differs from the source")
            for track, k in self.kept_tracks():
                lag = self._lag(track, k, t)
                if lag is not None:
                    lags.append(lag)
        if lags and max(map(abs, lags)) > 0.030:
            problems.append(f"Sound is off by up to {max(lags, key=abs) * 1000:.0f} ms")
        return _check("untouched_parts", problems, f"{len(points)} unedited places compared", max_sync_error_ms=round(1000 * max(map(abs, lags), default=0.0), 1))

    def _segment(self, track: int, k: int, a: float, b: float, output: float | None = None, *, center=False) -> tuple[np.ndarray, np.ndarray] | None:
        t = self.plan.timeline.to_output(a) if output is None else output
        if t is None:
            return None
        x = np.asarray(self.sound("source", track, center)[round(a * SR) : round(b * SR)], np.float32)
        t += self.shift
        y = np.asarray(self.sound("output", k, center)[max(0, round(t * SR)) : round(t * SR) + len(x)], np.float32)
        return (x, y) if len(x) == len(y) and len(x) > SR // 50 else None

    def _similar(self, track: int, k: int, a: float, b: float, output: float, *, center=False) -> float | None:
        """Largest normalised correlation within ±15 ms: 1 means the original sound is still there."""
        pair = self._segment(track, k, a, b, output, center=center)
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

    def audit(self, suite: Suite | None, budget: int, *, tiles: bool = False) -> dict:
        """A separate sample of actual output pixels, independent of proposals and cached scores."""
        name = "tile_audit" if tiles else "sample_audit"
        if not suite or not suite.levels:
            return _skip(name, "not_run", "Sample audit requires the local nsfw-levels model")
        if not 1 <= budget <= 1000:
            raise ValueError("Expected 1 to 1000 audit samples")
        # Offset each stratum from its midpoint to avoid a regular scan on whole seconds.
        frames, shift = self.out_frames, self.shift
        start = frames.time(0)
        phase = 0.81 if tiles else 0.37
        targets = [frames.index_shown_at(start + (i + phase) * (frames.end - start) / budget) for i in range(budget)]
        indices = sorted(set(targets))
        size = fit(self.out, 960 if tiles else 640)
        unsure, observations = [], []
        for offset in range(0, len(indices), 4):
            batch = indices[offset : offset + 4]
            pictures = []
            for f in batch:
                picture = _frames(self.out, frames, [f], size, rgb=True).get(f)
                if picture is None:
                    unsure.append(f"Could not decode output at {clock(frames.time(f))}")
                elif tiles:
                    # Overlap by 20% so a small target on the centre line stays intact.
                    h, w = picture.shape[:2]
                    dh, dw = (3 * h + 4) // 5, (3 * w + 4) // 5
                    for y in (0, h - dh):
                        for x in (0, w - dw):
                            pictures.append((f, [x / w, y / h, dw / w, dh / h], picture[y:y + dh, x:x + dw]))
                else:
                    pictures.append((f, None, picture))
            scored = []
            for i in range(0, len(pictures), 4):
                group = pictures[i:i + 4]
                scores = suite.levels.scores([pic for _, _, pic in group])
                if len(scores) != len(group):
                    unsure.append("Incomplete model response")
                    continue
                scored.extend(zip(group, scores))
            for (f, box, _), row in scored:
                t = frames.time(f)
                src = self.plan.timeline.to_source(max(0.0, t - shift))
                medium, high = row.get("medium"), row.get("high")
                if not all(isinstance(v, (int, float, np.number)) and 0 <= v <= 1 for v in (medium, high)):
                    unsure.append(f"Invalid model score at output {clock(t)}")
                    continue
                score = float(medium) + float(high)
                if score > 1.0001:
                    unsure.append(f"Inconsistent probabilities at output {clock(t)}")
                    continue
                observations.append({"output": t, "source": src, "medium": float(medium), "high": float(high)})
                if box is not None:
                    observations[-1]["box"] = box
                if score >= 0.5:
                    where = clock(src) if src is not None else "story card"
                    unsure.append(f"Possible residual nudity at output {clock(t)} (source {where}, model score {score:.2f})")
            self.progress("audit", (offset + len(batch)) / len(indices), "independent output samples")
        return _check(name, [], f"{len(observations)} output views checked outside the proposal pipeline",
                      unsure=unsure, model=suite.levels.id, observations=observations)

    def _reuse(self, suite: Suite, rate: float) -> dict:
        """How to look at the output without scoring the same picture twice: the frames that also were looked at in the source,
        and what was found there. Every picture is compared first, and nothing is taken over for the time of a blur."""
        step = stepping(self.out_frames, rate)
        stored = remembered(self.info, self.src_frames, self.ws, suite.frame_models, rate) if step == stepping(self.src_frames, rate) else None
        if stored is None or len(self.out_frames) != self.expected_frames:
            return {}
        fps, pieces = float(self.out_frames.fps), []
        for o, s, n in self.blocks:
            first = o + -s % step
            pieces += cut_up(o, o + n, first if first < o + n else o, step, fps)
        for o, n in self.cards:
            pieces += cut_up(o, o + n, o, step, fps)

        def known(o: int, picture: np.ndarray) -> dict | None:
            s = next((s + o - a for a, s, n in self.blocks if a <= o < a + n), None)
            old = stored.get(s) if s is not None and not self._blurred(self.src_frames.time(s), self.src_frames.time(s)) else None
            return old if old is not None and same_picture(old["miniature"], picture) else None

        return {"pieces": sorted(pieces, key=lambda p: p.f0), "known": known}

    def _blurred(self, a: float, b: float) -> bool:
        return any(op.start - 0.1 <= b and a <= op.end + 0.1 for op in self.plan.blurs)

    def _known_looks(self, spot: visual.Spot) -> list[dict] | None:
        """The careful looks of the analysis at a spot without any edit."""
        a, b = (self.plan.timeline.to_source(max(0.0, t - self.shift)) for t in (spot.start + 0.01, spot.end - 0.01))
        path = self.ws.path("careful.json")
        if a is None or b is None or abs(b - a - (spot.end - spot.start - 0.02)) > 0.01 or self._blurred(a, b) or not path.is_file():
            return None
        self.looks = self.looks if self.looks is not None else read_json(path)
        return [{**r, "t": round(r["t"] - a + spot.start + 0.01, 4)} for r in self.looks if a - 0.3 <= r["t"] <= b + 0.3] or None

    def _lookalikes(self) -> list[tuple[float, float]]:
        """Where the analysis looked closely at a wound and found something harmless. The quick look of this check cannot know better."""
        path = self.ws.path("signals", "visual.json")
        found = read_json(path)["signals"] if path.is_file() else []
        return [(s["start"] - 0.6, s["end"] + 0.6) for s in found if str(s.get("id", "")).startswith("v-alike-")]

    looks: list[dict] | None = None

    def look_again(self, suite: Suite | None, rate: float, fresh: bool) -> dict:
        name = "second_look"
        if suite is None or not suite.frame_models:
            return _skip(name, "not_run", "No picture model was used. purecut doctor shows what is missing")
        self.progress("verify", 0.5, "looking at the output again")
        reuse = {} if fresh else self._reuse(suite, rate)
        if fresh:
            # A prior verification can have populated both levels of the output cache,
            # including scores copied from the source. Keep those files intact.
            with TemporaryDirectory(dir=self.out_ws.dir) as folder:
                scratch = Workspace(self.out, folder)
                self.out_frames.save(scratch._frames_path())
                seen = scan(self.out, self.out_frames, scratch, suite.frame_models, rate, self.progress)
                samples = visual.confirmed(self.out, scratch, seen, suite, self.progress)
        else:
            seen = scan(self.out, self.out_frames, self.out_ws, suite.frame_models, rate, self.progress, **reuse)
            samples = visual.confirmed(self.out, self.out_ws, seen, suite, self.progress, **({"known": self._known_looks} if reuse else {}))
        decided = {}
        for d in self.edl["decisions"]:
            if d["status"] in ("rejected", "pending"):
                decided.setdefault(d["category"], []).append((d["start"], d["end"]))
        harmless = self._lookalikes()
        edited = [(op.start - 0.6, op.end + 0.6) for op in self.plan.blurs] + [(s - 0.6, e + 0.6) for s, e in self.plan.removed]
        strong = self._recognised(visual.labelled(seen["samples"], suite))
        for left in visual.explicit_scenes(seen, samples):  # a whole scene that is still there is the worst thing to miss
            s, e = (self.plan.timeline.to_source(max(0.0, t - self.shift)) for t in (left["start"] + 0.05, left["end"] - 0.05))
            if s is None or e is None or e <= s or any(overlap((s, e), x) >= 0.6 * (e - s) for x in decided.get("explicit_sex", [])):
                continue
            if left["score"] >= self.policy.rule_for("explicit_sex")["thresholds"]["review"]:
                strong.append(f"explicit_sex {left['score']:.2f} at {clock(s)}")
                self.new.append({**left, "start": round(s, 3), "end": round(e, 3), "provider": "verify", "id": f"verify-explicit-{s:.2f}"})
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
                category = "intimate_scene" if rule.label in ("kissing", "intimacy") else rule.label
                if any(overlap((s, e), x) >= 0.6 * (e - s) for x in decided.get(category, [])):
                    continue  # somebody decided about it, or it is already on the review list
                if rule.label == "gore" and any(overlap((s, e), x) >= 0.6 * (e - s) for x in edited):
                    continue
                if rule.label == "gore" and any(overlap((s, e), x) >= 0.6 * (e - s) for x in harmless):
                    continue
                if score >= next(r for r in self.policy.rules if rule.label in r["labels"])["thresholds"]["review"]:
                    strong.append(f"{rule.label} {score:.2f} at {clock(s)}{' outside the blurred area' if beside else ''}")
                    s, e = round(s, 3), round(max(e, s + 0.1), 3)
                    whole = {"regions": [{"shape": "rect", "tracked": True, "keyframes": [{"t": s, "box": [0, 0, 1, 1]}]}]} if beside else {}
                    self.new.append({"label": rule.label, "start": s, "end": e, "score": score, "modality": "visual", "provider": "verify", **whole})
        return _check(name, [], f"{len(samples)} pictures of the output judged again" + (", those without any change with the scores they have in the source" if reuse else ""), unsure=strong)

    def _recognised(self, samples: list[dict]) -> list[str]:
        """Report residual violence or intimacy even when a mask already covers the interval."""
        gore = {d["id"] for d in self.edl["decisions"] if d["category"] == "gore"}
        out = []
        shift = self.shift
        timed = [(t, s) for s in samples if (t := self.plan.timeline.to_source(max(0.0, s["t"] - shift))) is not None]
        for op in self.plan.blurs:
            inside = [s for t, s in timed if op.start <= t < op.end]
            # The original category can itself be wrong. Check for sexual content under every mask.
            hits = {"intimacy": sum(evidence.raw_score(s, "sex") >= 0.5 or evidence.raw_score(s, "kissing") >= 0.62 for s in inside)}
            if op.decision in gore:
                hits["violence"] = sum(evidence.recognised(s) for s in inside)
            for what, count in hits.items():
                if count >= max(1, len(inside) / 4):
                    out.append(f"{op.decision}: {what} can still be recognised through the blur at {clock(op.start)} ({count} of {len(inside)} pictures)")
        return out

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


def _groups(requests):
    """Bound both decode distance and memory, including very long shots."""
    batch = []
    for f, op in requests:
        if batch and (len(batch) >= 24 or f - batch[-1][0] > 48 or f - batch[0][0] > 192):
            yield batch
            batch = []
        batch.append((f, op))
    if batch:
        yield batch


def _frames(info, table: FrameTable, indices: list[int], size: tuple[int, int], *, rgb=False) -> dict[int, np.ndarray]:
    """Read exact indices, with no frame-rate conversion. Fall back if a batch is incomplete."""
    if not indices:
        return {}
    indices = sorted(set(indices))
    first = indices[0]
    begin = table.begin(first)
    select = "+".join(f"eq(n,{i - first})" for i in indices)
    w, h = size
    fmt, shape = ("rgb24", (h, w, 3)) if rgb else ("gray", (h, w))
    graph = f"{begin.take(indices[-1] - first + 1, exact=False)},select='{select}',scale={w}:{h}:flags=area,format={fmt}"
    raw = run(ffmpeg_base() + [*begin.seek, "-i", info.path, "-map", f"0:{info.video.index}", "-frames:v", str(len(indices)),
                               "-an", "-sn", "-vf", graph, "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"], binary=True).stdout
    if len(raw) != len(indices) * np.prod(shape):
        if len(indices) == 1:
            return {}
        return {i: frame for i in indices for frame in _frames(info, table, [i], size, rgb=rgb).values()}
    return dict(zip(indices, np.frombuffer(raw, np.uint8).reshape(len(indices), *shape)))


def _frame(info: MediaInfo, table: FrameTable, f: int, size: tuple[int, int]) -> np.ndarray | None:
    return _frames(info, table, [f], size).get(f)


def _difference(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def _detail_left(a: np.ndarray, b: np.ndarray, box, coarse: float = 0.0) -> float | None:
    """Share of the detail inside the box that survived. None when there was none to begin with.

    Detail is what is finer than a few pixels, or than `coarse` times the longest side of the box."""
    h, w = a.shape
    x0, y0, x1, y1 = (int(np.clip(v, 0, m)) for v, m in ((box[0] * w, w), (box[1] * h, h), ((box[0] + box[2]) * w, w), ((box[1] + box[3]) * h, h)))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    p, q = (v[y0:y1, x0:x1].astype(np.float32) for v in (a, b))
    sigma = max(2.5, coarse * max(x1 - x0, y1 - y0))
    fine = [v - cv2.GaussianBlur(v, (0, 0), sigma) for v in (p, q)]
    before, after = (float(np.sqrt((v**2).mean())) for v in fine)
    return after / before if before > 1.5 else None
