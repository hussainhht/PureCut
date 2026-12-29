"""The stages an agent, a script or the CLI runs: analyse, plan, render, verify. Each one is resumable."""

from __future__ import annotations

import hashlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .adapters.ffmpeg.render import Options, RenderResult, render
from .analyzers import language, onnx, speech, visual
from .analyzers.align import default_aligner
from .analyzers.scan import scan
from .analyzers.vision import Suite, default_suite
from .core import edl as edlmod
from .core.errors import InvalidEDL, InvalidMedia, UsageError
from .core.lexicon import Lexicon, get_lexicon
from .core.media import MediaInfo, probe
from .core.planner import Context, build_edl, normalise_signals
from .core.policy import Policy
from .core.proc import Progress, no_progress
from .core.resolve import RenderPlan, build_plan
from .core.timeline import merge, overlap
from .core.workspace import Workspace, read_json, write_json
from .editors import subtitles as subs
from .editors.tracking import TRACK_VERSION, track_region


@dataclass
class AnalyzeOptions:
    rate: float = 2.0  # pictures per second looked at by the models
    vision: bool = True
    speech: bool = True
    language: str | None = None  # spoken language, when automatic detection is wrong
    whisper: str | None = None  # model size; default: the best one installed
    audio_tracks: list[int] | None = None  # default: all of them, or only the main one when there are more than three
    thorough: bool = False  # also score every person separately in every sampled picture
    sampling: str = "off"


def open_video(path: str | Path, workdir: str | Path | None = None) -> tuple[MediaInfo, Workspace]:
    info = probe(path)
    if not info.video:
        raise InvalidMedia(f"{Path(path).name} has no video stream", hint="PureCut edits videos. For audio only, use the audio of a video file.")
    ws = Workspace(info, workdir)
    if ws.knows_frames():
        ws.frames()  # tells every later reader whether the time stamps can be trusted
    return info, ws


# --- analyse ---


def analyze(
    info: MediaInfo, ws: Workspace, policy: Policy, opt: AnalyzeOptions | None = None, progress: Progress = no_progress,
    *, suite: Suite | None = None, asr: speech.Transcriber | None = None,
) -> dict:  # fmt: skip
    """Look at and listen to the whole film. Results go to the working folder; returns the summary."""
    opt = opt or AnalyzeOptions()
    suite = suite or (default_suite(opt.thorough) if opt.vision else Suite())
    asr = asr or (speech.default_transcriber(opt.whisper) if opt.speech else None)
    frames = ws.frames()
    coverage: dict[str, dict] = {}
    tracks = _choose_tracks(info, opt)
    listening = _Task(lambda: [speech.transcribe_track(info, info.audio[t], ws, asr, opt.language, progress) for t in tracks], bool(asr and tracks and suite.frame_models))

    seen = scan(info, frames, ws, suite.frame_models, opt.rate, progress)
    write_json(ws.path("shots.json"), seen["shots"])
    if suite.frame_models:
        from .analyzers.stagger import widen

        seen = widen(info, frames, ws, seen, suite.frame_models, opt.sampling, progress)
        extra = sum(bool(s.get("extra")) for s in seen["samples"])
        schedule = f", {extra} extra ({opt.sampling})" if opt.sampling != "off" else ""
        doc = visual.visual_signals(info, frames, ws, seen, suite, progress)
        gone = f"; missing models: {', '.join(suite.missing)}" if suite.missing else ""
        coverage["visual"] = {
            "status": "partial" if suite.missing else "done", "providers": suite.names,
            "detail": f"{len(seen['samples'])} pictures, {opt.rate:g} per second base{schedule}{gone}. Explicit scenes, kissing, intimacy and gore are judged by general picture models, which can miss things",
        }  # fmt: skip
    else:
        doc = {"version": "1.0", "source": {"provider": "none"}, "signals": []}
        coverage["visual"] = {"status": "not_run", "detail": "No picture model was used. purecut doctor shows what is missing"}
    write_json(ws.path("signals", "visual.json"), doc)

    transcripts = listening.result() if asr else []
    if not info.audio:
        coverage["speech"] = {"status": "not_applicable", "detail": "No audio"}
    elif not asr:
        coverage["speech"] = {"status": "not_run", "detail": "No speech recognition model was used. purecut doctor shows what is missing"}
    else:
        foreign = sorted({t["language"] for t in transcripts if language.lang2(t["language"]) not in language.WORD_LISTS | {"und"}})
        note = f"; no word list for: {', '.join(foreign)}, review the transcript" if foreign else ""
        for t in transcripts:
            if t.get("sounds_like"):
                note += (f"; WARNING: track {t['track']} sounds like '{t['sounds_like']}', not '{t['language']}'. Its words were translated, not written down, so "
                         f"profanity was not reliably checked. Run analyze again with --language {t['sounds_like']}")  # fmt: skip
        coverage["speech"] = {"status": "partial" if note else "done", "providers": sorted({t["provider"] for t in transcripts}), "detail": f"tracks {tracks}{note}"}
    coverage["intimate_audio"] = {"status": "not_run", "detail": "No local model; sound is muted together with intimate pictures"}

    readable = _read_subtitles(info, ws)
    images = [s.ordinal for s in info.subtitles if not s.text_based]
    if images:
        coverage["subtitles"] = {"status": "partial", "detail": f"Picture-based tracks {images} cannot be read and are left out of the output"}
    else:
        coverage["subtitles"] = {"status": "done" if readable else "not_applicable"}

    analysis = {
        "options": asdict(opt), "coverage": coverage, "audio_tracks": tracks if asr else [a.ordinal for a in info.audio],
        "dropped": _dropped(info, tracks if asr else None), "transcripts": transcripts, "subtitles": readable,
    }  # fmt: skip
    write_json(ws.path("analysis.json"), analysis)
    doc = language_signals(info, ws, analysis, get_lexicon(policy.languages), asr, _stronger(asr))
    write_json(ws.path("signals", "language.json"), doc)
    lexicon = get_lexicon(policy.languages)
    speech.write_transcript(ws.path("transcript.txt"), [*transcripts, *_as_transcripts(readable)], lambda t: lexicon.mask(t)[0])
    return analysis


class _Task:
    """Listening happens while the pictures are looked at, if the computer has the cores for both.

    A daemon thread, so that Ctrl-C or an error in the other half does not wait for it.
    """

    def __init__(self, work, together: bool) -> None:
        self.work, self.value, self.error, self.thread = work, None, None, None
        onnx.shared = together and (os.cpu_count() or 1) >= 8
        if onnx.shared:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def _run(self) -> None:
        try:
            self.value = self.work()
        except BaseException as e:  # handed to whoever asks for the result
            self.error = e
        finally:
            onnx.shared = False  # the picture models may use the whole computer from here on

    def result(self):
        if self.thread is None:
            self._run()
        else:
            while self.thread.is_alive():
                self.thread.join(0.5)  # in steps: a plain join cannot be interrupted on Windows
        if self.error:
            raise self.error
        return self.value


def _choose_tracks(info: MediaInfo, opt: AnalyzeOptions) -> list[int]:
    known = [a.ordinal for a in info.audio]
    if opt.audio_tracks is not None:
        if set(opt.audio_tracks) - set(known):
            raise UsageError(f"Audio track {sorted(set(opt.audio_tracks) - set(known))} does not exist", hint=f"Tracks: {known}")
        return sorted(set(opt.audio_tracks))
    if len(known) <= 3:
        return known
    return [next((a.ordinal for a in info.audio if a.default), 0)]


def _dropped(info: MediaInfo, tracks: list[int] | None) -> list[dict]:
    out = [{"stream": f"audio {a.ordinal}", "language": a.language, "reason": "not screened for profanity (choose tracks with --audio-tracks)"}
           for a in info.audio if tracks is not None and a.ordinal not in tracks]  # fmt: skip
    return out + [{"stream": f"subtitle {s.ordinal}", "language": s.language, "reason": f"picture-based subtitles ({s.codec}) cannot be checked"}
                  for s in info.subtitles if not s.text_based]  # fmt: skip


def _stronger(asr) -> speech.Transcriber | None:
    order = ["whisper-tiny", "whisper-base", "whisper-small", "whisper-medium"]
    asr = asr.whisper if isinstance(asr, speech.Ears) else asr
    if not isinstance(asr, speech.Whisper):
        return None
    better = [m for m in order[order.index(asr.id) + 1 :] if speech.usable(m)] if asr.id in order else []
    return speech.Whisper(better[-1].removeprefix("whisper-")) if better else None


def _read_subtitles(info: MediaInfo, ws: Workspace) -> list[dict]:
    out = []
    files = [subs.extract(info, s, ws.path("tmp", "x").parent) for s in info.subtitles if s.text_based]
    files += [subs.load_file(p) for p in info.sidecars]
    for f in files:
        cues = [
            {"id": str(n + 1), "start": round(e.start / 1000, 3), "end": round(e.end / 1000, 3), "text": subs.visible(e.text)[0].strip()}
            for n, e in enumerate(f.subs) if not e.is_comment
        ]  # fmt: skip
        cues = [c for c in cues if c["text"] and c["end"] > c["start"]]
        lang = language.text_language(f.language, " ".join(c["text"] for c in cues[:200]))
        out.append({"source": f.source, "language": lang, "cues": cues})
    return out


def _as_transcripts(readable: list[dict]) -> list[dict]:
    return [{"name": f"subtitles {s['source']}", "language": s["language"], "provider": "file",
             "cues": [{**c, "id": f"{s['source']}#{c['id']}"} for c in s["cues"]]} for s in readable]  # fmt: skip


def stored_aligners(ws: Workspace) -> language.Aligners:
    """The installed alignment model for a language, with its results kept in the working folder."""
    models: dict = {}

    class Stored:
        def __init__(self, model):
            self.model = model

        def align(self, pcm, words, lang):
            key = [self.model.id, words, lang, hashlib.sha256(np.ascontiguousarray(pcm).tobytes()).hexdigest()]
            return ws.cached("align", key, lambda: self.model.align(pcm, words, lang))

    def pick(lang: str):
        if lang not in models:
            found = default_aligner(lang)
            models[lang] = Stored(found) if found else None
        return models[lang]

    return pick


def language_signals(info: MediaInfo, ws: Workspace, analysis: dict, lexicon: Lexicon, asr, stronger=None) -> dict:
    """Profanity in every transcript and subtitle track, with the two checked against each other."""
    aligners = stored_aligners(ws)
    signals, notes = [], []
    heard_by_track = {}
    pcm = {}
    for t in analysis["transcripts"]:
        pcm[t["track"]] = speech.extract_pcm(info, info.audio[t["track"]], ws)
        heard_by_track[t["track"]] = language.spoken(t, lexicon, pcm[t["track"]], aligners)
        signals += heard_by_track[t["track"]]
    for sub in analysis["subtitles"]:
        found = language.written(sub, lexicon)
        signals += found
        if not found:
            continue
        same = [t for t in analysis["transcripts"] if language.lang2(t["language"]) == language.lang2(sub["language"])] or analysis["transcripts"][:1]
        for t in same:
            extra, more = language.cross_check(sub, found, t, heard_by_track[t["track"]], lexicon, pcm[t["track"]], asr, stronger, aligners)
            signals += extra
            heard_by_track[t["track"]] = heard_by_track[t["track"]] + extra
            notes += more
    return {"version": "1.0", "source": {"provider": "language", "notes": notes}, "signals": signals}


# --- plan ---


def load_analysis(ws: Workspace) -> dict:
    path = ws.path("analysis.json")
    if not path.is_file():
        raise UsageError("This video has not been analysed yet", hint=f'purecut analyze "{ws.info.path}"')
    return read_json(path)


def stored_signals(ws: Workspace) -> list[Path]:
    return sorted(ws.path("signals", "x").parent.glob("*.json"))


def plan(info: MediaInfo, ws: Workspace, policy: Policy, extra: Sequence[dict] = (), progress: Progress = no_progress, asr=None) -> dict:
    """Turn every stored finding into an edit decision list under the content policy."""
    analysis = load_analysis(ws)
    docs = {p.name: read_json(p) for p in stored_signals(ws)}
    others = [d for name, d in docs.items() if name not in ("language.json", STORY)] + list(extra)
    terms = tuple(sorted({t for d in others for t in d.get("profanity_terms", [])}))
    lexicon = get_lexicon(policy.languages, terms)
    spoken = docs.get("language.json")
    if terms or spoken is None:
        spoken = language_signals(info, ws, analysis, lexicon, asr)
    shots = [tuple(s) for s in read_json(ws.path("shots.json"))]
    coverage = dict(analysis["coverage"])
    _, reviewed, _ = normalise_signals(others)
    if reviewed:
        share = sum(e - s for s, e in reviewed) / info.duration
        coverage["agent_review"] = {"status": "done" if share > 0.98 else "partial", "detail": f"{share:.0%} of the film was looked at"}
    else:
        coverage["agent_review"] = {"status": "not_run", "detail": "Nobody has looked at the findings yet"}
    cues = [c for t in analysis["transcripts"] for c in t["cues"]]
    subtitle_cues = [c for t in _as_transcripts(analysis["subtitles"]) for c in t["cues"]]
    ctx = Context(
        shots=shots,
        cues=cues or subtitle_cues,
        coverage=coverage,
        dropped=analysis["dropped"],
        audio_tracks=analysis["audio_tracks"],
        subtitle_tracks=[s.ordinal for s in info.subtitles if s.text_based],
        sidecars=list(info.sidecars),
        mask=lambda t: lexicon.mask(t)[0],
    )

    counted = ["counted"] if ws.frames().damaged else []

    def tracker(region: dict, start: float, end: float) -> dict:
        return ws.cached("track", [TRACK_VERSION, region, start, end, shots, *counted], lambda: track_region(info, region, start, end, shots))

    # A dry run collects what has to be tracked, so that it can be done side by side. The real run then finds it in the cache.
    wanted: list[tuple[dict, float, float]] = []
    dry = build_edl(info, policy, others, ctx, lambda *job: (wanted.append(job), job[0])[1])
    with ThreadPoolExecutor(max(1, onnx.cores() // 2)) as pool:
        for n, (job, _) in enumerate(zip(wanted, pool.map(lambda job: tracker(*job), wanted)), 1):
            progress("track", n / len(wanted), f"{n} of {len(wanted)} regions, {job[1] / 60:.1f} min")
    cards = _fitting(docs.get(STORY), dry)
    edl = build_edl(info, policy, [*others, spoken, *cards], ctx, tracker)
    edl["notes"] += spoken["source"].get("notes", [])
    if counted:
        edl["notes"].append({"kind": "damaged_timing", "text": "The file gives several pictures the same time and skips others. PureCut counted them instead, "
                             "and the copy has even times. Edits made elsewhere from these times can be a few pictures off"})  # fmt: skip
    edlmod.require_valid(edl, info, policy)
    return edl


# --- story cards ---

STORY = "story.json"  # cards the local models wrote. A card by a reviewer always comes first


def _cuts(edl: dict) -> list[dict]:
    return [d for d in edl["decisions"] if d["status"] in edlmod.ACTIVE and any(a["type"] == "remove_segment" for a in d["actions"])]


def _fitting(doc: dict | None, edl: dict) -> list[dict]:
    """The stored cards whose scene is still cut in the same place. A card for another range could tell something that was not removed."""
    if not doc:
        return []
    spans = [(d["start"], d["end"]) for d in _cuts(edl)]
    keep = [c for c in doc["story_cards"] if any(abs(c["start"] - s) < 0.5 and abs(c["end"] - e) < 0.5 for s, e in spans)]
    return [{**doc, "story_cards": keep}]


def lost_dialogue(ws: Workspace, edl: dict) -> list:
    """What was said in every removed scene that has no card from a reviewer: a story.Scene each."""
    from .story import Scene

    analysis = load_analysis(ws)
    cues = [c for t in analysis["transcripts"] for c in t["cues"]] or [
        {**c, "language": t["language"]} for t in _as_transcripts(analysis["subtitles"]) for c in t["cues"]
    ]
    cues.sort(key=lambda c: c["start"])
    written = [c for p in stored_signals(ws) if p.name != STORY for c in read_json(p).get("story_cards", [])]

    def line(c: dict) -> dict:
        return {"id": c["id"], "start": c["start"], "end": c["end"], "text": c["text"], "language": c.get("language") or "und"}

    out = []
    for d in _cuts(edl):
        span = (d["start"], d["end"])
        if any(overlap((c["start"], c["end"]), span) > 0 for c in written):
            continue
        lines = [line(c) for c in cues if overlap((c["start"], c["end"]), span) > 0.2 and c.get("text", "").strip()]
        if lines:
            before = [line(c) for c in cues if c["end"] <= d["start"] and d["start"] - c["end"] < 30 and c.get("text", "").strip()][-4:]
            out.append(Scene(d["start"], d["end"], tuple(lines), tuple(before), "explicit" if d["category"] == "explicit_sex" else "other"))
    return out


def write_story(ws: Workspace, policy: Policy, edl: dict, progress: Progress = no_progress) -> dict:
    """Cards for the removed scenes, written and checked by local models: {"cards": [...], "open": [{"start", "end", "reason"}]}."""
    from . import story

    scenes = lost_dialogue(ws, edl)
    ready, why = story.available()
    if not scenes or not ready:
        return {"cards": [], "open": [{"start": s.start, "end": s.end, "reason": why} for s in scenes]}
    lexicon = get_lexicon(policy.languages, tuple(edl["outputs"].get("profanity_terms", ())))
    made = story.write_cards(scenes, ws, lexicon, max_words=policy.rule("R1")["story"].get("max_words", 45), progress=progress)
    write_json(ws.path("signals", STORY), {"version": "1.0", "source": {"provider": "local-story"}, "signals": [], "story_cards": made.cards})
    return {"cards": made.cards, "open": [{"start": s.start, "end": s.end, "reason": reason} for s, reason in made.open]}


# --- render ---


def resolve(info: MediaInfo, ws: Workspace, policy: Policy, edl: dict) -> RenderPlan:
    edlmod.require_valid(edl, info, policy)
    lost = forgotten(ws, policy, edl)
    if lost:
        raise InvalidEDL(
            f"{len(lost)} spoken profanity finding(s) have no active decision, the first at {lost[0]['start']:.1f} s",
            hint="The edit list is older than the analysis, or was edited by hand. Run: purecut plan", signals=[s.get("id") for s in lost],
        )  # fmt: skip
    return build_plan(edl, info, ws.frames(), policy)


def forgotten(ws: Workspace, policy: Policy, edl: dict) -> list[dict]:
    """Strong spoken profanity in the stored analysis that the edit list neither silences nor cuts out."""
    rule = policy.rule("R6")
    done = [d for d in edl["decisions"] if d["status"] in edlmod.ACTIVE and {a["type"] for a in d["actions"]} & {"mute_audio", "remove_segment"}]
    out = []
    for path in stored_signals(ws):
        for s in read_json(path)["signals"]:
            if s["label"] not in rule["labels"] or s.get("modality") == "subtitle" or s["score"] < rule["thresholds"]["apply"]:
                continue
            if s.get("evidence", {}).get("certainty") == "unsure":
                continue
            near = (s["start"] - 1.0, s["end"] + 1.0)  # a reviewer may have moved it to where the word really is
            if not any(overlap((d["start"], d["end"]), near) > 0 for d in done):
                out.append(s)
    return out


def render_edl(
    info: MediaInfo, ws: Workspace, policy: Policy, edl: dict, out: Path, opt: Options | None = None, progress: Progress = no_progress
) -> tuple[RenderResult, RenderPlan]:
    p = resolve(info, ws, policy, edl)
    return render(info, ws.frames(), p, policy, ws, out, opt, progress), p


def default_output(info: MediaInfo) -> Path:
    src = Path(info.path)
    ext = src.suffix.lower() if src.suffix.lower() in (".mp4", ".mkv", ".mov", ".m4v") else ".mkv"
    return src.with_name(f"{src.stem}.purecut{ext}")


def reviewed_ranges(ws: Workspace) -> list[tuple[float, float]]:
    return merge(normalise_signals([read_json(p) for p in stored_signals(ws)])[1])
