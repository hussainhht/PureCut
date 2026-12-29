"""Command line. Human text on stdout, or one JSON document with --json; progress goes to stderr."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path

from . import __version__, report
from .core import edl as edlmod
from .core.media import fingerprint
from .core.jobs import record_render, renders
from .core import models
from .core.errors import PureCutError, UsageError
from .core.policy import Policy, load_policy
from .core.workspace import Workspace, read_json, stable_hash, write_json

OK, ERROR, USAGE, REVIEW, MISSING, MEDIA, BAD_EDL, NOT_VERIFIED = range(8)


class Out:
    def __init__(self, as_json: bool, quiet: bool):
        self.json, self.quiet, self.last = as_json, quiet, {}

    def progress(self, stage: str, fraction: float, message: str = "") -> None:
        now = time.monotonic()
        if self.quiet or (now - self.last.get(stage, -9.0) < 2.0 and fraction < 1.0):
            return
        self.last[stage] = now
        print(f"[{stage}] {fraction:4.0%} {message}", file=sys.stderr, flush=True)

    def done(self, data: dict, text: str = "", code: int = OK) -> int:
        if self.json:
            print(json.dumps({"ok": code in (OK, REVIEW), "exit_code": code, **data}, ensure_ascii=False, indent=2, default=_plain))
        elif text:
            print(text)
        return code


def _plain(x):
    return asdict(x) if is_dataclass(x) else str(x)


# --- helpers ---


def _open(a) -> tuple:
    from .pipeline import open_video

    return open_video(a.video, a.workdir)


def _policy(a) -> Policy:
    return load_policy(a.policy, censor_mode=getattr(a, "censor", None))


def _edl_path(a, ws: Workspace) -> Path:
    return Path(a.edl) if getattr(a, "edl", None) else ws.path("edl.json")


def _load(a, ws: Workspace) -> dict:
    path = _edl_path(a, ws)
    if not path.is_file():
        raise UsageError("There is no edit plan yet", hint=f'purecut plan "{ws.info.path}"')
    return edlmod.load_edl(path)


def _render_options(a):
    from .adapters.ffmpeg.render import Options

    names = ("encoder", "crf", "preset", "smart_copy", "jobs", "blur_style")
    return Options(**{n: getattr(a, n) for n in names if getattr(a, n) is not None})


def _detectors(a):
    from .analyzers.speech import default_transcriber
    from .analyzers.vision import Suite, default_suite

    suite = Suite() if a.no_vision else default_suite(getattr(a, "thorough", False))
    return suite, None if a.no_speech else default_transcriber(getattr(a, "whisper", None))


def _table(rows: list[tuple]) -> str:
    widths = [max(len(str(r[k])) for r in rows) for k in range(len(rows[0]))] if rows else []
    return "\n".join("  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows)


def _plan_text(edl: dict, path: Path) -> str:
    s = report.summary(edl)
    rows = [("ID", "TIME", "WHAT", "EDIT", "CONF", "STATUS")]
    for d in edl["decisions"]:
        what = d["evidence"].get("masked", d["category"]) if d.get("policy_rule") == "R6" else d["category"]
        flag = " (review)" if d["requires_review"] and d["status"] != "rejected" else ""
        rows.append((d["id"], f"{report.clock(d['start'])}-{report.clock(d['end'])}", what, report.describe(d), f"{d['confidence']:.2f}", d["status"] + flag))
    gaps = [f"{k}: {v['status']} ({v.get('detail', '')})" for k, v in edl["coverage"].items() if v["status"] not in ("done", "not_applicable")]
    text = _table(rows) if len(rows) > 1 else "No findings."
    text += f"\n\n{s['decisions']} decision(s), {s['needs_review']} need review. {path}"
    return text + ("\nNot fully checked:\n  " + "\n  ".join(gaps) if gaps else "")


# --- commands ---


def doctor(a, out: Out) -> int:
    from .doctor import examine

    result = examine(a.video)
    code = OK if result["ready"] else MISSING
    lines = [f"{'ok     ' if c['ok'] else 'MISSING' if c['required'] else 'absent '}  {c['name']}: {c['detail']}" + (f"\n         fix: {c['fix']}" if not c["ok"] and c["fix"] else "")
             for c in result["checks"]]  # fmt: skip
    return out.done(result, "\n".join(lines) + ("\n\nReady." if code == OK else "\n\nNot ready: install what is marked MISSING."), code)


def inspect(a, out: Out) -> int:
    info, ws = _open(a)
    v = info.video
    text = [f"{Path(info.path).name}: {info.duration:.1f} s, {v.width}x{v.height}, {float(v.rate):.3f} fps, {v.codec} {v.pix_fmt}{' HDR' if v.hdr else ''}"]
    text += [f"  audio {s.ordinal}: {s.codec} {s.channels} ch {s.language} {s.title}" for s in info.audio]
    text += [f"  subtitle {s.ordinal}: {s.codec} {s.language} {s.title}{'' if s.text_based else ' (picture-based: cannot be checked)'}" for s in info.subtitles]
    text += [f"  sidecar: {s}" for s in info.sidecars] + [f"  note: {w}" for w in info.warnings] + [f"  working folder: {ws.dir}"]
    return out.done({"media": info.to_dict(), "workdir": str(ws.dir)}, "\n".join(text))


def analyze(a, out: Out) -> int:
    from .pipeline import AnalyzeOptions, analyze as run_analysis

    info, ws = _open(a)
    suite, asr = _detectors(a)
    tracks = None if a.audio_tracks in (None, "auto") else [s.ordinal for s in info.audio] if a.audio_tracks == "all" else _ints(a.audio_tracks)
    opt = AnalyzeOptions(rate=a.fps, vision=not a.no_vision, speech=not a.no_speech, language=a.language, whisper=a.whisper, audio_tracks=tracks, thorough=a.thorough, sampling=a.sampling)
    result = run_analysis(info, ws, _policy(a), opt, out.progress, suite=suite, asr=asr)
    found = {n: len(read_json(ws.path("signals", f"{n}.json"))["signals"]) for n in ("visual", "language")}
    text = "\n".join(f"{k}: {v['status']} {v.get('detail', '')}" for k, v in result["coverage"].items())
    text += f"\n{found['visual']} visual and {found['language']} language finding(s). Next: purecut plan"
    return out.done({"coverage": result["coverage"], "findings": found, "dropped": result["dropped"], "workdir": str(ws.dir)}, text)


def _audit_budget(text: str) -> int:
    value = int(text)
    if not 0 <= value <= 1000:
        raise argparse.ArgumentTypeError("Expected 0 to 1000 audit samples")
    return value


def _ints(text: str) -> list[int]:
    try:
        return [int(x) for x in text.split(",")]
    except ValueError:
        raise UsageError(f"Not a list of numbers: {text}") from None


def plan(a, out: Out) -> int:
    from .analyzers.speech import default_transcriber
    from .pipeline import plan as make

    info, ws = _open(a)
    path = _edl_path(a, ws)
    extra = [_read_signals(p) for p in a.signals or []]
    edl = make(info, ws, _policy(a), extra, out.progress, None if a.no_speech else default_transcriber())
    kept = _carry_over(path, edl) if not a.fresh else 0
    edlmod.save_edl(path, edl)
    code = REVIEW if edlmod.unresolved(edl) else OK
    note = f"\nKept {kept} earlier review decision(s)." if kept else ""
    return out.done({"edl": str(path), "summary": report.summary(edl), "coverage": edl["coverage"]}, _plan_text(edl, path) + note, code)


def story_cmd(a, out: Out) -> int:
    from .core.lexicon import get_lexicon
    from .pipeline import write_story

    info, ws = _open(a)
    path = _edl_path(a, ws)
    a.signals, a.fresh, a.no_speech = None, False, False
    silent = Out(False, out.quiet)
    silent.done = lambda data, text="", code=OK: code
    if not path.is_file():
        plan(a, silent)
    policy = _policy(a)
    result = write_story(ws, policy, _load(a, ws), out.progress)
    plan(a, silent)
    mask = get_lexicon(policy.languages).mask
    rows = [("REMOVED", "CARD")] + [
        (f"{report.clock(c['start'])}-{report.clock(c['end'])}", mask(c["text"])[0] if "text" in c else f"none: {c['none']}") for c in result["cards"]
    ] + [(f"{report.clock(o['start'])}-{report.clock(o['end'])}", f"OPEN: {o['reason']}") for o in result["open"]]  # fmt: skip
    text = _table(rows) if len(rows) > 1 else "No removed scene lost dialogue that still needs a card."
    if result["open"]:
        text += "\n\nOpen scenes: write a card yourself (skills/purecut-story) or leave them without one."
    return out.done({**result, "edl": str(path)}, text, REVIEW if result["open"] else OK)


def _carry_over(path: Path, new: dict) -> int:
    """Human and agent rulings survive a new plan when the finding is still the same one."""
    if not path.is_file():
        return 0
    old = [d for d in edlmod.load_edl(path)["decisions"] if d.get("review", {}).get("resolved_by") not in (None, "agent_review")]
    n = 0
    for d in new["decisions"]:
        same = next((o for o in old if o["category"] == d["category"] and abs(o["start"] - d["start"]) < 0.5 and abs(o["end"] - d["end"]) < 0.5), None)
        if same and not (d["locked"] and same["status"] not in edlmod.ACTIVE):
            d["status"], d["requires_review"], d["review"] = same["status"], False, same["review"]
            n += 1
    return n


def _read_signals(path: str) -> dict:
    from .core.planner import normalise_signals

    try:
        doc = read_json(path)
    except FileNotFoundError:
        raise UsageError(f"File not found: {path}") from None
    except ValueError as e:
        raise UsageError(f"{path} is not valid JSON: {e}") from None
    normalise_signals([doc])
    return doc


def packet(a, out: Out) -> int:
    from .packet import build_packet

    info, ws = _open(a)
    folder = build_packet(info, ws, _policy(a), _load(a, ws), every=a.every, only_findings=a.findings_only, progress=out.progress)
    sheets = sorted(p.name for p in folder.glob("sheet-*.jpg"))
    text = f"{len(sheets)} contact sheet(s) in {folder}\nRead README.md there. An online model that opens these pictures receives frames of the film: ask first."
    return out.done({"folder": str(folder), "sheets": sheets, "transcript": str(ws.path("transcript.txt"))}, text)


def frame(a, out: Out) -> int:
    from .packet import save_frame

    info, ws = _open(a)
    path = save_frame(info, a.at, Path(a.output) if a.output else ws.path("review", f"frame-{a.at:.2f}.jpg"), grid=not a.no_grid)
    return out.done({"file": str(path)}, str(path))


def transcript(a, out: Out) -> int:
    from .pipeline import load_analysis

    _, ws = _open(a)
    analysis = load_analysis(ws)
    path = ws.path("transcript.txt")
    if a.raw:
        cues = [{k: v for k, v in c.items() if k != "words"} for t in [*analysis["transcripts"], *analysis["subtitles"]] for c in t["cues"]]
        return out.done({"cues": cues}, "\n".join(f"[{c['id']}] {report.clock(c['start'])}  {c['text']}" for c in cues))
    return out.done({"file": str(path)}, path.read_text(encoding="utf-8"))


def annotate(a, out: Out) -> int:
    _, ws = _open(a)
    doc = _read_signals(a.answer)
    for s in doc["signals"]:
        s.setdefault("modality", "agent")
    n = len(list(ws.path("signals", "x").parent.glob("review-*.json"))) + 1
    path = ws.path("signals", f"{a.name or f'review-{n:02d}'}.json")
    if path.stem in ("visual", "language", "verify"):
        raise UsageError(f"The name {path.stem} is used by PureCut itself")
    write_json(path, doc)
    return out.done({"stored": str(path), "signals": len(doc["signals"])}, f"Stored {len(doc['signals'])} finding(s) in {path}. Next: purecut plan")


def review(a, out: Out) -> int:
    _, ws = _open(a)
    path, edl = _edl_path(a, ws), _load(a, ws)
    done = []
    for i in a.approve or []:
        targets = [d["id"] for d in edlmod.unresolved(edl)] if i == "all" else [i]
        done += [edlmod.approve(edl, t, a.by, a.note or "")["id"] for t in targets]
    done += [edlmod.reject(edl, i, a.by, a.note or "")["id"] for i in a.reject or []]
    if a.set_range:
        i, s, e = a.set_range
        done.append(edlmod.set_range(edl, i, _seconds(s), _seconds(e), a.by)["id"])
    if done:
        edlmod.require_valid(edl, policy=_policy(a))
        edlmod.save_edl(path, edl)
    todo = edlmod.unresolved(edl)
    lines = [f"{d['id']} {report.clock(d['start'])}-{report.clock(d['end'])} {d['category']} [{d['status']}] {report.describe(d)}\n      " + "; ".join(d.get("review", {}).get("reasons", [])) for d in todo]
    text = (f"Changed: {', '.join(done)}\n" if done else "") + ("\n".join(lines) if todo else "Nothing is waiting for review.")
    return out.done({"changed": done, "open": todo}, text, REVIEW if todo else OK)


def _seconds(text: str) -> float:
    try:
        total = 0.0
        for part in text.split(":"):
            total = total * 60 + float(part)
        return total
    except ValueError:
        raise UsageError(f"Not a time: {text}", hint="Use seconds or h:mm:ss.s") from None


def render(a, out: Out) -> int:
    from .pipeline import default_output, render_edl

    info, ws = _open(a)
    policy, edl = _policy(a), _load(a, ws)
    waiting = [d for d in edl["decisions"] if d["status"] == "pending"]
    if waiting and not a.allow_pending:
        raise UsageError(
            f"{len(waiting)} decision(s) are waiting for review and would NOT be applied: {', '.join(d['id'] for d in waiting[:8])}",
            hint="purecut review VIDEO --approve ID / --reject ID --note WHY, or render anyway with --allow-pending",
        )
    data: dict = {"needs_review": [d["id"] for d in edlmod.unresolved(edl)]}
    if a.project:
        from .adapters.filmcraft.project import build_project
        from .pipeline import resolve

        p = build_project(info, resolve(info, ws, policy, edl), edl, Path(a.project), overwrite=a.overwrite, progress=out.progress)
        return out.done({**data, "project": str(p.path), "notes": p.notes}, "\n".join([f"FilmCraft project: {p.path}", *(f"note: {n}" for n in p.notes)]))
    target = Path(a.output) if a.output else default_output(info)
    if target.exists() and not a.overwrite:
        raise UsageError(f"{target} already exists", hint="Choose another name with -o, or add --overwrite")
    result, done = render_edl(info, ws, policy, edl, target, _render_options(a), out.progress)
    record = {"output": str(result.output), "sidecars": [str(p) for p in result.sidecars], "video": result.video_mode, "audio": result.audio_mode, "notes": result.notes}
    record["output_fingerprint"] = fingerprint(result.output)
    write_json(ws.path("render.json"), {**record, "edl": str(_edl_path(a, ws))})
    if getattr(a, "_trial", None) is not None:
        a._trial.append((edl, done, record))
    else:
        record_render(ws, edl, done, record)
    text = [f"{result.output}  (video {result.video_mode}, audio {', '.join(sorted(set(result.audio_mode.values()))) or 'none'})"]
    text += [f"  subtitles: {p}" for p in result.sidecars] + [f"  note: {n}" for n in result.notes]
    if data["needs_review"]:
        text.append(f"  {len(data['needs_review'])} decision(s) still need review")
    return out.done({**data, **record}, "\n".join(text), REVIEW if data["needs_review"] else OK)


def _verification_edl(a, ws, target):
    """Prefer the immutable list for this render. An explicit --edl always wins."""
    if not getattr(a, "edl", None) and getattr(a, "_trial", None) is None:
        for row in sorted(renders(ws.dir), key=lambda r: int(r["id"][1:]), reverse=True):
            if Path(row["output"]).resolve() == Path(target).resolve():
                name = f"r{int(row['id'][1:]):03d}.edl.json"
                path = ws.dir / "renders" / name
                if not path.is_file():
                    raise UsageError("The render snapshot is missing", hint="Specify the matching --edl file")
                if row.get("output_fingerprint") and (not Path(target).is_file() or fingerprint(target) != row["output_fingerprint"]):
                    raise UsageError("Output changed since rendering", hint="Check the file and supply its matching --edl")
                edl = edlmod.load_edl(path)
                if row.get("edl_hash") and stable_hash(edl, 64) != row["edl_hash"]:
                    raise UsageError("Render snapshot changed", hint="Supply the matching --edl")
                return edl
    return _load(a, ws)


def verify(a, out: Out) -> int:
    from .verify import verify as check

    info, ws = _open(a)
    policy = _policy(a)
    record = read_json(ws.path("render.json")) if ws.path("render.json").is_file() else {}
    target = a.output or record.get("output")
    if not target:
        raise UsageError("Which file should be checked?", hint="purecut verify VIDEO -o EDITED")
    edl = _verification_edl(a, ws, target)
    if record and (a.edl or Path(record["output"]).resolve() != Path(target).resolve()):
        record = {}
    suite, asr = _detectors(a)
    result = check(info, ws, policy, edl, target, suite=suite, asr=asr, rate=a.fps, full_decode=not a.quick, fresh=a.fresh, audit_samples=a.audit_samples, audit_tiles=a.audit_tiles, progress=out.progress)
    path = ws.path("report.md")
    path.write_text(report.markdown(edl, policy, result, record or None), encoding="utf-8")
    rows = [(c["status"], c["check"], c["detail"]) for c in result["checks"]]
    text = _table(rows) + "".join(f"\n  {c['check']}: {p}" for c in result["checks"] for p in c.get("problems", []))
    text += f"\n\n{_verdict(result)}\nReport: {path}"
    if result.get("new_findings"):
        text += f"\n{len(result['new_findings'])} new finding(s) stored. Run plan, render --overwrite and verify again."
    code = {"fail": NOT_VERIFIED, "uncertain": REVIEW, "not_run": REVIEW}.get(result["result"], REVIEW if result["unresolved"] else OK)
    return out.done({**result, "report": str(path)}, text, code)


def _verdict(result: dict) -> str:
    n = len(result["unresolved"])
    waiting = f"{n} decision(s) still need review: {', '.join(result['unresolved'][:8])}{' ...' if n > 8 else ''}. " if n else ""
    return f"Result of the checks: {result['result']}. {waiting}{result['statement']}"


def _repair_reason(report: dict, history: list[dict]) -> str | None:
    """Continue only for new actionable evidence and strictly improving checks."""
    checks = report["checks"]
    findings = report.get("new_findings", [])
    previous = history[-1] if history else None
    current = {"findings": len(findings), "failures": sorted(c["check"] for c in checks if c["status"] == "fail"),
               "problems": sum(len(c.get("problems", [])) for c in checks)}
    history.append(current)
    if any(name != "second_listening" for name in current["failures"]):
        return "technical_failure"
    if not findings:
        return "no_new_findings"
    if previous and (current["findings"] >= previous["findings"] or current["problems"] >= previous["problems"]
                     or set(current["failures"]) - set(previous["failures"])):
        return "no_improvement"
    if len(history) >= 4:
        return "repair_limit"
    return None


def edit(a, out: Out) -> int:
    """analyze + plan + render + verify, with at most three correction passes."""
    from .core.repair import checkpoint, improves
    from .pipeline import default_output, write_story

    a.output = a.output or str(default_output(_open(a)[0]))
    if Path(a.output).exists() and not a.overwrite:
        raise UsageError(f"{a.output} already exists", hint="Choose another name with -o, or add --overwrite")
    a.edl = a.signals = a.project = None
    a.fresh = False
    a.allow_pending = a.yes
    silent = Out(False, out.quiet)
    silent.done = lambda data, text="", code=OK: (print(text, file=sys.stderr), code)[1]
    analyze(a, silent)
    _, ws = _open(a)
    history = []
    best = None
    for attempt in range(4):
        a._trial = [] if attempt else None
        with checkpoint(ws, best) as keep:
            code = plan(a, silent)
            if write_story(ws, _policy(a), _load(a, ws), out.progress)["cards"]:
                code = plan(a, silent)
            if code == REVIEW and not a.yes:
                if best:
                    reason = "needs_review"
                    break
                edl = _load(a, ws)
                return out.done({"stage": "review", "open": edlmod.unresolved(edl), "edl": str(_edl_path(a, ws))},
                                "Stopped before rendering: decisions need review (see above). Use `purecut review`, or --yes to render with every uncertain "
                                "finding that has a safe edit applied.", REVIEW)  # fmt: skip
            render(a, silent)
            a.overwrite = True
            code = verify(a, silent)
            result = read_json(ws.path("verify.json"))
            reason = _repair_reason(result, history)
            history[-1]["output_fingerprint"] = result["output_fingerprint"]
            if best and not improves(best, result):
                reason = "reverted_no_improvement"
                break
            if attempt:
                record_render(ws, *a._trial[0])
            keep()
            best, best_code, selected = result, code, attempt
            if reason:
                break
    result, code = best, best_code
    result["repair"] = {"passes": history, "stop": reason, "selected_pass": selected}
    write_json(ws.path("verify.json"), result)
    text = f"{a.output}\n{len(history) - 1} correction pass(es), stopped: {reason}\n{_verdict(result)}\nReport: {ws.path('report.md')}"
    return out.done({"output": a.output, "verify": result, "report": str(ws.path("report.md"))}, text, code)


def studio(a, out: Out) -> int:
    from .studio.server import run

    folders = [Path(f) for f in a.workdir] if isinstance(a.workdir, list) else [Path(a.workdir)] if a.workdir else [Path(".")]
    return run(folders, a.job, a.port, not a.no_browser)


def clean(a, out: Out) -> int:
    _, ws = _open(a)
    freed = ws.clean(*(["chunks", "scan", "audio", "tmp", "cache", "verify", "review", "signals"] if a.all else []))
    if a.all:
        for f in ws.dir.glob("*.*"):
            f.unlink()
    return out.done({"freed_bytes": freed, "workdir": str(ws.dir)}, f"Freed {freed / 1e6:.0f} MB in {ws.dir}")


def policy_cmd(a, out: Out) -> int:
    p = _policy(a)
    rows = [("RULE", "TITLE", "LABELS", "ACT AT", "REVIEW AT")] + [
        (r["id"], r["title"], ",".join(r["labels"]), r["thresholds"]["apply"], r["thresholds"]["review"]) for r in p.rules]  # fmt: skip
    return out.done({"policy": p.data, "sha256": p.sha256}, f"{p.id} {p.version} ({p.path})\n{_table(rows)}")


def models_cmd(a, out: Out) -> int:
    if a.action == "install":
        names = a.names or [m.id for m in models.MODELS.values() if m.default]
        for n in names:
            models.install(n, accept_license=a.accept_license, progress=out.progress)
        return out.done({"installed": names}, "Installed: " + ", ".join(names))
    rows = [("MODEL", "STATE", "MB", "LICENCE", "FOR")]
    rows += [(m.id, "installed" if models.installed(m.id) else "default" if m.default else "optional", f"{m.size / 1e6:.0f}", m.license.split(" (")[0], m.purpose) for m in models.MODELS.values()]
    data = [{"id": m.id, "installed": models.installed(m.id), "default": m.default, "bytes": m.size, "license": m.license, "source": m.source} for m in models.MODELS.values()]
    return out.done({"models": data, "folder": str(models.home() / "models")}, _table(rows) + f"\n{models.home() / 'models'}")


def route_cmd(a, out: Out) -> int:
    from .router.route import route

    r = route(" ".join(a.request), a.video)
    text = [f"Goals: {', '.join(r['goals'])}"]
    for n, s in enumerate(r["steps"], 1):
        text.append(f"{n}. {s['step']}: {s['command']}\n     skill {s['skill']} ({s['read']})\n     after {', '.join(s['after']) or 'nothing'}; gives {s['produces']}")
    return out.done(r, "\n".join(text))


def skills_cmd(a, out: Out) -> int:
    from .router import registry

    if a.action == "install":
        done = registry.install(Path(a.dir), tuple(a.agent or registry.INSTALL_TO), user=a.user, force=a.force)
        return out.done({"result": done}, "\n".join(done))
    here = registry.discover(Path(a.dir))
    reg = registry.load_registry()
    rows = [("SKILL", "VERSION", "LICENCE", "PURPOSE")] + [(s["name"], s["version"], s["license"], s["purpose"]) for s in reg["skills"]]
    text = f"{_table(rows)}\n\nInstalled where agents look: " + (", ".join(sorted({f.name for f in here})) or "none")
    return out.done({"registry": reg, "installed": here}, text)


def export_cmd(a, out: Out) -> int:
    from .adapters.interchange import export_kodi, export_mcf

    _, ws = _open(a)
    edl = _load(a, ws)
    text, notes = export_kodi(edl) if a.format == "kodi" else export_mcf(edl)
    path = Path(a.output) if a.output else Path(a.video).with_suffix(".edl" if a.format == "kodi" else ".mcf")
    if path.exists() and not a.overwrite:
        raise UsageError(f"{path} already exists", hint="Add --overwrite or choose -o")
    path.write_text(text, encoding="utf-8")
    return out.done({"file": str(path), "notes": notes}, "\n".join([str(path), *(f"note: {n}" for n in notes)]))


def import_cmd(a, out: Out) -> int:
    from .adapters.interchange import import_kodi, import_mcf, ranges_to_edl

    info, ws = _open(a)
    try:
        text = Path(a.file).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as e:
        raise UsageError(f"Cannot read {a.file}: {e}") from None
    if Path(a.file).suffix.lower() == ".mcf":
        doc = import_mcf(text)
        path = ws.path("signals", "mcf.json")
        write_json(path, doc)
        return out.done({"stored": str(path), "signals": len(doc["signals"])}, f"Stored {len(doc['signals'])} finding(s). Next: purecut plan")
    edl = ranges_to_edl(import_kodi(text, fps=float(info.video.rate)), info, _policy(a))
    path = _edl_path(a, ws)
    edlmod.save_edl(path, edl)
    return out.done({"edl": str(path), "summary": report.summary(edl)}, _plan_text(edl, path))


def demo_cmd(a, out: Out) -> int:
    from .demo import make_demo

    files = make_demo(Path(a.folder))
    text = "\n".join(files.values()) + f'\n\nTry: purecut analyze "{files["video"]}" --no-vision --no-speech\n     purecut plan "{files["video"]}" --signals "{files["signals"]}"\n     purecut render "{files["video"]}"'
    return out.done(files, text)


# --- parser ---


class _Parser(argparse.ArgumentParser):
    """With --json, wrong usage is reported as JSON too."""

    def error(self, message: str):
        raise UsageError(message, hint=self.format_usage().strip())


def parser(as_json: bool = False) -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="print one JSON document")
    common.add_argument("--quiet", action="store_true", help="no progress on stderr")
    common.add_argument("--workdir", help="folder for working files (default: .purecut next to the video)")
    common.add_argument("--policy", help="policy file (default: the built-in content policy)")
    p = (_Parser if as_json else argparse.ArgumentParser)(prog="purecut", description="Make a family-friendly copy of a video. The original is never changed.")
    p.add_argument("--version", action="version", version=f"purecut {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name: str, fn, help: str, *, video: bool = True, edl: bool = False):
        c = sub.add_parser(name, help=help, description=help, parents=[common])
        c.set_defaults(run=fn)
        if video:
            c.add_argument("video")
        if edl:
            default = "matching render snapshot, then edl.json" if name == "verify" else "edl.json in the working folder"
            c.add_argument("--edl", help=f"edit list (default: {default})")
        return c

    def detectors(c) -> None:
        c.add_argument("--no-vision", action="store_true", help="skip the picture models")
        c.add_argument("--no-speech", action="store_true", help="skip speech recognition")
        c.add_argument("--fps", type=float, default=2.0, help="pictures per second to look at (default 2)")
        c.add_argument("--whisper", choices=("tiny", "base", "small", "medium"), help="use only this Whisper model (default: the best installed model for each language)")

    def analysis(c) -> None:
        detectors(c)
        c.add_argument("--language", help="spoken language, e.g. en or ar (default: detect)")
        c.add_argument("--audio-tracks", help="auto, all, or numbers like 0,2. Tracks that are not checked are left out of the output")
        c.add_argument("--sampling", choices=("off", "adaptive", "stagger"), default="off",
                       help="experimental additional visual samples between regular observations")
        c.add_argument("--thorough", action="store_true", help="also score every person separately (slower)")

    def rendering(c) -> None:
        c.add_argument("-o", "--output", help="output file (.mp4, .mkv, .mov)")
        c.add_argument("--overwrite", action="store_true")
        c.add_argument("--encoder", help="libx264, libx265 or a hardware encoder (default: like the source)")
        c.add_argument("--crf", type=int, help="quality, lower is better")
        c.add_argument("--preset", help="encoder speed preset")
        c.add_argument("--jobs", type=int, help="parallel encodes")
        c.add_argument("--smart-copy", action="store_true", help="copy untouched video instead of encoding it (faster, more seams)")
        c.add_argument("--blur-style", choices=("blur", "pixelate", "solid"))

    def censor(c) -> None:
        c.add_argument("--censor", choices=("auto", "mute", "beep"), help="how to silence profanity (default: decided per word)")

    c = add("doctor", doctor, "Check tools, packages and models", video=False)
    c.add_argument("video", nargs="?", help="also check that this file can be processed")
    add("inspect", inspect, "Show streams and the working folder")
    analysis(add("analyze", analyze, "Look at and listen to the whole video"))
    c = add("plan", plan, "Turn findings into an edit list under the content policy", edl=True)
    c.add_argument("--signals", action="append", help="extra findings file (repeatable)")
    c.add_argument("--fresh", action="store_true", help="forget earlier review decisions")
    c.add_argument("--no-speech", action="store_true", help="do not listen again for words that only the subtitles contain")
    censor(c)
    censor(add("story", story_cmd, "Write short English cards for dialogue that is lost with removed scenes. Local models only", edl=True))
    c = add("packet", packet, "Contact sheets and instructions for a reviewer who can see", edl=True)
    c.add_argument("--every", type=float, default=10.0, help="seconds between overview pictures (default 10)")
    c.add_argument("--findings-only", action="store_true")
    c = add("frame", frame, "Save one picture with a coordinate grid")
    c.add_argument("--at", type=float, required=True, help="time in seconds")
    c.add_argument("-o", "--output")
    c.add_argument("--no-grid", action="store_true")
    c = add("transcript", transcript, "Print what was said, with profanity masked")
    c.add_argument("--raw", action="store_true", help="do not mask")
    c = add("annotate", annotate, "Store the findings of a reviewer")
    c.add_argument("answer", help="signals JSON file")
    c.add_argument("--name", help="replace an earlier answer with this name")
    c = add("review", review, "List open decisions; approve, reject or move them", edl=True)
    c.add_argument("--approve", action="append", metavar="ID", help="ID or 'all'")
    c.add_argument("--reject", action="append", metavar="ID")
    c.add_argument("--set-range", nargs=3, metavar=("ID", "START", "END"))
    c.add_argument("--note", help="reason, required for --reject")
    c.add_argument("--by", default="user", help="who decided")
    c = add("render", render, "Make the edited video", edl=True)
    rendering(c)
    c.add_argument("--allow-pending", action="store_true", help="render although some findings are not decided")
    c.add_argument("--project", metavar="FILE.fcproj", help="write an editable FilmCraft project instead")
    c = add("verify", verify, "Check the edited video and write the report", edl=True)
    detectors(c)
    c.add_argument("-o", "--output", help="the edited video (default: the last one rendered)")
    c.add_argument("--quick", action="store_true", help="do not decode the whole file")
    c.add_argument("--fresh", action="store_true", help="score every picture again, also those that are the same as in the original (much slower)")
    verify_parser = c
    c = add("edit", edit, "analyze, plan, render and verify in one go")
    analysis(c), rendering(c), censor(c)
    c.add_argument("--yes", action="store_true", help="do not stop for review; open questions are listed in the report")
    for command in (verify_parser, c):
        command.add_argument("--audit-tiles", type=_audit_budget, default=0, metavar="N",
                             help="inspect four overlapping crops on each of N independently chosen output frames (1-1000)")
        command.add_argument("--audit-samples", type=_audit_budget, default=0, metavar="N",
                             help="check N additional output frames with nsfw-levels, independent of first-pass scores (1-1000)")
    c.set_defaults(quick=False)
    c = add("studio", studio, "Compare the original and the edited video side by side in the browser, and collect feedback. Local only", video=False)
    c.add_argument("--job", help="open this job (the id is in the job list of the page)")
    c.add_argument("--port", type=int, default=8765)
    c.add_argument("--no-browser", action="store_true", help="only print the address")
    c = add("clean", clean, "Delete temporary files. The edit list and reports are kept")
    c.add_argument("--all", action="store_true", help="delete everything PureCut stored for this video")
    c = add("export", export_cmd, "Write the edit list for players: Kodi/MPlayer EDL or MCF", edl=True)
    c.add_argument("--format", choices=("kodi", "mcf"), default="kodi")
    c.add_argument("-o", "--output")
    c.add_argument("--overwrite", action="store_true")
    c = add("import", import_cmd, "Read a Kodi EDL or MCF file for this video", edl=True)
    c.add_argument("file")
    add("policy", policy_cmd, "Show the content policy", video=False)
    c = add("models", models_cmd, "List or install local AI models", video=False)
    c.add_argument("action", nargs="?", choices=("list", "install"), default="list")
    c.add_argument("names", nargs="*")
    c.add_argument("--accept-license", action="store_true", help="for models with restrictive terms")
    c = add("route", route_cmd, "Which skills and commands a request needs", video=False)
    c.add_argument("request", nargs="+")
    c.add_argument("--video")
    c = add("skills", skills_cmd, "List the agent skills or install them for your agents", video=False)
    c.add_argument("action", nargs="?", choices=("list", "install"), default="list")
    c.add_argument("--dir", default=".", help="project folder (default: here)")
    c.add_argument("--user", action="store_true", help="install for all your projects")
    c.add_argument("--agent", action="append", help="agents, claude, gemini or opencode (default: agents and claude)")
    c.add_argument("--force", action="store_true", help="replace existing copies")
    c = add("demo", demo_cmd, "Create a harmless test video with findings to try the workflow", video=False)
    c.add_argument("folder")
    return p


def _long_work() -> None:
    """For work that can take an hour or more: it must not make the computer sluggish, and the computer must not fall asleep over it.

    Below normal priority, also for the ffmpeg processes started later. Both end with this process. A closed lid still counts.
    """
    try:
        if sys.platform == "win32":
            import ctypes

            kernel = ctypes.windll.kernel32
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x4000)  # BELOW_NORMAL_PRIORITY_CLASS
            kernel.SetThreadExecutionState(ctypes.c_uint(0x80000001))  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED, for as long as this thread lives
        else:
            os.nice(5)
        if sys.platform == "darwin":
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    except (OSError, AttributeError):
        pass  # only a courtesy


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    program = argv is None
    argv = sys.argv[1:] if program else argv
    as_json = "--json" in argv
    try:
        try:
            a = parser(as_json).parse_args(argv)
            if program and a.run in (analyze, plan, render, verify, edit, story_cmd):
                _long_work()
            return a.run(a, Out(a.json, a.quiet))
        except OSError as e:  # disk full, no permission, file in use
            raise PureCutError(f"{type(e).__name__}: {e}") from e
    except KeyboardInterrupt:
        print("Interrupted. Run the same command again to continue where it stopped.", file=sys.stderr, flush=True)
        if program:
            os._exit(130)  # do not wait for models that are still busy; results are only ever stored complete
        return 130
    except PureCutError as e:
        if as_json:
            print(json.dumps({"ok": False, "exit_code": e.exit_code, "error": e.to_dict()}, ensure_ascii=False, indent=2, default=str))
        else:
            print(f"error: {e}" + (f"\n  fix: {e.hint}" if e.hint else ""), file=sys.stderr)
        return e.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
