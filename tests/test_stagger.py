"""Extra samples between the regular ones. `python tests/test_stagger.py` prints the synthetic benchmark as JSON
(all kinds of film, or only the ones named: still moving fade clean).

The stand-in model finds a pink disc without error, so this measures what the sampling misses, not how good a model is.
"""

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

from purecut import demo, pipeline
from purecut.analyzers import stagger
from purecut.analyzers.scan import scan
from purecut.analyzers.stagger import moments, widen
from purecut.analyzers.vision import Suite
from purecut.analyzers.visual import suspicious, visual_signals
from purecut.core.media import probe
from purecut.core.proc import Pipe, ffmpeg_base
from purecut.core.proc import run as run_ffmpeg
from purecut.core.workspace import Workspace

FPS, W, H = 24, 320, 180


class Disc:
    id = "disc"

    def __init__(self):
        self.calls = 0

    def scores(self, frames):
        self.calls += len(frames)
        return [{"nsfw": 0.97 if ((f[..., 0] > 190) & (f[..., 1] < 110) & (f[..., 2] > 190)).sum() > 40 else 0.04} for f in frames]


def film(path, seconds, events, *, moving=False, fade=False, cuts=(), seed=1):
    """A disc is visible in frames [a, b) of every event. `cuts`: frames where the background changes."""
    rng = np.random.default_rng(seed)
    grounds = [np.kron(rng.integers(20, 150, (H // 20, W // 10, 3), np.uint8), np.ones((20, 20, 1), np.uint8)) for _ in range(len(cuts) + 1)]
    disc = (np.mgrid[:H, :W][0] - 90) ** 2 + (np.mgrid[:H, :W][1] - 160) ** 2 < 18**2
    cmd = [a for a in ffmpeg_base() if a != "-nostdin"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-g", "48", "-pix_fmt", "yuv420p", str(path)]  # fmt: skip
    with Pipe(cmd, stdin=True) as p:
        for n in range(round(seconds * FPS)):
            f = np.roll(grounds[sum(n >= c for c in cuts)], 3 * n if moving else 0, axis=1)[:, :W].copy()
            for a, b in events:
                if a <= n < b:
                    k = min(1.0, 2 * min(n - a + 1, b - n) / (b - a)) if fade else 1.0
                    f[disc] = ((1 - k) * f[disc] + k * np.array([255, 40, 255])).astype(np.uint8)
            p.write(f.tobytes())
    return path


def run(path, folder, mode="off", rate=2.0):
    info, model = probe(path), Disc()
    ws = Workspace(info, folder)
    frames = ws.frames()
    suite = Suite(nsfw=model)
    began = time.perf_counter()
    seen = scan(info, frames, ws, suite.frame_models, rate)
    base = model.calls
    wide = widen(info, frames, ws, seen, suite.frame_models, mode)
    first = model.calls
    doc = visual_signals(info, frames, ws, wide, suite)
    return {"seen": seen, "wide": wide, "doc": doc, "base": base, "first": first, "all": model.calls, "seconds": time.perf_counter() - began}


@pytest.fixture(scope="module")
def short(tmp_path_factory):
    # Samples fall on every 12th frame: the first event lies between two, the second is on one of them.
    return film(tmp_path_factory.mktemp("short") / "short.mp4", 8, [(28, 34), (118, 124)])


def hit(doc, a, b):
    return any(s["start"] < b / FPS and s["end"] > a / FPS for s in doc["signals"])


@pytest.mark.parametrize("mode", ["stagger", "adaptive"])
def test_an_event_between_two_samples_is_found_only_when_asked_for(short, tmp_path, mode):
    off = run(short, tmp_path)
    assert off["wide"] is off["seen"] and not hit(off["doc"], 28, 34) and hit(off["doc"], 118, 124)
    on = run(short, tmp_path, mode)
    assert hit(on["doc"], 28, 34) and hit(on["doc"], 118, 124)


@pytest.mark.parametrize("mode", ["stagger", "adaptive"])
def test_the_regular_cache_is_reused_and_untouched_and_switching_off_restores_it(short, tmp_path, mode):
    off = run(short, tmp_path)
    folder = Workspace(probe(short), tmp_path).dir / "scan"
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    on = run(short, tmp_path, mode)
    assert on["base"] == 0 and on["first"] > 0  # only the extra pictures were scored
    assert all((folder / name).read_bytes() == data for name, data in before.items())
    assert [s for s in on["wide"]["samples"] if "extra" not in s] == off["seen"]["samples"]
    again = run(short, tmp_path, mode)
    assert again["all"] == 0 and again["wide"] == on["wide"] and again["doc"] == on["doc"]
    back = run(short, tmp_path)
    assert back["all"] == 0 and back["doc"] == off["doc"]


def test_staggered_pieces_join_without_seams(short, tmp_path, monkeypatch):
    whole = run(short, tmp_path / "a", "stagger")
    monkeypatch.setattr("purecut.analyzers.scan.SEGMENT", 2.0)
    parts = run(short, tmp_path / "b", "stagger")
    times = [[s["i"] for s in r["wide"]["samples"]] for r in (whole, parts)]
    assert times[0] == times[1] == list(range(0, 192, 6))
    assert parts["doc"] == whole["doc"]


def test_adaptive_looks_into_shots_without_a_sample_and_where_the_picture_jumps_twice():
    class Even:
        times, fps = np.arange(120) / 24, 24

        def __len__(self):
            return 120

    calm = np.full(120, 0.1)
    assert moments(calm, [[0, 5]], Even(), 12) == []
    assert moments(calm, [[0, 25 / 24], [25 / 24, 33 / 24], [33 / 24, 5]], Even(), 12) == [29]
    once, twice = calm.copy(), calm.copy()
    once[29] = 9
    twice[[29, 33]] = 9
    assert moments(once, [[0, 5]], Even(), 12) == []
    assert moments(twice, [[0, 5]], Even(), 12) == [31]
    assert len(moments(np.where(np.arange(120) % 12 % 6 == 2, 9.0, 0.1), [[0, 5]], Even(), 12)) == int(stagger.SHARE * 10)


def test_extra_samples_do_not_switch_off_the_rule_for_flashes_next_to_a_finding():
    shots = [[0, 5.1], [5.1, 5.6], [5.6, 9]]
    rows = [{"t": t, "nsfw": 0.9 if t == 5.0 else 0.0} for t in np.arange(0, 9, 0.5)]
    wide = sorted([*rows, {"t": 5.25, "nsfw": 0.0, "extra": True}], key=lambda r: r["t"])
    assert suspicious(wide, shots, 0.5) == suspicious(rows, shots, 0.5)
    assert any(s.start == 5.1 for s in suspicious(wide, shots, 0.5))
    bloody = [{**r, "gore": 0.9} if r.get("extra") else r for r in wide]
    assert next(s for s in suspicious(bloody, shots, 0.5) if s.start == 5.1).labels == {"nudity", "gore"}
    regular = [{**r, "gore": 0.9} if r["t"] == 5.5 else r for r in rows]
    assert next(s for s in suspicious(regular, shots, 0.5) if s.start == 5.1).labels == {"nudity", "gore"}


class Reader:
    id = "reader"

    def scores(self, frames):
        return [{"n": demo.read_barcode(f)} for f in frames]


@pytest.mark.parametrize("damaged", [False, True])
def test_extra_samples_show_exactly_the_frame_they_name(clip, tmp_path, monkeypatch, damaged):
    path, _ = clip
    if damaged:
        bad = tmp_path / "bad.mkv"
        run_ffmpeg(ffmpeg_base() + ["-i", str(path), "-map", "0:v", "-c", "copy", "-bsf:v", "setts=pts='if(between(mod(N,60),30,34),PTS-3*DURATION,PTS)'", str(bad)])
        path = bad
    info, ws = pipeline.open_video(path, tmp_path / "w")
    frames = ws.frames()
    assert frames.damaged == damaged
    seen = scan(info, frames, ws, [Reader()])
    wanted = [1, 31, 47, 49, 95, 161, 200, 287]
    monkeypatch.setattr(stagger, "moments", lambda *_: wanted)
    for mode, frames_ in (("stagger", list(range(6, 288, 12))), ("adaptive", wanted)):
        extra = [s for s in widen(info, frames, ws, seen, [Reader()], mode)["samples"] if s.get("extra")]
        assert [s["i"] for s in extra] == frames_
        assert all(s["n"] == s["i"] for s in extra if "like" not in s)


def test_unknown_modes_are_refused_and_nothing_to_add_changes_nothing(short, tmp_path):
    info = probe(short)
    ws = Workspace(info, tmp_path)
    seen = {"shots": [], "samples": [], "step": 1}
    assert widen(info, ws.frames(), ws, seen, [Disc()], "stagger") is seen
    with pytest.raises(ValueError):
        widen(info, ws.frames(), ws, seen, [Disc()], "often")


# --- benchmark ---

LENGTHS = (2, 3, 4, 6, 8, 10, 12, 18)  # frames


KINDS = ("still", "moving", "fade", "clean")


def benchmark(kinds=KINDS, repeats=6, spacing=72):
    """Every length `repeats` times at random phases, in four kinds of film. One event every three seconds."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for kind in kinds:
            rng = np.random.default_rng(7)
            lengths = rng.permutation(np.repeat(LENGTHS, repeats))
            events = [(a, a + int(n)) for k, n in enumerate(lengths) for a in [spacing * k + 24 + int(rng.integers(0, 24))]]
            cuts = [spacing * k for k in range(1, len(lengths))]
            shown = [] if kind == "clean" else events
            path = film(Path(tmp) / f"{kind}.mp4", len(lengths) * spacing / FPS, shown, moving=kind == "moving", fade=kind == "fade", cuts=cuts)
            truth = np.zeros(len(lengths) * spacing, bool)
            for a, b in shown:
                truth[a:b] = True
            for name, mode, rate in (("off", "off", 2.0), ("adaptive", "adaptive", 2.0), ("stagger", "stagger", 2.0), ("fps4", "off", 4.0)):
                r = run(path, Path(tmp) / f"{kind}-{name}", mode, rate)
                t = np.arange(len(truth)) / FPS + 0.5 / FPS
                marked = np.zeros(len(truth), bool)
                for s in r["doc"]["signals"]:
                    marked |= (t >= s["start"]) & (t < s["end"])
                out[f"{kind}/{name}"] = {
                    "events": len(shown), "missed": sum(not hit(r["doc"], a, b) for a, b in shown),
                    "missed_by_frames": {n: sum(not hit(r["doc"], a, b) for a, b in shown if b - a == n) for n in LENGTHS} if shown else {},
                    "event_seconds": round(truth.sum() / FPS, 2), "uncovered_seconds": round((truth & ~marked).sum() / FPS, 2),
                    "extra_marked_seconds": round((marked & ~truth).sum() / FPS, 2),
                    "first_pass_pictures": r["first"], "all_pictures": r["all"], "wall_seconds": round(r["seconds"], 2),
                }  # fmt: skip
    return out


if __name__ == "__main__":
    print(json.dumps(benchmark(sys.argv[1:] or KINDS), indent=1))
