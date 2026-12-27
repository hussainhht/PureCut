import numpy as np
import pytest

from purecut import demo
from purecut.analyzers.scan import _blocks, _still, scan
from purecut.core.media import probe
from purecut.core.workspace import Workspace


class Counter:
    """Stand-in model: reports the frame number it can read from the barcode, scaled to 0..1."""

    id = "counter"

    def __init__(self):
        self.calls = 0

    def scores(self, frames):
        self.calls += len(frames)
        return [{"n": demo.read_barcode(f)} for f in frames]


def test_shots_and_sample_times_are_exact(clip):
    path, spec = clip
    info = probe(path)
    ws = Workspace(info)
    m = Counter()
    r = scan(info, ws.frames(), ws, [m], rate=2)
    assert r["shots"] == [[0, 4], [4, 8], [8, 12]]
    assert [s["i"] for s in r["samples"]] == list(range(0, 288, 12))
    assert all(s["n"] == s["i"] for s in r["samples"] if "like" not in s)
    again = Counter()
    assert scan(info, ws.frames(), ws, [again], rate=2) == r and again.calls == 0


def test_segments_resume_and_join_without_seams(clip, monkeypatch):
    path, _ = clip
    info = probe(path)
    whole = scan(info, Workspace(info).frames(), Workspace(info), [Counter()], rate=2)
    monkeypatch.setattr("purecut.analyzers.scan.SEGMENT", 4.0)  # a cut falls exactly on each seam
    ws = Workspace(info, path.parent / "other")

    class Dies(Counter):
        def scores(self, frames):
            if self.calls >= 8:
                raise KeyboardInterrupt
            return super().scores(frames)

    with pytest.raises(KeyboardInterrupt):
        scan(info, ws.frames(), ws, [Dies()], rate=2)
    m = Counter()
    assert scan(info, ws.frames(), ws, [m], rate=2) == whole
    assert m.calls <= 16  # the first third was not analysed again


def test_a_new_model_runs_alone_and_the_others_keep_their_results(clip):
    path, _ = clip
    info = probe(path)
    ws = Workspace(info)
    first = Counter()
    scan(info, ws.frames(), ws, [first], rate=2)

    class Second(Counter):
        id = "second"

        def scores(self, frames):
            return [{"m": x["n"] + 1} for x in super().scores(frames)]

    again, second = Counter(), Second()
    r = scan(info, ws.frames(), ws, [again, second], rate=2)
    assert again.calls == 0 and second.calls == first.calls
    assert all(s["m"] == s["n"] + 1 for s in r["samples"])


def test_still_pictures_are_scored_once_and_any_local_change_is_seen():
    base = np.full((3, 36, 64), 90, np.int16)
    noisy = base + np.random.default_rng(0).integers(-3, 4, base.shape)
    changed = base.copy()
    changed[0, 20:26, 30:36] += 80  # something small appears
    looks = [_blocks(x) for x in (base, noisy, changed, changed, base)]
    assert _still(looks) == {0: 0, 1: 0, 2: 2, 3: 2, 4: 4}
