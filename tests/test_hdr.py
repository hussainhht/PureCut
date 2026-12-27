import json
from types import SimpleNamespace

import pytest

from purecut.adapters.ffmpeg import hdr
from purecut.core.media import probe
from purecut.core.proc import ffmpeg_base, run

DISPLAY = {
    "side_data_type": "Mastering display metadata",
    "green_x": "0.265", "green_y": "69/100",
    "blue_x": "7500/50000", "blue_y": "0.06",
    "red_x": "34000/50000", "red_y": "8/25",
    "white_point_x": "0.3127", "white_point_y": "0.329",
    "max_luminance": "1000/1", "min_luminance": "1/200",
}
LIGHT = {"side_data_type": "Content light level metadata", "max_content": 1000, "max_average": "400"}
MASTER = "master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,50)"
CLL = "max-cll=1000,400"


def read(monkeypatch, *rows):
    info = SimpleNamespace(path="movie.mkv", video=SimpleNamespace(index=2, hdr=True))
    stdout = json.dumps({"frames": [{"side_data_list": [row]} for row in rows]})

    def fake_run(cmd, check):
        assert cmd[cmd.index("-select_streams") + 1] == "2"
        return SimpleNamespace(stdout=stdout, returncode=0)

    monkeypatch.setattr(hdr, "run", fake_run)
    return hdr.read_static(info)


def test_hdr_units_and_order(monkeypatch):
    assert hdr.x265_params(read(monkeypatch, LIGHT, DISPLAY)) == f"{MASTER}:{CLL}"


def test_incomplete_records_are_independent(monkeypatch):
    partial = {k: v for k, v in DISPLAY.items() if k != "green_y"}
    assert hdr.x265_params(read(monkeypatch, partial, LIGHT)) == CLL
    assert hdr.x265_params(read(monkeypatch, DISPLAY, {"side_data_type": LIGHT["side_data_type"], "max_content": 800})) == MASTER
    assert read(monkeypatch, partial, {"side_data_type": DISPLAY["side_data_type"], "green_y": "0.69"}) == {}


@pytest.mark.parametrize("bad", ["1/0", "garbage", "NaN", -1, None, {}, "1:other-option=2"])
def test_bad_metadata(monkeypatch, bad):
    static = read(monkeypatch, None, {**DISPLAY, "min_luminance": bad}, {**LIGHT, "max_average": bad})
    assert static == {}
    assert hdr.x265_params(static) == ""


def test_sdr_skips_probe(monkeypatch):
    monkeypatch.setattr(hdr, "run", lambda *a, **kw: pytest.fail("Unexpected ffprobe"))
    assert hdr.read_static(SimpleNamespace(video=SimpleNamespace(hdr=False))) == {}


def test_pq_round_trip(tmp_path):
    src, dst = tmp_path / "src.mp4", tmp_path / "dst.mp4"

    def encode(inputs, params, path):
        run(ffmpeg_base() + inputs + [
            "-c:v", "libx265", "-preset", "ultrafast", "-pix_fmt", "yuv420p10le", "-color_primaries", "bt2020",
            "-colorspace", "bt2020nc", "-color_trc", "smpte2084", "-x265-params",
            f"log-level=error:pools=none:frame-threads=1:repeat-headers=1:hdr10-opt=1:{params}", "-tag:v", "hvc1", path,
        ])

    source = "color=size=320x180:rate=5:duration=1,format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc"
    encode(["-f", "lavfi", "-i", source], f"{MASTER}:{CLL}", src)
    before = hdr.read_static(probe(src))
    assert hdr.x265_params(before) == f"{MASTER}:{CLL}"
    encode(["-i", src], hdr.x265_params(before), dst)
    after = probe(dst)
    assert after.video.ten_bit and after.video.color["trc"] == "smpte2084"
    assert hdr.read_static(after) == before
