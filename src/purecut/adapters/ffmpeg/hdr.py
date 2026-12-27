"""Read complete HDR10 static metadata records from the selected video stream."""

from __future__ import annotations

import json
from fractions import Fraction

from ...core.media import MediaInfo
from ...core.proc import run, tool

# Frame probing and x265 formatting adapted from PureFrame pureframe/pipeline/probe.py
# and pureframe/utils/ffmpeg.py (MIT, see THIRD_PARTY_NOTICES.md).


def _units(value: object, scale: int, limit: int) -> int:
    number = Fraction(str(value)) * scale
    if not 0 <= number <= limit or (scale == 1 and number.denominator != 1):
        raise ValueError("Invalid HDR metadata")
    return round(number)


def _display(row: dict) -> str:
    def point(name: str) -> str:
        x = _units(row[name + "_x"], 50000, 50000)
        y = _units(row[name + "_y"], 50000, 50000)
        return f"({x},{y})"

    high = _units(row["max_luminance"], 10000, 0xFFFFFFFF)
    low = _units(row["min_luminance"], 10000, 0xFFFFFFFF)
    if high <= low:
        raise ValueError("Invalid mastering luminance")
    return f"G{point('green')}B{point('blue')}R{point('red')}WP{point('white_point')}L({high},{low})"


def read_static(info: MediaInfo) -> dict:
    """First valid master_display and max_cll, independently, in x265 units."""
    if not info.video or not info.video.hdr:
        return {}
    res = run(
        [tool("ffprobe"), "-v", "error", "-select_streams", str(info.video.index), "-read_intervals", "%+#5",
         "-show_frames", "-of", "json", info.path], check=False,
    )
    if res.returncode:
        return {}
    try:
        data = json.loads(res.stdout)
    except ValueError:
        return {}
    if not isinstance(data, dict) or not isinstance(data.get("frames"), list):
        return {}
    static = {}
    for frame in data["frames"]:
        if not isinstance(frame, dict) or not isinstance(frame.get("side_data_list"), list):
            continue
        for row in frame["side_data_list"]:
            if not isinstance(row, dict):
                continue
            kind = row.get("side_data_type")
            try:
                if kind == "Mastering display metadata" and "master_display" not in static:
                    static["master_display"] = _display(row)
                if kind == "Content light level metadata" and "max_cll" not in static:
                    cll = _units(row["max_content"], 1, 65535)
                    fall = _units(row["max_average"], 1, 65535)
                    static["max_cll"] = f"{cll},{fall}"
            except (KeyError, ValueError, ZeroDivisionError):
                continue
    return static


def x265_params(static: dict) -> str:
    """Extra options for the existing -x265-params argument."""
    return ":".join(f"{key.replace('_', '-')}={static[key]}" for key in ("master_display", "max_cll") if static.get(key))
