"""Quantify mask quality under challenging tracking scenarios.

Creates synthetic videos with moving targets that cross paths, occlude each other, or move
erratically. Runs PureCut tracking and rendering, then measures:
- Leakage: unblurred pixels inside target regions
- Obstruction: blurred pixels outside any target region
- Stability: temporal jitter in mask boundaries

Compares blur/pixelate/solid styles and evaluates fallback behavior when tracking is lost.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from purecut.adapters.ffmpeg.frames import stream
from purecut.adapters.ffmpeg.render import render
from purecut.core.media import probe
from purecut.core.policy import load_policy
from purecut.core.proc import Pipe, ffmpeg_base
from purecut.core.resolve import BlurOp, RenderPlan
from purecut.core.timeline import SourceItem, Timeline
from purecut.core.workspace import Workspace
from purecut.demo import BITS, CELL, write_wav
from purecut.editors.masks import MaskPainter, mask_size
from purecut.editors.tracking import track_region


@dataclass
class Target:
    """A moving region to track and blur."""

    id: str
    path: list[tuple[float, tuple[float, float, float, float]]]  # (time, box) keyframes
    occluded: list[tuple[float, float]] = field(default_factory=list)  # time ranges when target is hidden

    def box_at(self, t: float) -> tuple[float, float, float, float]:
        """Interpolated box at time t."""
        if t <= self.path[0][0]:
            return self.path[0][1]
        if t >= self.path[-1][0]:
            return self.path[-1][1]
        for i in range(len(self.path) - 1):
            t0, b0 = self.path[i]
            t1, b1 = self.path[i + 1]
            if t0 <= t <= t1:
                u = (t - t0) / max(1e-9, t1 - t0)
                return tuple(a + (b - a) * u for a, b in zip(b0, b1))
        return self.path[-1][1]

    def visible(self, t: float) -> bool:
        """Is target visible at time t?"""
        if not self.occluded:
            return True
        return not any(a <= t < b for a, b in self.occluded)


@dataclass
class TrialSpec:
    """Test scenario specification."""

    width: int = 640
    height: int = 360
    fps: Fraction = Fraction(24)
    seconds: float = 10.0
    targets: list[Target] = field(default_factory=list)
    shots: tuple[float, ...] = ()  # cut times


def crossing_targets() -> TrialSpec:
    """Two targets crossing paths diagonally."""
    return TrialSpec(
        seconds=8.0,
        targets=[
            Target(
                id="left_to_right",
                path=[
                    (0.0, (0.1, 0.3, 0.12, 0.12)),
                    (8.0, (0.75, 0.6, 0.12, 0.12)),
                ],
            ),
            Target(
                id="right_to_left",
                path=[
                    (0.0, (0.75, 0.3, 0.12, 0.12)),
                    (8.0, (0.1, 0.6, 0.12, 0.12)),
                ],
            ),
        ],
    )


def occlusion_scenario() -> TrialSpec:
    """One target passes behind another."""
    return TrialSpec(
        seconds=10.0,
        targets=[
            Target(
                id="stationary",
                path=[
                    (0.0, (0.4, 0.4, 0.2, 0.2)),
                    (10.0, (0.4, 0.4, 0.2, 0.2)),
                ],
            ),
            Target(
                id="moving",
                path=[
                    (0.0, (0.1, 0.45, 0.1, 0.1)),
                    (10.0, (0.8, 0.45, 0.1, 0.1)),
                ],
                occluded=[(4.0, 6.0)],  # hidden behind stationary for 2 seconds
            ),
        ],
    )


def erratic_motion() -> TrialSpec:
    """Single target with sudden direction changes."""
    path = []
    t = 0.0
    for _ in range(8):
        x = 0.1 + 0.7 * (t / 10.0 + 0.1 * math.sin(t * 2))
        y = 0.3 + 0.4 * math.sin(t * 1.5)
        path.append((t, (x - 0.06, y - 0.06, 0.12, 0.12)))
        t += 1.5
    return TrialSpec(seconds=10.0, targets=[Target(id="erratic", path=path)])


def shot_boundary() -> TrialSpec:
    """Target tracked through a cut."""
    return TrialSpec(
        seconds=8.0,
        shots=(4.0,),
        targets=[
            Target(
                id="through_cut",
                path=[
                    (0.0, (0.2, 0.3, 0.15, 0.15)),
                    (3.9, (0.5, 0.5, 0.15, 0.15)),
                    (4.1, (0.55, 0.52, 0.15, 0.15)),  # slight jump at cut
                    (8.0, (0.75, 0.6, 0.15, 0.15)),
                ],
            ),
        ],
    )


def draw_trial_frame(spec: TrialSpec, n: int) -> np.ndarray:
    """Render frame n with visible targets as colored discs."""
    t = n / float(spec.fps)
    # Determine shot
    shot = sum(t >= c for c in spec.shots)
    # Background with per-shot tint
    rng = np.random.default_rng(100 + shot)
    small = rng.integers(60, 150, (spec.height // 20 + 1, spec.width // 20 + 1, 3), dtype=np.uint8)
    img = np.repeat(np.repeat(small, 20, 0), 20, 1)[: spec.height, : spec.width]
    tint = np.array([(1.0, 0.8, 0.7), (0.7, 1.0, 0.8), (0.75, 0.8, 1.0)][shot % 3])
    f = (img * tint).astype(np.uint8)

    # Draw targets
    colors = [(255, 0, 255), (255, 255, 0), (0, 255, 255), (255, 128, 0)]
    for i, target in enumerate(spec.targets):
        if not target.visible(t):
            continue
        box = target.box_at(t)
        x, y, w, h = box[0] * spec.width, box[1] * spec.height, box[2] * spec.width, box[3] * spec.height
        cx, cy = x + w / 2, y + h / 2
        yy, xx = np.mgrid[0 : spec.height, 0 : spec.width].astype(np.float32)
        inside = ((xx + 0.5 - cx) / (w / 2)) ** 2 + ((yy + 0.5 - cy) / (h / 2)) ** 2 <= 1
        # Textured pattern
        check = ((np.floor((xx - x) / 6) + np.floor((yy - y) / 6)) % 2) > 0
        color = colors[i % len(colors)]
        f[inside & check] = color
        alt = tuple(max(0, c - 50) for c in color)
        f[inside & ~check] = alt

    # Barcode
    for k in range(BITS):
        f[0:CELL, k * CELL : (k + 1) * CELL] = 235 if n >> k & 1 else 16

    return f


def make_trial_video(path: Path, spec: TrialSpec) -> tuple[Path, TrialSpec]:
    """Create synthetic video with moving targets."""
    if path.exists() or path.with_suffix(".wav").exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = round(spec.seconds * spec.fps)
    audio = make_audio_silent(spec)
    wav = path.with_suffix(".wav")
    write_wav(wav, audio, 48000)

    cmd = ffmpeg_base() + [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{spec.width}x{spec.height}",
        "-r",
        f"{spec.fps.numerator}/{spec.fps.denominator}",
        "-i",
        "pipe:0",
        "-i",
        str(wav),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        "-y",
        str(path),
    ]

    with Pipe([a for a in cmd if a != "-nostdin"], stdin=True) as pipe:
        for n in range(frames):
            f = draw_trial_frame(spec, n)
            if not pipe.write(f.tobytes()):
                break

    wav.unlink(missing_ok=True)
    return path, spec


def make_audio_silent(spec: TrialSpec) -> np.ndarray:
    """Quiet audio to meet format requirements."""
    n = round(spec.seconds * 48000)
    return np.zeros((n, 2), dtype=np.float32)


@dataclass
class MaskMetrics:
    """Quality measurements for a rendered mask."""

    leakage: float  # fraction of target pixels left unmasked
    obstruction: float  # fraction of non-target pixels incorrectly masked
    stability: float  # changed mask area fraction between consecutive frames
    lost_time: float  # total seconds where tracking was lost (full-frame blur)
    samples: int  # number of frames analyzed
    target_change: float = 0.0


def measure_mask_quality(
    video_path: Path,
    output_path: Path,
    spec: TrialSpec,
    tracked_regions: list[dict],
) -> MaskMetrics:
    """Paint the actual tracking result at every source timestamp.

    Coverage uses the mask before codec loss. Decoded colour change is a
    separate diagnostic, never a substitute for geometry or human judgement.
    """
    src, out = probe(video_path), probe(output_path)
    table = Workspace(src).frames()
    w, h = spec.width, spec.height
    op = BlurOp(0, table.end, tuple(tracked_regions), "blur", 1, 0.02, "trial_test")
    painter = MaskPainter([op], mask_size(w, h), float(table.fps))
    y, x = np.ogrid[:h, :w]
    missed = obstruction = stability = lost = change = 0.0
    previous = None
    n = 0
    # These generated clips have constant presentation intervals and no cuts in the EDL.
    pairs = zip(stream(src, size=(w, h)), stream(out, size=(w, h)), strict=True)
    for i, (before, after) in enumerate(pairs):
        t, end = table.time(i), table.time(i + 1)
        truth = np.zeros((h, w), bool)
        for target in spec.targets:
            if target.visible(t):
                a, b, dw, dh = target.box_at(t)
                dx = ((x + 0.5) / w - a) * 2 / dw - 1
                dy = ((y + 0.5) / h - b) * 2 / dh - 1
                truth |= dx**2 + dy**2 <= 1
        truth[:CELL, :BITS * CELL] = False
        if not truth.any():
            continue
        mask = cv2.resize(painter.paint(t, end), (w, h))
        full = mask == 255
        missed += 1 - full[truth].mean()
        obstruction += (mask[~truth] > 0).mean()
        change += np.abs(before[truth].astype(np.float32) - after[truth]).mean()
        if previous is not None:
            stability += (previous != full).mean()
        previous = full
        if full.all():
            lost += end - t
        n += 1
    if not n:
        return MaskMetrics(0, 0, 0, 0, 0)
    return MaskMetrics(missed / n, obstruction / n, stability / max(1, n - 1), lost, n, float(change / n))


def track_and_blur(
    video_path: Path,
    spec: TrialSpec,
    blur_style: Literal["blur", "pixelate", "solid"],
    output_path: Path,
    *, oracle: bool = False,
) -> dict:
    """Apply PureCut tracking and blurring to synthetic video.

    Returns tracking result with keyframes and lost ranges.
    """
    if output_path.exists():
        raise FileExistsError(output_path)
    info = probe(video_path)
    ws = Workspace(info)
    frames = ws.frames()

    # Use sparse path anchors as simulated detections, optionally adding oracle updates.
    regions = []
    for target in spec.targets:
        # Sample keyframes at reasonable intervals
        keyframes = []
        times = {t for t, _ in target.path if 0 <= t < spec.seconds}
        if oracle:
            times.update(range(math.ceil(spec.seconds)))
        for t in sorted(times):
            if target.visible(t):
                keyframes.append({"t": t, "box": list(target.box_at(t))})
        if keyframes:
            region = {"keyframes": keyframes, "id": target.id}
            if target.occluded:
                # Mark occluded ranges
                region["occluded"] = target.occluded
            regions.append(region)

    # Track each region
    shots = [(0.0, spec.seconds)]
    if spec.shots:
        shots = []
        prev = 0.0
        for cut in spec.shots:
            shots.append((prev, cut))
            prev = cut
        shots.append((prev, spec.seconds))

    tracked_regions = []
    for region in regions:
        tracked = track_region(info, region, 0.0, frames.end, shots)
        tracked_regions.append(tracked)

    # Create blur operation
    blur_op = BlurOp(
        start=0.0,
        end=spec.seconds,
        style=blur_style,
        strength=1.0,
        feather=0.02,
        colour=1.0,
        regions=tuple(tracked_regions),
        decision="trial_test",
    )

    # Render
    plan = RenderPlan(
        timeline=Timeline(items=[SourceItem(start=0.0, end=frames.end, f0=0, f1=len(frames))], source_end=frames.end),
        blurs=[blur_op],
        audio=[],
        removed=[],
        audio_tracks=[a.ordinal for a in info.audio],
        subtitle_tracks=[],
        sidecars=[],
    )

    from purecut.adapters.ffmpeg.render import Options

    opt = Options(blur_style=blur_style, smart_copy=False)
    policy = load_policy()
    result = render(info, frames, plan, policy, ws, output_path, opt)

    return {
        "tracked_regions": tracked_regions,
        "output": str(result.output),
    }


def run_trial(
    spec: TrialSpec,
    output_dir: Path,
    name: str,
    blur_styles: list[str] | None = None,
    *, oracle: bool = False,
) -> dict:
    """Run complete trial: generate video, track, blur, measure.

    Returns metrics for each blur style.
    """
    if blur_styles is None:
        blur_styles = ["blur", "pixelate", "solid"]

    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / f"{name}_source.mp4"
    make_trial_video(video_path, spec)

    results = {}
    for style in blur_styles:
        output_path = output_dir / f"{name}_{style}.mp4"
        track_result = track_and_blur(video_path, spec, style, output_path, oracle=oracle)

        metrics = measure_mask_quality(video_path, output_path, spec, track_result["tracked_regions"])

        results[style] = {
            "metrics": {
                "leakage": round(metrics.leakage, 4),
                "obstruction": round(metrics.obstruction, 4),
                "stability": round(metrics.stability, 4),
                "lost_time": round(metrics.lost_time, 2),
                "samples": metrics.samples,
                "target_change": round(metrics.target_change, 2),
            },
            "tracked_regions": track_result["tracked_regions"],
        }

    return {
        "name": name,
        "spec": {
            "width": spec.width,
            "height": spec.height,
            "fps": f"{spec.fps.numerator}/{spec.fps.denominator}",
            "seconds": spec.seconds,
            "num_targets": len(spec.targets) if spec.targets else 0,
        },
        "results": results,
    }


def compare_trials(output_dir: Path, *, oracle: bool = False) -> dict:
    """Run all standard trials and compare results."""
    scenarios = [
        ("crossing", crossing_targets()),
        ("occlusion", occlusion_scenario()),
        ("erratic", erratic_motion()),
        ("shot_boundary", shot_boundary()),
    ]

    all_results = {}
    for name, spec in scenarios:
        print(f"Running trial: {name}")
        result = run_trial(spec, output_dir / name, name, oracle=oracle)
        all_results[name] = result

    # Aggregate metrics
    summary = {}
    for style in ["blur", "pixelate", "solid"]:
        style_metrics = {
            "leakage": [],
            "obstruction": [],
            "stability": [],
            "lost_time": [],
        }
        for scenario_name, scenario_result in all_results.items():
            if style in scenario_result["results"]:
                m = scenario_result["results"][style]["metrics"]
                style_metrics["leakage"].append(m["leakage"])
                style_metrics["obstruction"].append(m["obstruction"])
                style_metrics["stability"].append(m["stability"])
                style_metrics["lost_time"].append(m["lost_time"])

        summary[style] = {
            "mean_leakage": round(np.mean(style_metrics["leakage"]), 4),
            "mean_obstruction": round(np.mean(style_metrics["obstruction"]), 4),
            "mean_stability": round(np.mean(style_metrics["stability"]), 4),
            "total_lost_time": round(sum(style_metrics["lost_time"]), 2),
        }

    return {
        "scenarios": all_results,
        "summary": summary,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--oracle", action="store_true", help="also supply perfect visible boxes each second")
    args = parser.parse_args()
    output = args.output
    if (output / "report.json").exists():
        parser.error("choose a new output directory")
    results = compare_trials(output, oracle=args.oracle)
    report = output / "report.json"
    report.write_text(json.dumps(results, indent=2))
    print(f"\nResults written to {report}")
    print("\n=== Summary ===")
    for style, metrics in results["summary"].items():
        print(f"\n{style}:")
        for key, val in metrics.items():
            print(f"  {key}: {val}")
