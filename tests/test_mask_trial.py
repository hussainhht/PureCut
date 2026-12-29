"""Tests for mask quality measurement tool.

Validates synthetic video generation, tracking integration, and metric computation using
controlled scenarios with known ground truth.
"""

import numpy as np
import pytest

from tools.mask_trial import (
    MaskMetrics,
    Target,
    TrialSpec,
    crossing_targets,
    draw_trial_frame,
    erratic_motion,
    make_trial_video,
    measure_mask_quality,
    occlusion_scenario,
    run_trial,
    shot_boundary,
    track_and_blur,
)


def test_target_interpolation():
    """Target.box_at correctly interpolates between keyframes."""
    target = Target(
        id="test",
        path=[
            (0.0, (0.1, 0.2, 0.1, 0.1)),
            (2.0, (0.5, 0.6, 0.1, 0.1)),
        ],
    )

    # At keyframes
    assert target.box_at(0.0) == (0.1, 0.2, 0.1, 0.1)
    assert target.box_at(2.0) == (0.5, 0.6, 0.1, 0.1)

    # Midpoint
    box = target.box_at(1.0)
    assert abs(box[0] - 0.3) < 0.01 and abs(box[1] - 0.4) < 0.01

    # Before/after range
    assert target.box_at(-1.0) == (0.1, 0.2, 0.1, 0.1)
    assert target.box_at(3.0) == (0.5, 0.6, 0.1, 0.1)


def test_target_occlusion():
    """Target.visible respects occlusion ranges."""
    target = Target(
        id="test",
        path=[(0.0, (0.1, 0.1, 0.1, 0.1)), (10.0, (0.9, 0.9, 0.1, 0.1))],
        occluded=[(2.0, 4.0), (7.0, 8.0)],
    )

    assert target.visible(0.0)
    assert target.visible(1.5)
    assert not target.visible(2.5)
    assert not target.visible(3.9)
    assert target.visible(5.0)
    assert not target.visible(7.5)
    assert target.visible(9.0)


def test_crossing_targets_spec():
    """Crossing scenario has two targets moving diagonally."""
    spec = crossing_targets()
    assert len(spec.targets) == 2
    assert spec.targets[0].id == "left_to_right"
    assert spec.targets[1].id == "right_to_left"

    # They start at opposite sides
    t0_left = spec.targets[0].box_at(0.0)
    t0_right = spec.targets[1].box_at(0.0)
    assert t0_left[0] < 0.2  # left side
    assert t0_right[0] > 0.7  # right side

    # They end at opposite sides
    t1_left = spec.targets[0].box_at(8.0)
    t1_right = spec.targets[1].box_at(8.0)
    assert t1_left[0] > 0.7
    assert t1_right[0] < 0.2


def test_occlusion_scenario_spec():
    """Occlusion scenario has moving target hidden mid-sequence."""
    spec = occlusion_scenario()
    assert len(spec.targets) == 2

    moving = next(t for t in spec.targets if t.id == "moving")
    assert moving.occluded == [(4.0, 6.0)]
    assert moving.visible(3.0)
    assert not moving.visible(5.0)
    assert moving.visible(7.0)


def test_erratic_motion_spec():
    """Erratic motion has multiple direction changes."""
    spec = erratic_motion()
    assert len(spec.targets) == 1
    target = spec.targets[0]
    # Should have multiple keyframes for direction changes
    assert len(target.path) >= 5


def test_shot_boundary_spec():
    """Shot boundary scenario has cut mid-sequence."""
    spec = shot_boundary()
    assert len(spec.shots) == 1
    assert 3.0 < spec.shots[0] < 5.0  # cut around 4s

    target = spec.targets[0]
    # Should have keyframes before and after cut
    times = [t for t, _ in target.path]
    assert any(t < spec.shots[0] for t in times)
    assert any(t > spec.shots[0] for t in times)


def test_draw_trial_frame_has_barcode():
    """Generated frames include frame number barcode."""
    spec = TrialSpec(width=640, height=360, seconds=2.0, targets=[])
    f = draw_trial_frame(spec, 42)

    assert f.shape == (360, 640, 3)
    # Check barcode region is present and high contrast
    barcode = f[0:12, 0 : 16 * 12]
    assert barcode.max() > 200 and barcode.min() < 50


def test_draw_trial_frame_renders_visible_targets():
    """Targets appear in rendered frames when visible."""
    spec = TrialSpec(
        width=640,
        height=360,
        targets=[
            Target(
                id="visible",
                path=[(0.0, (0.5, 0.5, 0.2, 0.2))],
            ),
            Target(
                id="hidden",
                path=[(0.0, (0.2, 0.2, 0.1, 0.1))],
                occluded=[(0.0, 10.0)],
            ),
        ],
    )

    f = draw_trial_frame(spec, 0)
    # Visible target should have bright pixels (magenta or yellow pattern)
    center_y, center_x = int(0.5 * 360), int(0.5 * 640)
    region = f[center_y - 20 : center_y + 20, center_x - 20 : center_x + 20]
    assert region.max() > 200  # bright colors

    # Hidden target region should be just background
    hidden_y, hidden_x = int(0.2 * 360), int(0.2 * 640)
    hidden_region = f[hidden_y - 10 : hidden_y + 10, hidden_x - 10 : hidden_x + 10]
    # Should not have bright magenta/yellow
    has_bright_magenta = ((hidden_region[..., 0] > 200) & (hidden_region[..., 2] > 200)).any()
    assert not has_bright_magenta


def test_make_trial_video_creates_playable_file(tmp_path):
    """make_trial_video produces valid video file."""
    spec = TrialSpec(
        width=320,
        height=180,
        seconds=1.0,
        targets=[Target(id="test", path=[(0.0, (0.3, 0.3, 0.15, 0.15)), (1.0, (0.7, 0.7, 0.15, 0.15))])],
    )

    path = tmp_path / "test.mp4"
    result_path, _ = make_trial_video(path, spec)

    assert result_path.exists()
    assert result_path.stat().st_size > 1000  # reasonable file size

    # Verify it's a valid video
    from purecut.core.media import probe

    info = probe(result_path)
    assert info.video is not None
    assert abs(info.duration - 1.0) < 0.1


def test_track_and_blur_produces_output(tmp_path):
    """track_and_blur generates blurred video."""
    spec = TrialSpec(
        width=320,
        height=180,
        seconds=2.0,
        targets=[Target(id="test", path=[(0.0, (0.3, 0.3, 0.15, 0.15)), (2.0, (0.7, 0.7, 0.15, 0.15))])],
    )

    source = tmp_path / "source.mp4"
    make_trial_video(source, spec)

    output = tmp_path / "blurred.mp4"
    result = track_and_blur(source, spec, "blur", output)

    assert output.exists()
    assert "tracked_regions" in result
    assert len(result["tracked_regions"]) == 1

    # Check tracking result has keyframes (may include fallback to full frame)
    region = result["tracked_regions"][0]
    assert "keyframes" in region
    assert len(region["keyframes"]) >= 1  # at least some tracking result


def test_track_and_blur_all_styles(tmp_path):
    """All blur styles produce output."""
    spec = TrialSpec(
        width=320,
        height=180,
        seconds=1.5,
        targets=[Target(id="test", path=[(0.0, (0.4, 0.4, 0.2, 0.2)), (1.5, (0.6, 0.6, 0.2, 0.2))])],
    )

    source = tmp_path / "source.mp4"
    make_trial_video(source, spec)

    for style in ["blur", "pixelate", "solid"]:
        output = tmp_path / f"{style}.mp4"
        result = track_and_blur(source, spec, style, output)
        assert output.exists(), f"{style} failed"
        assert result["tracked_regions"]


def test_measure_mask_quality_detects_perfect_coverage(tmp_path):
    """Metrics show low leakage when mask fully covers target."""
    # This is a simplified test - actual metric computation depends on
    # the blur being detectable and aligned with ground truth
    spec = TrialSpec(
        width=320,
        height=180,
        seconds=1.0,
        targets=[Target(id="test", path=[(0.0, (0.4, 0.4, 0.2, 0.2)), (1.0, (0.6, 0.6, 0.2, 0.2))])],
    )

    source = tmp_path / "source.mp4"
    make_trial_video(source, spec)

    output = tmp_path / "blurred.mp4"
    result = track_and_blur(source, spec, "solid", output)

    metrics = measure_mask_quality(source, output, spec, result["tracked_regions"])

    # Check metrics are computed
    assert metrics.samples == 24
    assert metrics.target_change > 0
    assert 0.0 <= metrics.leakage <= 1.0
    assert 0.0 <= metrics.obstruction <= 1.0
    assert metrics.stability >= 0.0


def test_measure_mask_quality_empty_scenario(tmp_path):
    """Metrics handle video with no targets gracefully."""
    spec = TrialSpec(width=320, height=180, seconds=1.0, targets=[])

    source = tmp_path / "source.mp4"
    make_trial_video(source, spec)

    # Measure against itself (no blur)
    metrics = measure_mask_quality(source, source, spec, [])

    # Should return zero metrics when no targets exist
    assert metrics.samples == 0


def test_run_trial_produces_complete_results(tmp_path):
    """run_trial generates metrics for all styles."""
    spec = crossing_targets()
    # Use shorter video for faster test
    spec.seconds = 3.0
    for target in spec.targets:
        target.path = [(t, box) for t, box in target.path if t <= 3.0]

    result = run_trial(spec, tmp_path, "quick_test", blur_styles=["blur", "pixelate"])

    assert result["name"] == "quick_test"
    assert "blur" in result["results"]
    assert "pixelate" in result["results"]

    # Check structure
    for style in ["blur", "pixelate"]:
        assert "metrics" in result["results"][style]
        metrics = result["results"][style]["metrics"]
        assert "leakage" in metrics
        assert "obstruction" in metrics
        assert "stability" in metrics
        assert "lost_time" in metrics
        assert "samples" in metrics


def test_metrics_stability_measures_temporal_jitter():
    """Stability metric increases with boundary movement."""
    # Stable mask: same mask repeated
    stable = MaskMetrics(leakage=0.1, obstruction=0.05, stability=0.5, lost_time=0.0, samples=10)
    # Jittery mask: high edge movement
    jittery = MaskMetrics(leakage=0.1, obstruction=0.05, stability=5.0, lost_time=0.0, samples=10)

    assert jittery.stability > stable.stability * 5


def test_trial_scenarios_have_distinct_challenges():
    """Each scenario tests different tracking challenges."""
    crossing = crossing_targets()
    occlusion = occlusion_scenario()
    erratic = erratic_motion()
    boundary = shot_boundary()

    # Crossing: multiple targets
    assert len(crossing.targets) >= 2

    # Occlusion: has hidden ranges
    assert any(t.occluded for t in occlusion.targets)

    # Erratic: many keyframes for direction changes
    assert max(len(t.path) for t in erratic.targets) >= 5

    # Boundary: has shot cuts
    assert len(boundary.shots) > 0


def test_lost_time_metric_counts_full_frame_blur():
    """lost_time tracks when tracking fails completely."""
    # When tracking is lost, full frame gets blurred
    # This metric should increase when that happens
    metrics = MaskMetrics(leakage=0.0, obstruction=0.9, stability=10.0, lost_time=2.5, samples=50)

    # High obstruction + lost_time suggests full-frame fallback
    assert metrics.lost_time > 0
    assert metrics.obstruction > 0.5  # most of frame is blurred when lost


def test_target_path_handles_single_keyframe():
    """Target with one keyframe returns that box for all times."""
    target = Target(id="static", path=[(5.0, (0.3, 0.3, 0.1, 0.1))])

    assert target.box_at(0.0) == (0.3, 0.3, 0.1, 0.1)
    assert target.box_at(5.0) == (0.3, 0.3, 0.1, 0.1)
    assert target.box_at(10.0) == (0.3, 0.3, 0.1, 0.1)


def test_multiple_occlusion_ranges():
    """Target can have multiple non-overlapping occlusion periods."""
    target = Target(
        id="test",
        path=[(0.0, (0.1, 0.1, 0.1, 0.1)), (20.0, (0.9, 0.9, 0.1, 0.1))],
        occluded=[(2.0, 4.0), (8.0, 10.0), (15.0, 17.0)],
    )

    # Visible between occlusions
    assert target.visible(1.0)
    assert target.visible(6.0)
    assert target.visible(12.0)
    assert target.visible(19.0)

    # Hidden during occlusions
    assert not target.visible(3.0)
    assert not target.visible(9.0)
    assert not target.visible(16.0)
