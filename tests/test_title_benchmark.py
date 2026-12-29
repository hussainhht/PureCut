"""Tests for tools/title_benchmark.py (synthetic fixtures only)."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

TOOL_PATH = Path(__file__).resolve().parent.parent / "tools" / "title_benchmark.py"
SPEC = importlib.util.spec_from_file_location("title_benchmark", TOOL_PATH)
assert SPEC and SPEC.loader
tb = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = tb
SPEC.loader.exec_module(tb)


def _title(
    title_id: str,
    *,
    duration: float = 100.0,
    split: str | None = None,
    reviewed=None,
    labels=(),
    media_group: str | None = None,
    content_sha256: str | None = None,
) -> dict:
    doc = {
        "title_id": title_id,
        "split": split,
        "duration": duration,
        "media_group": media_group,
        "content_sha256": content_sha256,
        "labels": list(labels),
    }
    if reviewed is not None:
        doc["reviewed"] = list(reviewed)
    return doc


def test_explicit_reviewed_ranges_required_and_enforced():
    # Missing 'reviewed' key must fail loudly rather than assuming full coverage.
    no_rev = {"version": "1.0", "titles": [_title("t1", split="dev")]}
    res = tb.validate_manifest(no_rev)
    assert not res["valid"]
    assert any("reviewed" in e for e in res["errors"])

    # Empty reviewed=[] is valid (explicitly unreviewed) and warns.
    empty_rev = {"version": "1.0", "titles": [_title("t1", split="dev", reviewed=[])]}
    res_empty = tb.validate_manifest(empty_rev)
    assert res_empty["valid"]
    assert res_empty["summary"]["reviewed_seconds"] == 0.0
    assert res_empty["summary"]["unreviewed_seconds"] == 100.0
    assert any("zero explicitly reviewed" in w for w in res_empty["warnings"])

    # Label extending outside explicitly reviewed window must fail validation.
    outside = {
        "version": "1.0",
        "titles": [
            _title(
                "t1",
                split="dev",
                reviewed=[[10.0, 20.0]],
                labels=[{"label": "nudity", "start": 18.0, "end": 22.0}],
            )
        ],
    }
    res_out = tb.validate_manifest(outside)
    assert not res_out["valid"]
    assert any("outside explicitly reviewed" in e for e in res_out["errors"])


def test_reviewed_to_unlabelled_merges_and_complements():
    unlab = tb.reviewed_to_unlabelled(100.0, [(10.0, 30.0), (20.0, 40.0), (70.0, 80.0)])
    assert unlab == [[0.0, 10.0], [40.0, 70.0], [80.0, 100.0]]


def test_disjointness_checks_and_group_assignment():
    # Explicit media_group leak across splits is rejected.
    leaked_group = {
        "version": "1.0",
        "titles": [
            _title("d1", split="dev", reviewed=[[0, 100]], media_group="franchise_x"),
            _title("h1", split="held_out", reviewed=[[0, 100]], media_group="franchise_x"),
        ],
    }
    res = tb.validate_manifest(leaked_group, require_splits=True)
    assert not res["valid"]
    assert any("media_group" in e for e in res["errors"])

    # Explicit content_sha256 leak across splits is rejected.
    leaked_hash = {
        "version": "1.0",
        "titles": [
            _title("d1", split="dev", reviewed=[[0, 100]], content_sha256="a" * 64),
            _title("h1", split="held_out", reviewed=[[0, 100]], content_sha256="A" * 64),
        ],
    }
    res_h = tb.validate_manifest(leaked_hash, require_splits=True)
    assert not res_h["valid"]
    assert any("content_sha256" in e for e in res_h["errors"])

    # Automatic assignment keeps shared media_group and content_sha256 together.
    raw = {
        "version": "1.0",
        "titles": [
            _title("t1", reviewed=[[0, 100]], media_group="g1"),
            _title("t2", reviewed=[[0, 100]], media_group="g1"),
            _title("t3", reviewed=[[0, 100]], content_sha256="b" * 64),
            _title("t4", reviewed=[[0, 100]], content_sha256="b" * 64),
        ],
    }
    frozen = tb.freeze_manifest(raw, dev_ratio=0.5, seed=7, timestamp="2026-01-01T00:00:00Z")
    assert tb.verify_freeze(frozen)["valid"]
    by_id = {t["title_id"]: t["split"] for t in frozen["titles"]}
    assert by_id["t1"] == by_id["t2"]
    assert by_id["t3"] == by_id["t4"]
    assert by_id["t1"] != by_id["t3"]


def test_freeze_detects_tampering():
    manifest, _ = tb.build_synthetic_demo()
    assert tb.verify_freeze(manifest)["valid"]

    # Tamper with a held-out label.
    tampered_label = copy.deepcopy(manifest)
    held_title = next(t for t in tampered_label["titles"] if t["split"] == "held_out")
    held_title["labels"][0]["end"] += 1.0
    check = tb.verify_freeze(tampered_label)
    assert not check["valid"]
    assert any("held_out_sha256" in e for e in check["errors"])

    # Swap a title between splits.
    swapped = copy.deepcopy(manifest)
    swapped["titles"][0]["split"] = "held_out"
    check_swap = tb.verify_freeze(swapped)
    assert not check_swap["valid"]
    assert any("dev_titles" in e or "dev_sha256" in e for e in check_swap["errors"])

    # Missing freeze block rejected.
    unfrozen = copy.deepcopy(manifest)
    del unfrozen["freeze"]
    assert not tb.verify_freeze(unfrozen)["valid"]


def test_score_split_reuses_evaluate_and_checks_identities():
    manifest, predictions = tb.build_synthetic_demo()
    dev = tb.score_split(manifest, predictions, split="dev", tolerance=0.5, bootstrap_resamples=300, bootstrap_seed=11)
    held = tb.score_split(
        manifest, predictions, split="held_out", tolerance=0.5, bootstrap_resamples=300, bootstrap_seed=11
    )

    # Dev: 3 titles * 600s = 1800s total; 60s unreviewed in syn_dev_01 -> 1740s reviewed.
    assert dev["sample_size"]["titles_scored"] == 3
    assert dev["sample_size"]["reviewed_seconds"] == pytest.approx(1740.0)
    assert dev["sample_size"]["unreviewed_seconds"] == pytest.approx(60.0)

    # Exact duration identities hold for both exact and tolerant passes.
    for report in (dev, held):
        for pass_name in ("exact", "tolerant"):
            row = report[pass_name]["overall"]
            assert row["covered_seconds"] + row["missed_seconds"] == pytest.approx(row["labelled_seconds"])
            assert row["covered_seconds"] + row["excess_seconds"] == pytest.approx(row["found_seconds"])
            assert row["events_hit"] + row["events_missed"] == row["labelled"]

    # Dev nudity [30, 34] predicted [30.25, 34.25]: exact overlap is 3.75/4.0, tolerant event hit = 1.
    r3_dev = dev["tolerant"]["rules"]["R3"]
    assert r3_dev["time_recall"] == pytest.approx(3.75 / 4.0)
    assert r3_dev["time_precision"] == pytest.approx(3.75 / 4.0)
    assert r3_dev["event_recall"] == pytest.approx(1.0)
    assert r3_dev["false_alarms_count"] == 0

    # Predictions inside unreviewed gaps do not count as false alarms.
    # Dev has only 1 tolerance-adjusted false alarm: gore [85, 88] on combat label.
    assert dev["tolerant"]["overall"]["false_alarms_count"] == 1
    assert dev["tolerant"]["overall"]["false_alarms_per_hour"] == pytest.approx(3600.0 / 1740.0)

    # Held-out: gore [600, 606] mislabelled as nudity -> R5 miss and R3 false alarm.
    assert held["tolerant"]["rules"]["R5"]["events_missed"] == 1
    assert held["tolerant"]["rules"]["R3"]["false_alarms_count"] == 1
    # intimate_audio [400, 404] missed.
    assert held["tolerant"]["rules"]["R2"]["events_missed"] == 1
    # Bootstrap is deterministic with identical seed.
    held_repeat = tb.score_split(
        manifest, predictions, split="held_out", tolerance=0.5, bootstrap_resamples=300, bootstrap_seed=11
    )
    assert held["tolerant"]["overall"]["uncertainty"]["bootstrap"] == held_repeat["tolerant"]["overall"]["uncertainty"]["bootstrap"]
    # Warnings clearly report synthetic fixture, small title count, low events, short exposure, held-out caution.
    joined_warnings = " ".join(held["warnings"]).lower()
    assert "synthetic" in joined_warnings
    assert "small title count" in joined_warnings
    assert "held-out" in joined_warnings


def test_score_split_supports_external_prediction_files(tmp_path):
    raw = {
        "version": "1.0",
        "titles": [
            _title("d1", split="dev", reviewed=[[0, 100]], labels=[{"label": "nudity", "start": 10, "end": 12}]),
            _title("h1", split="held_out", reviewed=[[0, 100]], labels=[]),
        ],
    }
    frozen = tb.freeze_manifest(raw, timestamp="2026-01-01T00:00:00Z")
    pred_file = tmp_path / "d1_edl.json"
    pred_file.write_text(
        json.dumps({"decisions": [{"category": "nudity", "status": "approved", "start": 10, "end": 12}]}),
        encoding="utf-8",
    )
    report = tb.score_split(
        frozen,
        {"d1": "d1_edl.json", "h1": {"signals": []}},
        split="dev",
        base_dir=tmp_path,
        bootstrap_resamples=0,
    )
    assert report["tolerant"]["overall"]["events_hit"] == 1
    assert report["tolerant"]["overall"]["time_recall"] == pytest.approx(1.0)
    assert report["tolerant"]["overall"]["uncertainty"]["bootstrap"]["available"] is False
    # Zero false alarms with positive exposure produces warning referencing Poisson upper bound.
    assert any("zero tolerance-adjusted false alarms" in w.lower() for w in report["warnings"])
    assert any("zero observed event misses" in w.lower() for w in report["warnings"])


def test_uncertainty_intervals_exact_values():
    assert tb.wilson_ci(0, 0) is None
    w0 = tb.wilson_ci(0, 10)
    assert w0 is not None
    assert w0["lower"] == 0.0
    assert w0["upper"] == pytest.approx((tb.Z_95**2) / (10.0 + tb.Z_95**2), rel=1e-6)

    w10 = tb.wilson_ci(10, 10)
    assert w10 is not None
    assert w10["lower"] == pytest.approx(1.0 - w0["upper"], rel=1e-6)
    assert w10["upper"] == 1.0

    assert tb.poisson_rate_ci(0, 0.0) is None
    p0 = tb.poisson_rate_ci(0, 2.0)
    assert p0 is not None
    assert p0["lower"] == 0.0
    assert p0["upper"] == pytest.approx(-math.log(0.025) / 2.0, rel=1e-6)

    p1 = tb.poisson_rate_ci(1, 1.0)
    assert p1 is not None
    assert p1["lower"] == pytest.approx(-math.log(0.975), rel=1e-6)
    assert p1["upper"] == pytest.approx(5.571643, rel=1e-5)

    p_large = tb.poisson_rate_ci(600, 10.0)
    assert p_large is not None
    assert p_large["lower"] < 60.0 < p_large["upper"]


def test_inter_annotator_agreement_uses_shared_reviewed_windows():
    ann_a = _title(
        "t1",
        duration=100.0,
        reviewed=[[0.0, 50.0]],
        labels=[
            {"label": "nudity", "start": 10.0, "end": 20.0},
            {"label": "gore", "start": 30.0, "end": 34.0},
        ],
    )
    ann_b = _title(
        "t1",
        duration=100.0,
        reviewed=[[0.0, 40.0], [60.0, 80.0]],
        labels=[
            {"label": "nudity", "start": 10.0, "end": 20.0},
            {"label": "nudity", "start": 65.0, "end": 70.0},  # outside shared window
        ],
    )
    agr = tb.compare_annotations(ann_a, ann_b, tolerance=0.0)
    assert agr["reviewed_overlap_seconds"] == pytest.approx(40.0)
    assert agr["reviewed_only_a_seconds"] == pytest.approx(10.0)
    assert agr["reviewed_only_b_seconds"] == pytest.approx(20.0)
    # Shared has A: nudity(10s) + gore(4s) = 14s; B: nudity(10s); covered = 10s -> F1 = 20 / 24.
    assert agr["overall_time_f1"] == pytest.approx(20.0 / 24.0)
    assert agr["per_rule_time_f1"]["R3"] == pytest.approx(1.0)
    assert agr["per_rule_time_f1"]["R5"] == pytest.approx(0.0)


def test_cli_end_to_end_synthetic(tmp_path, capsys):
    tmpl_path = tmp_path / "tmpl.json"
    assert tb.main(["template", "--title-id", "syn_x", "--duration", "120", "--out", str(tmpl_path)]) == 0
    tmpl = json.loads(tmpl_path.read_text(encoding="utf-8"))
    assert tmpl["reviewed"] == []

    demo_dir = tmp_path / "demo"
    assert tb.main(["demo", "--out-dir", str(demo_dir), "--bootstrap", "100", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dev"]["synthetic"] is True
    assert payload["held_out"]["split"] == "held_out"

    frozen_path = demo_dir / "manifest.frozen.json"
    preds_path = demo_dir / "predictions.json"
    assert tb.main(["verify", str(frozen_path)]) == 0
    assert "FROZEN_OK" in capsys.readouterr().out

    assert tb.main(["validate", str(frozen_path), "--require-splits"]) == 0
    assert "VALID" in capsys.readouterr().out

    assert tb.main(["score", str(frozen_path), str(preds_path), "--split", "held_out", "--bootstrap", "100"]) == 0
    table = capsys.readouterr().out
    assert "Overall" in table and "Bootstrap 95% CI" in table and "Warnings:" in table

    # Tampered file returns non-zero exit code.
    bad = json.loads(frozen_path.read_text(encoding="utf-8"))
    bad["titles"][0]["duration"] = 999.0
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    assert tb.main(["verify", str(bad_path)]) == 1
