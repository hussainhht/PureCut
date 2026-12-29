import json
import sys

import pytest

from purecut.core.proc import run
from purecut.evaluate import evaluate, from_edl, main


def event(a: float, b: float, label: str = "nudity", **extra) -> dict:
    return {"label": label, "start": a, "end": b, **extra}


def truth(*labels: dict, duration: float = 1800, unlabelled=()) -> dict:
    return {"version": "1.0", "duration": duration, "labels": list(labels), "unlabelled": list(unlabelled)}


def _assert_identities(row: dict) -> None:
    assert row["covered_seconds"] + row["missed_seconds"] == pytest.approx(row["labelled_seconds"])
    assert row["covered_seconds"] + row["excess_seconds"] == pytest.approx(row["found_seconds"])
    assert row["events_hit"] + row["events_missed"] == row["labelled"]
    assert row["missed_seconds"] >= 0
    assert row["excess_seconds"] >= 0
    assert row["events_missed"] >= 0


def test_exact_match_has_zero_missed_and_excess():
    report = evaluate([event(1, 4)], truth(event(1, 4)))
    row = report["rules"]["R3"]
    assert row == report["overall"]
    assert row["missed_seconds"] == 0.0
    assert row["excess_seconds"] == 0.0
    assert row["events_missed"] == 0
    _assert_identities(row)


def test_complete_miss_and_pure_excess():
    missed_row = evaluate([], truth(event(3, 5), event(10, 13)))["overall"]
    assert missed_row["missed_seconds"] == 5.0
    assert missed_row["excess_seconds"] == 0.0
    assert missed_row["events_missed"] == 2
    assert missed_row["events_hit"] == 0
    _assert_identities(missed_row)

    excess_row = evaluate([event(5, 7), event(9, 12)], truth())["overall"]
    assert excess_row["missed_seconds"] == 0.0
    assert excess_row["excess_seconds"] == 5.0
    assert excess_row["events_missed"] == 0
    assert excess_row["events_hit"] == 0
    _assert_identities(excess_row)


def test_exact_durations_vs_tolerance_adjusted_fields():
    # Shifted by 0.25s, inside default tolerance=0.5s.
    row = evaluate([event(1.25, 4.25)], truth(event(1, 4)))["overall"]
    assert row["missed_seconds"] == pytest.approx(0.25)
    assert row["excess_seconds"] == pytest.approx(0.25)
    assert row["missed"] == []
    assert row["false_alarms"] == []
    assert row["false_alarm_seconds"] == 0.0
    assert row["events_hit"] == 1
    assert row["events_missed"] == 0
    _assert_identities(row)


def test_partial_overlap_with_tolerance_still_hits_event():
    row = evaluate([event(1.0, 2.0)], truth(event(1.0, 10.0), event(20.0, 22.0)), tolerance=0.5)["overall"]
    assert row["covered_seconds"] == pytest.approx(1.0)
    assert row["missed_seconds"] == pytest.approx(10.0)
    assert row["excess_seconds"] == pytest.approx(0.0)
    assert row["events_hit"] == 1
    assert row["events_missed"] == 1
    assert row["missed"] == [
        {"rule": "R3", "start": 2.5, "end": 10.0},
        {"rule": "R3", "start": 20.0, "end": 22.0},
    ]
    _assert_identities(row)


def test_tolerance_boundary_touch_without_overlap_is_miss():
    # Widened found [2.0, 3.5] only touches label [1.0, 2.0] at 2.0.
    row = evaluate([event(2.5, 3.0)], truth(event(1.0, 2.0)), tolerance=0.5)["overall"]
    assert row["covered_seconds"] == 0.0
    assert row["missed_seconds"] == pytest.approx(1.0)
    assert row["excess_seconds"] == pytest.approx(0.5)
    assert row["events_hit"] == 0
    assert row["events_missed"] == 1
    _assert_identities(row)


def test_overlapping_and_duplicate_spans_same_rule():
    labels = truth(
        event(2, 4, "kissing"),
        event(3, 5, "intimacy"),
        event(3, 5, "kissing"),
        event(10, 12, "intimacy"),
    )
    found = [
        event(2, 3, "intimate_audio"),
        event(2.5, 4, "kissing"),
        event(2.5, 4, "kissing"),
        event(4, 6, "intimacy"),
    ]
    row = evaluate(found, labels)["rules"]["R2"]
    assert row["labelled"] == 2
    assert row["found"] == 1
    assert row["labelled_seconds"] == pytest.approx(5.0)
    assert row["found_seconds"] == pytest.approx(4.0)
    assert row["covered_seconds"] == pytest.approx(3.0)
    assert row["missed_seconds"] == pytest.approx(2.0)
    assert row["excess_seconds"] == pytest.approx(1.0)
    assert row["events_hit"] == 1
    assert row["events_missed"] == 1
    _assert_identities(row)


def test_one_prediction_spanning_multiple_labels_and_many_to_one():
    labels = truth(event(1, 3), event(5, 7), event(20, 30))
    found = [event(2, 6), event(21, 23), event(22, 24), event(27, 28)]
    row = evaluate(found, labels, tolerance=0.0)["overall"]
    assert row["labelled"] == 3
    assert row["found"] == 3
    assert row["labelled_seconds"] == pytest.approx(14.0)
    assert row["found_seconds"] == pytest.approx(8.0)
    assert row["covered_seconds"] == pytest.approx(6.0)
    assert row["missed_seconds"] == pytest.approx(8.0)
    assert row["excess_seconds"] == pytest.approx(2.0)
    assert row["events_hit"] == 3
    assert row["events_missed"] == 0
    _assert_identities(row)


def test_overlapping_labels_and_predictions_across_rules():
    # R3 nudity [1, 5] and R5 gore [3, 7] overlap on [3, 5]; prediction only covers R5.
    labels = truth(event(1, 5, "nudity"), event(3, 7, "gore"))
    found = [event(3, 8, "gore")]
    report = evaluate(found, labels, tolerance=0.0)

    r3, r5, overall = report["rules"]["R3"], report["rules"]["R5"], report["overall"]
    assert r3["labelled"] == 1 and r3["missed_seconds"] == 4.0 and r3["excess_seconds"] == 0.0 and r3["events_missed"] == 1
    assert r5["labelled"] == 1 and r5["missed_seconds"] == 0.0 and r5["excess_seconds"] == 1.0 and r5["events_missed"] == 0
    assert overall["labelled"] == 2 and overall["found"] == 1
    assert overall["labelled_seconds"] == 8.0 and overall["found_seconds"] == 5.0
    assert overall["covered_seconds"] == 4.0
    assert overall["missed_seconds"] == 4.0
    assert overall["excess_seconds"] == 1.0
    assert overall["events_hit"] == 1 and overall["events_missed"] == 1
    _assert_identities(r3)
    _assert_identities(r5)
    _assert_identities(overall)


def test_unlabelled_regions_split_and_block_tolerance():
    # Label [2, 8] split by unlabelled [4, 6] -> two events: [2, 4] and [6, 8].
    labels = truth(event(2, 8), unlabelled=[[4, 6], [10, 10.2]])
    # Found [2, 4] covers first event; [4.5, 5.5] lies wholly inside ignored gap; [10.2, 11.2] is excess outside labels.
    found = [event(2, 4), event(4.5, 5.5), event(10.2, 11.2)]
    report = evaluate(found, labels, tolerance=0.5)
    row = report["overall"]
    assert row["labelled"] == 2
    assert row["found"] == 2
    assert row["labelled_seconds"] == pytest.approx(4.0)
    assert row["found_seconds"] == pytest.approx(3.0)
    assert row["covered_seconds"] == pytest.approx(2.0)
    assert row["missed_seconds"] == pytest.approx(2.0)
    assert row["excess_seconds"] == pytest.approx(1.0)
    assert row["events_hit"] == 1
    assert row["events_missed"] == 1
    _assert_identities(row)

    # Tolerance cannot bridge across an unlabelled gap.
    gap_row = evaluate([event(2.1, 3.0)], truth(event(1.0, 2.0), unlabelled=[[2.0, 2.1]]), tolerance=0.5)["overall"]
    assert gap_row["events_hit"] == 0
    assert gap_row["events_missed"] == 1
    assert gap_row["missed_seconds"] == pytest.approx(1.0)
    assert gap_row["excess_seconds"] == pytest.approx(0.9)
    _assert_identities(gap_row)


def test_no_reviewed_seconds_zero_durations_and_misses():
    row = evaluate([event(1, 2)], truth(event(1, 2), unlabelled=[[0, 1800]]))["overall"]
    assert row["labelled"] == row["found"] == 0
    assert row["missed_seconds"] == row["excess_seconds"] == 0.0
    assert row["events_hit"] == row["events_missed"] == 0
    assert row["time_recall"] is row["time_precision"] is row["event_recall"] is row["false_alarms_per_hour"] is None


def test_float_precision_split_coverage_never_negative():
    labels = truth(event(0.1, 0.3))
    found = [event(0.1, 0.2), event(0.2, 0.3)]
    row = evaluate(found, labels, tolerance=0.0)["overall"]
    assert row["missed_seconds"] == 0.0
    assert row["excess_seconds"] == 0.0
    assert row["events_missed"] == 0
    _assert_identities(row)


def test_from_edl_and_cli_backward_compatible(tmp_path, capsys):
    edl = {
        "decisions": [
            {"category": "nudity", "status": "approved", "start": 1.0, "end": 3.5},
            {"category": "nudity", "status": "rejected", "start": 10.0, "end": 12.0},
            {"category": "gore", "status": "pending", "start": 20.0, "end": 22.0},
            {"category": "custom", "policy_rule": "R5", "status": "provisional", "start": 30.0, "end": 32.0},
        ]
    }
    labels = truth(event(1.0, 4.0, "nudity"), event(10.0, 12.0, "nudity"), event(30.0, 31.0, "gore"))
    found = from_edl(edl)
    report = evaluate(found, labels, tolerance=0.0)
    row = report["overall"]
    assert row["missed_seconds"] == pytest.approx(2.5)
    assert row["excess_seconds"] == pytest.approx(1.0)
    assert row["events_hit"] == 2
    assert row["events_missed"] == 1
    _assert_identities(row)

    src_path, lbl_path = tmp_path / "edl.json", tmp_path / "labels.json"
    src_path.write_text(json.dumps(edl))
    lbl_path.write_text(json.dumps(labels))

    assert main([str(src_path), str(lbl_path), "--tolerance", "0"]) == 0
    table = capsys.readouterr().out
    assert "Missed(s)" in table and "Excess(s)" in table and "Miss" in table and "Overall" in table

    res = run([sys.executable, "-B", "-m", "purecut.evaluate", src_path, lbl_path, "--json", "--tolerance", "0"])
    parsed = json.loads(res.stdout)
    assert parsed["overall"]["missed_seconds"] == pytest.approx(2.5)
    assert parsed["overall"]["excess_seconds"] == pytest.approx(1.0)
    assert parsed["overall"]["events_missed"] == 1
    for legacy_key in (
        "labelled",
        "found",
        "labelled_seconds",
        "found_seconds",
        "covered_seconds",
        "events_hit",
        "missed",
        "false_alarms",
        "false_alarm_seconds",
        "time_recall",
        "time_precision",
        "event_recall",
        "false_alarms_per_hour",
    ):
        assert legacy_key in parsed["overall"]
