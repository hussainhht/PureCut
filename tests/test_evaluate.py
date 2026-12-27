import json
import sys

import pytest

from purecut.core.proc import run
from purecut.evaluate import evaluate, from_edl, main


def event(a, b, label="nudity"):
    return {"label": label, "start": a, "end": b}


def truth(*labels, duration=1800, unlabelled=()):
    return {"version": "1.0", "duration": duration, "labels": list(labels), "unlabelled": list(unlabelled)}


def test_exact_match():
    report = evaluate([event(1, 4)], truth(event(1, 4)))
    row = report["rules"]["R3"]
    assert row == report["overall"]
    assert row["labelled"] == row["found"] == 1
    assert row["time_recall"] == row["time_precision"] == row["event_recall"] == 1
    assert row["missed"] == row["false_alarms"] == []
    assert row["false_alarm_seconds"] == row["false_alarms_per_hour"] == 0
    assert report["rules"]["R2"]["event_recall"] is None


def test_miss():
    row = evaluate([], truth(event(3, 5)))["overall"]
    assert row["missed"] == [{"rule": "R3", "start": 3, "end": 5}]
    assert row["time_recall"] == row["event_recall"] == 0
    assert row["time_precision"] is None


def test_false_alarm_without_labels():
    row = evaluate([event(5, 7)], truth())["overall"]
    assert row["false_alarms"] == [{"rule": "R3", "start": 5, "end": 7}]
    assert row["false_alarm_seconds"] == row["false_alarms_per_hour"] == 2
    assert row["time_precision"] == 0
    assert row["event_recall"] is row["time_recall"] is None


def test_partial_overlap():
    row = evaluate([event(3, 6)], truth(event(1, 5), event(10, 11)), tolerance=0)["overall"]
    assert row["missed"] == [{"rule": "R3", "start": 1, "end": 3}, {"rule": "R3", "start": 10, "end": 11}]
    assert row["false_alarms"] == [{"rule": "R3", "start": 5, "end": 6}]
    assert row["time_recall"] == 2 / 5
    assert row["time_precision"] == 2 / 3
    assert row["event_recall"] == 0.5


def test_tolerance_never_adds_covered_seconds():
    row = evaluate([event(1.25, 4.25)], truth(event(1, 4)))["overall"]
    assert row["missed"] == row["false_alarms"] == []
    assert row["event_recall"] == 1
    assert row["time_precision"] == row["time_recall"] == 2.75 / 3


def test_tiny_hit_and_duration_weighted_totals():
    labels = truth(event(0, 1000), event(10, 11, "gore"))
    row = evaluate([event(0, 0.001), event(10, 11, "gore")], labels)["overall"]
    assert row["time_precision"] == 1
    assert row["time_recall"] == pytest.approx(1.001 / 1001)
    assert row["event_recall"] == 1


def test_overlapping_duplicates_within_rule():
    labels = truth(event(2, 4, "kissing"), event(3, 5, "intimacy"))
    found = [event(2, 4, "intimate_audio"), event(3, 5, "kissing"), event(3, 5, "kissing")]
    row = evaluate(found, labels)["rules"]["R2"]
    assert row["labelled"] == row["found"] == 1
    assert row["covered_seconds"] == row["labelled_seconds"] == row["found_seconds"] == 3


def test_wrong_rule_and_preserved_signals():
    row = evaluate([event(2, 5, "gore"), event(2, 5, "combat"), event(6, 7, "safe")], truth(event(2, 5)))["overall"]
    assert row["found"] == 1 and row["time_recall"] == 0
    assert row["false_alarms"][0]["rule"] == "R5"
    assert row["missed"][0]["rule"] == "R3"


def test_ignore_unlabelled_time_and_adjust_rate():
    labels = truth(event(2, 7), event(8, 9), duration=1810, unlabelled=[[4, 12], [10, 14]])
    report = evaluate([event(2, 4), event(6, 9), event(12, 15)], labels)
    row = report["overall"]
    assert report["reviewed_seconds"] == 1800
    assert row["labelled"] == 1 and row["found"] == 2
    assert row["time_recall"] == 1 and row["time_precision"] == 2 / 3
    assert row["false_alarm_seconds"] == 1 and row["false_alarms_per_hour"] == 2
    assert row["false_alarms"] == [{"rule": "R3", "start": 14, "end": 15}]


def test_no_match_through_ignored_gap():
    labels = truth(event(1, 2), unlabelled=[[2, 2.1]])
    row = evaluate([event(2.1, 3)], labels)["overall"]
    assert row["event_recall"] == row["time_recall"] == 0
    assert row["false_alarm_seconds"] == pytest.approx(0.9)


def test_no_reviewed_seconds():
    row = evaluate([event(1, 2)], truth(event(1, 2), unlabelled=[[0, 1800]]))["overall"]
    assert row["time_recall"] is row["event_recall"] is row["time_precision"] is row["false_alarms_per_hour"] is None
    assert row["labelled"] == row["found"] == 0


def test_active_edl_decisions():
    decisions = [
        {"category": "intimate_scene", "status": "approved", "start": 2, "end": 4, "confidence": 0.9},
        {"category": "custom", "policy_rule": "R3", "status": "provisional", "start": 6, "end": 10},
        {"category": "gore", "status": "pending", "start": 11, "end": 14},
        {"category": "profanity", "status": "rejected", "start": 4, "end": 5},
    ]
    found = from_edl({"decisions": decisions})
    assert len(found) == 2 and found[0]["score"] == 0.9
    row = evaluate(found, truth(event(2, 4, "kissing"), event(6, 10)))["overall"]
    assert row["event_recall"] == row["time_precision"] == 1


def test_cli(tmp_path, capsys):
    src, labels = tmp_path / "in.json", tmp_path / "labels.json"
    labels.write_text(json.dumps(truth(event(2, 3))))
    src.write_text(json.dumps({"version": "1.0", "signals": [event(2, 3)]}))
    assert main([str(src), str(labels)]) == 0
    table = capsys.readouterr().out
    assert "Overall" in table and "100.0%" in table
    src.write_text(json.dumps({"decisions": [{"category": "nudity", "status": "approved", "start": 2, "end": 3}]}))
    result = run([sys.executable, "-B", "-m", "purecut.evaluate", src, labels, "--json"])
    report = json.loads(result.stdout)
    assert report["overall"]["time_recall"] == 1
    assert report["rules"]["R1"]["event_recall"] is None
