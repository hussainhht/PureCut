"""Compare source-time edit decisions or signals with hand-labelled intervals."""

from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_right
from pathlib import Path

from .core.edl import ACTIVE
from .core.policy import load_policy
from .core.timeline import Interval, merge, overlap, subtract
from .core.workspace import read_json

# Per-category interval scoring and tolerance adapted from PureFrame pureframe/eval/real_footage.py (MIT, see THIRD_PARTY_NOTICES.md).


def from_edl(edl: dict) -> list[dict]:
    """Only decisions that would render. Keep the assigned rule for custom categories."""
    out = []
    for d in edl["decisions"]:
        if d["status"] in ACTIVE:
            item = {"label": d["category"], "start": d["start"], "end": d["end"]}
            if d.get("policy_rule"):
                item["policy_rule"] = d["policy_rule"]
            if "confidence" in d:
                item["score"] = d["confidence"]
            out.append(item)
    return out


def _seconds(spans: list[Interval]) -> float:
    return math.fsum(b - a for a, b in spans)


def _covered(labels: list[Interval], found: list[Interval]) -> float:
    """Intersect the two sorted unions directly to preserve even very short hits."""
    i = j = 0
    lengths = []
    while i < len(labels) and j < len(found):
        lengths.append(overlap(labels[i], found[j]))
        if labels[i][1] < found[j][1]:
            i += 1
        else:
            j += 1
    return math.fsum(lengths)


def _score(rule: str, labels: list[Interval], found: list[Interval], bounds: list[float], tolerance: float) -> dict:
    def widen(spans: list[Interval]) -> list[Interval]:
        out = []
        for a, b in spans:
            i = bisect_right(bounds, a)
            out.append((max(bounds[i - 1], a - tolerance), min(bounds[i], b + tolerance)))
        return out

    def times(spans: list[Interval]) -> list[dict]:
        return [{"rule": rule, "start": a, "end": b} for a, b in spans]

    # Boundary error is meaningful for unambiguous one-to-one overlaps only.
    # Count merges, splits and misses separately through the interval metrics.
    pairs = []
    j = 0
    for i, (a, b) in enumerate(labels):
        while j < len(found) and found[j][1] <= a:
            j += 1
        if j == len(found):
            break
        start, end = found[j]
        if start >= b or (j + 1 < len(found) and found[j + 1][0] < b):
            continue
        if (i and labels[i - 1][1] > start) or (i + 1 < len(labels) and labels[i + 1][0] < end):
            continue
        pairs.append((abs(start - a), abs(end - b)))

    missing = subtract(labels, widen(found))
    extra = subtract(found, widen(labels))
    # Only a gap equal to the entire labelled interval is an event miss.
    hits = len(set(labels).difference(missing))
    missed_seconds = _seconds(subtract(labels, found))
    excess_seconds = _seconds(subtract(found, labels))
    return {
        "boundary_pairs": len(pairs),
        "start_error_seconds": math.fsum(x for x, _ in pairs),
        "end_error_seconds": math.fsum(y for _, y in pairs),
        "labelled": len(labels),
        "found": len(found),
        "labelled_seconds": _seconds(labels),
        "found_seconds": _seconds(found),
        "covered_seconds": _covered(labels, found),
        "missed_seconds": missed_seconds,
        "excess_seconds": excess_seconds,
        "events_hit": hits,
        "events_missed": len(labels) - hits,
        "missed": times(missing),
        "false_alarms": times(extra),
        "false_alarm_seconds": _seconds(extra),
    }


def evaluate(found: list[dict], truth: dict, *, tolerance: float = 0.5) -> dict:
    """Time scores (including missed_seconds and excess_seconds) use exact overlap.

    Tolerance applies to event hits/misses and reported gaps (missed, false_alarms,
    false_alarm_seconds). Events are continuous stretches within one rule and one
    reviewed window. Overall scores pool counts and seconds by rule, so the wrong
    rule cannot earn a hit.
    """
    duration = float(truth["duration"])
    if not 0 < duration < math.inf or not 0 <= tolerance < math.inf:
        raise ValueError("Expected a positive duration and a non-negative tolerance")
    if truth.get("version", "1.0") != "1.0":
        raise ValueError("Expected labels version 1.0")

    def interval(start: float, end: float) -> Interval:
        a, b = float(start), float(end)
        if not 0 <= a < b < math.inf:
            raise ValueError(f"Invalid interval {a} to {b}")
        return a, min(b, duration)

    ignored = merge([interval(a, b) for a, b in truth.get("unlabelled", [])])
    bounds = [0.0, *(t for span in ignored for t in span), duration]
    reviewed = _seconds(subtract([(0.0, duration)], ignored))
    policy = load_policy()
    lookup = {label: r["id"] for r in policy.rules for label in r["labels"]}
    lookup["intimate_scene"] = "R2"
    preserved = policy.preserved_labels

    def group(rows: list[dict]) -> dict[str, list[Interval]]:
        groups = {r["id"]: [] for r in policy.rules}
        for item in rows:
            label = item["label"]
            rule = item.get("policy_rule") or lookup.get(label)
            if not rule and label in preserved:
                continue
            if rule not in groups:
                raise ValueError(f"Unknown policy rule or label {rule or label!r}")
            groups[rule].append(interval(item["start"], item["end"]))
        return {key: subtract(spans, ignored) for key, spans in groups.items()}

    labels, predictions = group(truth["labels"]), group(found)
    rules = {key: _score(key, spans, predictions[key], bounds, tolerance) for key, spans in labels.items()}
    overall = {}
    for key in ("boundary_pairs", "labelled", "found", "events_hit", "events_missed"):
        overall[key] = sum(row[key] for row in rules.values())
    for key in ("start_error_seconds", "end_error_seconds", "labelled_seconds", "found_seconds", "covered_seconds", "missed_seconds", "excess_seconds", "false_alarm_seconds"):
        overall[key] = math.fsum(row[key] for row in rules.values())
    for key in ("missed", "false_alarms"):
        overall[key] = sorted((span for row in rules.values() for span in row[key]), key=lambda s: s["start"])
    for row in [*rules.values(), overall]:
        for edge in ("start", "end"):
            row[f"{edge}_mae_seconds"] = row[f"{edge}_error_seconds"] / row["boundary_pairs"] if row["boundary_pairs"] else None
        row["time_recall"] = row["covered_seconds"] / row["labelled_seconds"] if row["labelled_seconds"] else None
        row["time_precision"] = row["covered_seconds"] / row["found_seconds"] if row["found_seconds"] else None
        row["event_recall"] = row["events_hit"] / row["labelled"] if row["labelled"] else None
        row["false_alarms_per_hour"] = len(row["false_alarms"]) * 3600 / reviewed if reviewed else None
    return {"reviewed_seconds": reviewed, "tolerance": tolerance, "rules": rules, "overall": overall}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, metavar="EDL_OR_SIGNALS")
    parser.add_argument("labels", type=Path, metavar="LABELS")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--tolerance", type=float, default=0.5, help="Seconds of slack for event hits and error intervals")
    args = parser.parse_args(argv)
    try:
        doc = read_json(args.input)
        found = from_edl(doc) if "decisions" in doc else doc["signals"]
        report = evaluate(found, read_json(args.labels), tolerance=args.tolerance)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(f"Cannot evaluate these files ({exc})")
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0

    def fmt(value: float | None, spec: str = ".1%") -> str:
        return format(value, spec) if value is not None else "-"

    print("Rule     Labels Found  Recall Precision Event recall  Missed(s) Excess(s)  Miss  False(s) False/h")
    for key, row in {**report["rules"], "Overall": report["overall"]}.items():
        print(f"{key:8} {row['labelled']:6} {row['found']:5} {fmt(row['time_recall']):>7} {fmt(row['time_precision']):>9} "
              f"{fmt(row['event_recall']):>12} {row['missed_seconds']:10.2f} {row['excess_seconds']:9.2f} "
              f"{row['events_missed']:5} {row['false_alarm_seconds']:9.2f} {fmt(row['false_alarms_per_hour'], '.2f'):>7}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
