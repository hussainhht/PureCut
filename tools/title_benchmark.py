"""Reproducible, title-disjoint accuracy benchmark workflow built on purecut.evaluate.

Supports synthetic demos and local human-annotated manifests with:
- explicit reviewed time windows (unmentioned time is treated as unlabelled, never safe),
- frozen title-disjoint dev / held-out splits with media-group and content-hash checks,
- exact-overlap and event-tolerance scoring via purecut.evaluate,
- sample size tracking, Wilson/Poisson intervals, and title-cluster bootstrap CIs,
- symmetric inter-annotator agreement on jointly reviewed intervals.

Never stores media, transcripts, or identifying titles.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from purecut.core.policy import load_policy
from purecut.core.timeline import Interval, merge, subtract
from purecut.core.workspace import read_json, write_json
from purecut.evaluate import evaluate, from_edl

SCHEMA_VERSION = "1.0"
VALID_SPLITS = ("dev", "held_out")
Z_95 = 1.959963984540054
EPS = 1e-9


def _canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _seconds(spans: list[Interval]) -> float:
    return math.fsum(b - a for a, b in spans)


def _as_interval(raw: Any, duration: float, name: str) -> Interval:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"{name}: expected [start, end], got {raw!r}")
    a, b = float(raw[0]), float(raw[1])
    if not (math.isfinite(a) and math.isfinite(b)) or a < 0.0 or b <= a:
        raise ValueError(f"{name}: invalid interval [{a}, {b}]")
    if b > duration + EPS:
        raise ValueError(f"{name}: interval [{a}, {b}] exceeds duration {duration}")
    return a, min(b, duration)


def _contained_in(span: Interval, container: list[Interval]) -> bool:
    """Return True if span is completely covered by merged container intervals."""
    remaining = subtract([span], container)
    return _seconds(remaining) <= EPS


def _intersect(a: list[Interval], b: list[Interval]) -> list[Interval]:
    ma, mb = merge(a), merge(b)
    i = j = 0
    out: list[Interval] = []
    while i < len(ma) and j < len(mb):
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if hi - lo > EPS:
            out.append((lo, hi))
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return out


def _policy_lookup() -> tuple[dict[str, str], set[str], list[str], str]:
    policy = load_policy()
    lookup = {label: r["id"] for r in policy.rules for label in r["labels"]}
    lookup["intimate_scene"] = "R2"
    rule_ids = [r["id"] for r in policy.rules]
    return lookup, set(policy.preserved_labels), rule_ids, policy.sha256


def reviewed_to_unlabelled(duration: float, reviewed: list[Interval]) -> list[list[float]]:
    """Convert explicit reviewed windows into the complement unlabelled ranges for purecut.evaluate."""
    unlabelled = subtract([(0.0, duration)], merge(reviewed))
    return [[a, b] for a, b in unlabelled]


def to_evaluate_truth(title: dict[str, Any]) -> dict[str, Any]:
    """Build a purecut.evaluate-compatible truth dict from a validated title entry."""
    duration = float(title["duration"])
    reviewed = merge([_as_interval(span, duration, f"{title['title_id']}.reviewed") for span in title["reviewed"]])
    return {
        "version": SCHEMA_VERSION,
        "duration": duration,
        "labels": copy.deepcopy(title["labels"]),
        "unlabelled": reviewed_to_unlabelled(duration, reviewed),
    }


def _extract_predictions(doc: Any) -> list[dict[str, Any]]:
    if isinstance(doc, dict):
        if "decisions" in doc:
            return from_edl(doc)
        if "signals" in doc:
            return list(doc["signals"])
    raise ValueError("Expected an EDL JSON object with 'decisions' or a signals object with 'signals'")


def _resolve_predictions(predictions: dict[str, Any], title_id: str, base_dir: Path | None = None) -> list[dict[str, Any]]:
    if title_id not in predictions:
        raise KeyError(f"Missing predictions for title {title_id!r}")
    entry = predictions[title_id]
    if isinstance(entry, str):
        path = Path(entry)
        if not path.is_absolute() and base_dir is not None:
            path = base_dir / path
        entry = read_json(path)
    return _extract_predictions(entry)


def _title_payload(title: dict[str, Any]) -> dict[str, Any]:
    """Normalized record included in freeze hashes."""
    return {
        "title_id": title["title_id"],
        "split": title.get("split"),
        "duration": float(title["duration"]),
        "media_group": title.get("media_group"),
        "content_sha256": title.get("content_sha256"),
        "review_status": title.get("review_status", "draft"),
        "annotators": sorted(title.get("annotators", [])),
        "tags": sorted(title.get("tags", [])),
        "reviewed": [[float(a), float(b)] for a, b in title["reviewed"]],
        "labels": [
            {
                **{k: v for k, v in item.items() if k not in ("start", "end")},
                "start": float(item["start"]),
                "end": float(item["end"]),
            }
            for item in title["labels"]
        ],
    }


def _manifest_core(manifest: dict[str, Any]) -> dict[str, Any]:
    titles = sorted((_title_payload(t) for t in manifest["titles"]), key=lambda t: t["title_id"])
    return {
        "version": manifest.get("version", SCHEMA_VERSION),
        "dataset_id": manifest.get("dataset_id", "unnamed"),
        "synthetic": bool(manifest.get("synthetic", False)),
        "policy_sha256": manifest.get("freeze", {}).get("policy_sha256"),
        "titles": titles,
    }


def validate_manifest(manifest: dict[str, Any], *, require_splits: bool = False) -> dict[str, Any]:
    """Validate manifest schema, explicit reviewed windows, labels, and split disjointness."""
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(manifest, dict):
        return {"valid": False, "errors": ["Manifest must be a JSON object"], "warnings": [], "summary": {}}
    if manifest.get("version", SCHEMA_VERSION) != SCHEMA_VERSION:
        errors.append(f"Expected manifest version {SCHEMA_VERSION}")
    titles = manifest.get("titles")
    if not isinstance(titles, list) or not titles:
        errors.append("'titles' must be a non-empty list")
        return {"valid": False, "errors": errors, "warnings": warnings, "summary": {}}

    lookup, preserved, rule_ids, _ = _policy_lookup()
    seen_ids: set[str] = set()
    groups_by_split: dict[str, set[str]] = {"dev": set(), "held_out": set()}
    hashes_by_split: dict[str, set[str]] = {"dev": set(), "held_out": set()}
    total_duration = 0.0
    total_reviewed = 0.0
    total_labels = 0
    split_counts = {"dev": 0, "held_out": 0, "unassigned": 0}
    reviewed_by_split = {"dev": 0.0, "held_out": 0.0, "unassigned": 0.0}

    for idx, title in enumerate(titles):
        prefix = f"titles[{idx}]"
        if not isinstance(title, dict):
            errors.append(f"{prefix}: expected object")
            continue
        tid = title.get("title_id")
        if not isinstance(tid, str) or not tid.strip():
            errors.append(f"{prefix}: missing non-empty 'title_id'")
            continue
        if tid in seen_ids:
            errors.append(f"Duplicate title_id {tid!r}")
        seen_ids.add(tid)
        prefix = f"title {tid!r}"

        split = title.get("split")
        if split is None:
            split_counts["unassigned"] += 1
            if require_splits:
                errors.append(f"{prefix}: missing required split ('dev' or 'held_out')")
        elif split not in VALID_SPLITS:
            errors.append(f"{prefix}: invalid split {split!r} (expected 'dev' or 'held_out')")
        else:
            split_counts[split] += 1
            mg = title.get("media_group")
            if isinstance(mg, str) and mg.strip():
                groups_by_split[split].add(mg.strip())
            ch = title.get("content_sha256")
            if isinstance(ch, str) and ch.strip():
                hashes_by_split[split].add(ch.strip().lower())

        try:
            duration = float(title["duration"])
            if not (0.0 < duration < math.inf):
                raise ValueError("must be positive and finite")
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"{prefix}: invalid duration ({exc})")
            continue
        total_duration += duration

        if "reviewed" not in title or not isinstance(title["reviewed"], list):
            errors.append(f"{prefix}: must explicitly declare 'reviewed' list (use [] if none reviewed)")
            continue
        reviewed_spans: list[Interval] = []
        for ridx, raw in enumerate(title["reviewed"]):
            try:
                reviewed_spans.append(_as_interval(raw, duration, f"{prefix}.reviewed[{ridx}]"))
            except ValueError as exc:
                errors.append(str(exc))
        merged_reviewed = merge(reviewed_spans)
        rev_sec = _seconds(merged_reviewed)
        total_reviewed += rev_sec
        reviewed_by_split[split if split in VALID_SPLITS else "unassigned"] += rev_sec
        if rev_sec == 0.0:
            warnings.append(f"{prefix}: zero explicitly reviewed seconds")

        labels = title.get("labels")
        if not isinstance(labels, list):
            errors.append(f"{prefix}: 'labels' must be a list")
            continue
        total_labels += len(labels)
        for lidx, item in enumerate(labels):
            lprefix = f"{prefix}.labels[{lidx}]"
            if not isinstance(item, dict):
                errors.append(f"{lprefix}: expected object")
                continue
            label = item.get("label")
            rule = item.get("policy_rule") or lookup.get(label)
            if not rule and label in preserved:
                pass
            elif rule not in rule_ids:
                errors.append(f"{lprefix}: unknown policy rule or label {rule or label!r}")
            try:
                span = _as_interval([item["start"], item["end"]], duration, lprefix)
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"{lprefix}: {exc}")
                continue
            if not _contained_in(span, merged_reviewed):
                errors.append(
                    f"{lprefix}: label [{span[0]}, {span[1]}] falls outside explicitly reviewed ranges"
                )

    shared_groups = sorted(groups_by_split["dev"] & groups_by_split["held_out"])
    if shared_groups:
        errors.append(f"media_group leaks across dev and held_out: {shared_groups}")
    shared_hashes = sorted(hashes_by_split["dev"] & hashes_by_split["held_out"])
    if shared_hashes:
        errors.append(f"content_sha256 leaks across dev and held_out: {shared_hashes}")

    if manifest.get("synthetic"):
        warnings.append("Synthetic fixture: metrics demonstrate workflow only, not real-world accuracy.")

    summary = {
        "titles_total": len(titles),
        "split_counts": split_counts,
        "duration_seconds": total_duration,
        "reviewed_seconds": total_reviewed,
        "unreviewed_seconds": max(0.0, total_duration - total_reviewed),
        "reviewed_fraction": total_reviewed / total_duration if total_duration else None,
        "reviewed_seconds_by_split": reviewed_by_split,
        "labels_total": total_labels,
    }
    return {"valid": not errors, "errors": errors, "warnings": warnings, "summary": summary}


def _assign_splits_by_group(titles: list[dict[str, Any]], dev_ratio: float, seed: int) -> None:
    """Assign unassigned titles to dev/held_out while keeping shared media_group or hash together."""
    if not (0.0 < dev_ratio < 1.0):
        raise ValueError("dev_ratio must be strictly between 0 and 1")

    parent: dict[int, int] = {i: i for i in range(len(titles))}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen_key: dict[tuple[str, str], int] = {}
    for i, t in enumerate(titles):
        for field in ("media_group", "content_sha256"):
            val = t.get(field)
            if isinstance(val, str) and val.strip():
                key = (field, val.strip().lower())
                if key in seen_key:
                    union(seen_key[key], i)
                else:
                    seen_key[key] = i

    clusters: dict[int, list[int]] = {}
    for i in range(len(titles)):
        clusters.setdefault(find(i), []).append(i)

    ordered = sorted(clusters.values(), key=lambda idxs: min(titles[i]["title_id"] for i in idxs))
    fixed_dev = 0
    fixed_held = 0
    free_clusters: list[list[int]] = []
    for cluster in ordered:
        splits = {titles[i].get("split") for i in cluster if titles[i].get("split") is not None}
        if len(splits) > 1:
            ids = [titles[i]["title_id"] for i in cluster]
            raise ValueError(f"Conflicting pre-assigned splits within linked group: {ids}")
        if splits == {"dev"}:
            for i in cluster:
                titles[i]["split"] = "dev"
            fixed_dev += len(cluster)
        elif splits == {"held_out"}:
            for i in cluster:
                titles[i]["split"] = "held_out"
            fixed_held += len(cluster)
        else:
            free_clusters.append(cluster)

    if free_clusters:
        rng = random.Random(seed)
        rng.shuffle(free_clusters)
        total = len(titles)
        target_dev = max(1, min(total - 1, round(total * dev_ratio))) if total >= 2 else 1
        cur_dev = fixed_dev
        for idx, cluster in enumerate(free_clusters):
            remaining_after = sum(len(c) for c in free_clusters[idx + 1 :])
            if cur_dev < target_dev and (fixed_held + remaining_after > 0 or total == 1):
                chosen = "dev"
                cur_dev += len(cluster)
            elif fixed_held == 0 and remaining_after == 0 and cur_dev > 0:
                chosen = "held_out"
                fixed_held += len(cluster)
            else:
                chosen = "held_out"
                fixed_held += len(cluster)
            for i in cluster:
                titles[i]["split"] = chosen


def freeze_manifest(
    manifest: dict[str, Any],
    *,
    dev_ratio: float = 0.5,
    seed: int = 42,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Validate, ensure disjoint dev/held_out splits, and stamp tamper-evident freeze hashes."""
    frozen = copy.deepcopy(manifest)
    frozen.setdefault("version", SCHEMA_VERSION)
    if any(t.get("split") is None for t in frozen.get("titles", [])):
        _assign_splits_by_group(frozen["titles"], dev_ratio=dev_ratio, seed=seed)

    check = validate_manifest(frozen, require_splits=True)
    if not check["valid"]:
        raise ValueError("Cannot freeze invalid manifest: " + "; ".join(check["errors"]))
    counts = check["summary"]["split_counts"]
    if counts["dev"] == 0 or counts["held_out"] == 0:
        raise ValueError(f"Both 'dev' and 'held_out' splits must be non-empty, got {counts}")

    _, _, _, policy_sha = _policy_lookup()
    dev_titles = sorted((_title_payload(t) for t in frozen["titles"] if t["split"] == "dev"), key=lambda t: t["title_id"])
    held_titles = sorted(
        (_title_payload(t) for t in frozen["titles"] if t["split"] == "held_out"), key=lambda t: t["title_id"]
    )
    frozen["freeze"] = {
        "version": SCHEMA_VERSION,
        "frozen_at": timestamp or _now_iso(),
        "policy_sha256": policy_sha,
        "split_counts": {"dev": len(dev_titles), "held_out": len(held_titles)},
        "dev_titles": [t["title_id"] for t in dev_titles],
        "held_out_titles": [t["title_id"] for t in held_titles],
        "dev_sha256": _canonical_sha256(dev_titles),
        "held_out_sha256": _canonical_sha256(held_titles),
    }
    frozen["freeze"]["manifest_sha256"] = _canonical_sha256(_manifest_core(frozen))
    return frozen


def verify_freeze(manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify freeze hashes, split disjointness, and annotation validity."""
    check = validate_manifest(manifest, require_splits=True)
    errors = list(check["errors"])
    warnings = list(check["warnings"])
    freeze = manifest.get("freeze")
    if not isinstance(freeze, dict):
        errors.append("Manifest is missing 'freeze' block")
        return {"valid": False, "errors": errors, "warnings": warnings, "summary": check["summary"]}

    _, _, _, policy_sha = _policy_lookup()
    if freeze.get("policy_sha256") != policy_sha:
        warnings.append("Current policy sha256 differs from the frozen policy sha256")

    if check["valid"]:
        dev_titles = sorted(
            (_title_payload(t) for t in manifest["titles"] if t["split"] == "dev"), key=lambda t: t["title_id"]
        )
        held_titles = sorted(
            (_title_payload(t) for t in manifest["titles"] if t["split"] == "held_out"), key=lambda t: t["title_id"]
        )
        if freeze.get("dev_titles") != [t["title_id"] for t in dev_titles]:
            errors.append("Frozen dev_titles list does not match manifest titles")
        if freeze.get("held_out_titles") != [t["title_id"] for t in held_titles]:
            errors.append("Frozen held_out_titles list does not match manifest titles")
        if freeze.get("dev_sha256") != _canonical_sha256(dev_titles):
            errors.append("Frozen dev_sha256 mismatch: dev split was modified after freezing")
        if freeze.get("held_out_sha256") != _canonical_sha256(held_titles):
            errors.append("Frozen held_out_sha256 mismatch: held_out split was modified after freezing")
        if freeze.get("manifest_sha256") != _canonical_sha256(_manifest_core(manifest)):
            errors.append("Frozen manifest_sha256 mismatch: manifest was modified after freezing")

    return {"valid": not errors, "errors": errors, "warnings": warnings, "summary": check["summary"]}


# --- Uncertainty intervals (pure stdlib, exact small-sample methods) ---


def wilson_ci(hits: int, total: int, z: float = Z_95) -> dict[str, Any] | None:
    """Two-sided Wilson score interval for a binomial proportion hits / total."""
    if total <= 0:
        return None
    if not (0 <= hits <= total):
        raise ValueError(f"Expected 0 <= hits <= total, got {hits}/{total}")
    p = hits / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return {
        "method": "wilson_95",
        "lower": 0.0 if hits == 0 else max(0.0, center - half),
        "upper": 1.0 if hits == total else min(1.0, center + half),
        "n": total,
        "k": hits,
    }


def _poisson_cdf(k: int, lam: float) -> float:
    """Compute P(X <= k) for X ~ Poisson(lam) stably in log space."""
    if lam <= 0.0:
        return 1.0
    if k < 0:
        return 0.0
    log_lam = math.log(lam)
    log_terms = [i * log_lam - lam - math.lgamma(i + 1.0) for i in range(k + 1)]
    m = max(log_terms)
    return min(1.0, math.exp(m) * math.fsum(math.exp(t - m) for t in log_terms))


def _chi2_quantile_wh(df: int, z: float) -> float:
    """Wilson-Hilferty approximation for chi-square quantile (used only for very large k)."""
    term = 1.0 - 2.0 / (9.0 * df) + z * math.sqrt(2.0 / (9.0 * df))
    return max(0.0, df * (term**3))


def poisson_rate_ci(events: int, exposure_hours: float, alpha: float = 0.05) -> dict[str, Any] | None:
    """Exact two-sided Garwood Poisson confidence interval for events / exposure_hours."""
    if exposure_hours <= 0.0:
        return None
    if events < 0:
        raise ValueError(f"Expected non-negative events, got {events}")

    if events > 500:
        z = Z_95 if abs(alpha - 0.05) < 1e-12 else 1.959963984540054
        lam_lo = 0.5 * _chi2_quantile_wh(2 * events, -z)
        lam_hi = 0.5 * _chi2_quantile_wh(2 * (events + 1), z)
        method = "garwood_wilson_hilferty_95"
    else:
        tail = alpha / 2.0
        if events == 0:
            lam_lo = 0.0
        else:
            lo, hi = 0.0, float(events)
            # P(X <= k-1; lambda) strictly decreases from 1.0 at lambda=0 toward 0 as lambda grows.
            while _poisson_cdf(events - 1, hi) > 1.0 - tail:
                hi *= 2.0
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if _poisson_cdf(events - 1, mid) > 1.0 - tail:
                    lo = mid
                else:
                    hi = mid
            lam_lo = 0.5 * (lo + hi)

        lo, hi = float(events), max(1.0, float(events) * 2.0 + 10.0)
        while _poisson_cdf(events, hi) > tail:
            hi *= 2.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _poisson_cdf(events, mid) > tail:
                lo = mid
            else:
                hi = mid
        lam_hi = 0.5 * (lo + hi)
        method = "garwood_exact_95"

    return {
        "method": method,
        "lower": lam_lo / exposure_hours,
        "upper": lam_hi / exposure_hours,
        "k": events,
        "exposure_hours": exposure_hours,
    }


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _bootstrap_cis(
    per_title_rows: list[dict[str, float | int]],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Title-cluster nonparametric bootstrap 95% CIs for pooled metrics."""
    n = len(per_title_rows)
    if n < 2 or resamples <= 0:
        return {
            "method": "title_cluster_bootstrap_95",
            "available": False,
            "resamples": 0,
            "seed": seed,
            "reason": "Requires at least 2 scored titles and resamples > 0",
            "time_recall": None,
            "time_precision": None,
            "event_recall": None,
            "false_alarms_per_hour": None,
        }

    rng = random.Random(seed)
    draws: dict[str, list[float]] = {
        "time_recall": [],
        "time_precision": [],
        "event_recall": [],
        "false_alarms_per_hour": [],
    }
    for _ in range(resamples):
        sample = [per_title_rows[rng.randrange(n)] for _ in range(n)]
        lab_s = math.fsum(r["labelled_seconds"] for r in sample)
        fnd_s = math.fsum(r["found_seconds"] for r in sample)
        cov_s = math.fsum(r["covered_seconds"] for r in sample)
        lab_e = sum(int(r["labelled"]) for r in sample)
        hit_e = sum(int(r["events_hit"]) for r in sample)
        fa_n = sum(int(r["false_alarms_count"]) for r in sample)
        rev_s = math.fsum(r["reviewed_seconds"] for r in sample)
        if lab_s > 0.0:
            draws["time_recall"].append(cov_s / lab_s)
        if fnd_s > 0.0:
            draws["time_precision"].append(cov_s / fnd_s)
        if lab_e > 0:
            draws["event_recall"].append(hit_e / lab_e)
        if rev_s > 0.0:
            draws["false_alarms_per_hour"].append(fa_n * 3600.0 / rev_s)

    def summarize(vals: list[float]) -> dict[str, Any] | None:
        if not vals:
            return None
        return {
            "lower": _percentile(vals, 0.025),
            "upper": _percentile(vals, 0.975),
            "valid_draws": len(vals),
        }

    return {
        "method": "title_cluster_bootstrap_95",
        "available": True,
        "resamples": resamples,
        "seed": seed,
        "time_recall": summarize(draws["time_recall"]),
        "time_precision": summarize(draws["time_precision"]),
        "event_recall": summarize(draws["event_recall"]),
        "false_alarms_per_hour": summarize(draws["false_alarms_per_hour"]),
    }


def _pool_rows(
    title_reports: list[dict[str, Any]],
    rule_id: str | None,
    *,
    tolerance_key: str,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    rows = [
        (tr["reviewed_seconds"], tr[tolerance_key]["overall"] if rule_id is None else tr[tolerance_key]["rules"][rule_id])
        for tr in title_reports
    ]
    labelled = sum(r["labelled"] for _, r in rows)
    found = sum(r["found"] for _, r in rows)
    events_hit = sum(r["events_hit"] for _, r in rows)
    events_missed = sum(r["events_missed"] for _, r in rows)
    false_alarms_count = sum(len(r["false_alarms"]) for _, r in rows)

    labelled_seconds = math.fsum(r["labelled_seconds"] for _, r in rows)
    found_seconds = math.fsum(r["found_seconds"] for _, r in rows)
    covered_seconds = math.fsum(r["covered_seconds"] for _, r in rows)
    missed_seconds = math.fsum(r["missed_seconds"] for _, r in rows)
    excess_seconds = math.fsum(r["excess_seconds"] for _, r in rows)
    false_alarm_seconds = math.fsum(r["false_alarm_seconds"] for _, r in rows)
    reviewed_seconds = math.fsum(rev for rev, _ in rows)
    reviewed_hours = reviewed_seconds / 3600.0

    time_recall = covered_seconds / labelled_seconds if labelled_seconds > 0 else None
    time_precision = covered_seconds / found_seconds if found_seconds > 0 else None
    time_f1 = (
        2.0 * covered_seconds / (labelled_seconds + found_seconds)
        if (labelled_seconds + found_seconds) > 0
        else None
    )
    event_recall = events_hit / labelled if labelled > 0 else None
    fa_per_hour = false_alarms_count / reviewed_hours if reviewed_hours > 0 else None

    def macro(key: str) -> dict[str, Any]:
        vals = [r[key] for _, r in rows if r[key] is not None]
        return {
            "mean": math.fsum(vals) / len(vals) if vals else None,
            "titles_contributing": len(vals),
        }

    cluster_rows = [
        {
            "labelled": r["labelled"],
            "found": r["found"],
            "events_hit": r["events_hit"],
            "labelled_seconds": r["labelled_seconds"],
            "found_seconds": r["found_seconds"],
            "covered_seconds": r["covered_seconds"],
            "false_alarms_count": len(r["false_alarms"]),
            "reviewed_seconds": rev,
        }
        for rev, r in rows
    ]

    pairs = sum(r["boundary_pairs"] for _, r in rows)
    return {
        "boundary_pairs": pairs,
        "start_mae_seconds": math.fsum(r["start_error_seconds"] for _, r in rows) / pairs if pairs else None,
        "end_mae_seconds": math.fsum(r["end_error_seconds"] for _, r in rows) / pairs if pairs else None,
        "titles_with_reviewed_time": sum(1 for rev, _ in rows if rev > 0),
        "titles_with_labels": sum(1 for _, r in rows if r["labelled"] > 0),
        "reviewed_seconds": reviewed_seconds,
        "reviewed_hours": reviewed_hours,
        "labelled": labelled,
        "found": found,
        "events_hit": events_hit,
        "events_missed": events_missed,
        "false_alarms_count": false_alarms_count,
        "labelled_seconds": labelled_seconds,
        "found_seconds": found_seconds,
        "covered_seconds": covered_seconds,
        "missed_seconds": missed_seconds,
        "excess_seconds": excess_seconds,
        "false_alarm_seconds": false_alarm_seconds,
        "time_recall": time_recall,
        "time_precision": time_precision,
        "time_f1": time_f1,
        "event_recall": event_recall,
        "false_alarms_per_hour": fa_per_hour,
        "macro": {
            "time_recall": macro("time_recall"),
            "time_precision": macro("time_precision"),
            "event_recall": macro("event_recall"),
            "false_alarms_per_hour": macro("false_alarms_per_hour"),
        },
        "uncertainty": {
            "event_recall_ci": wilson_ci(events_hit, labelled),
            "false_alarms_per_hour_ci": poisson_rate_ci(false_alarms_count, reviewed_hours),
            "bootstrap": _bootstrap_cis(
                cluster_rows,
                resamples=bootstrap_resamples,
                seed=bootstrap_seed,
            ),
        },
    }


def score_split(
    manifest: dict[str, Any],
    predictions: dict[str, Any],
    *,
    split: str,
    tolerance: float = 0.5,
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 42,
    base_dir: Path | None = None,
    require_frozen: bool = True,
) -> dict[str, Any]:
    """Score one split ('dev' or 'held_out') using purecut.evaluate with exact + tolerant passes."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Expected split in {VALID_SPLITS}, got {split!r}")
    if not (0.0 <= tolerance < math.inf):
        raise ValueError("tolerance must be finite and non-negative")

    if require_frozen or "freeze" in manifest:
        freeze_check = verify_freeze(manifest)
        if not freeze_check["valid"]:
            raise ValueError("Freeze verification failed: " + "; ".join(freeze_check["errors"]))
        warnings = list(freeze_check["warnings"])
    else:
        val = validate_manifest(manifest, require_splits=True)
        if not val["valid"]:
            raise ValueError("Manifest validation failed: " + "; ".join(val["errors"]))
        warnings = list(val["warnings"])

    _, _, rule_ids, policy_sha = _policy_lookup()
    selected = sorted((t for t in manifest["titles"] if t["split"] == split), key=lambda t: t["title_id"])
    if not selected:
        raise ValueError(f"No titles found in split {split!r}")

    title_reports: list[dict[str, Any]] = []
    total_duration = 0.0
    for title in selected:
        tid = title["title_id"]
        duration = float(title["duration"])
        total_duration += duration
        truth = to_evaluate_truth(title)
        found = _resolve_predictions(predictions, tid, base_dir=base_dir)
        exact = evaluate(found, truth, tolerance=0.0)
        tolerant = evaluate(found, truth, tolerance=tolerance)
        title_reports.append(
            {
                "title_id": tid,
                "duration_seconds": duration,
                "reviewed_seconds": exact["reviewed_seconds"],
                "unreviewed_seconds": max(0.0, duration - exact["reviewed_seconds"]),
                "reviewed_fraction": exact["reviewed_seconds"] / duration if duration else None,
                "tags": sorted(title.get("tags", [])),
                "review_status": title.get("review_status", "draft"),
                "exact": exact,
                "tolerant": tolerant,
            }
        )

    exact_overall = _pool_rows(
        title_reports, None, tolerance_key="exact", bootstrap_resamples=bootstrap_resamples, bootstrap_seed=bootstrap_seed
    )
    tolerant_overall = _pool_rows(
        title_reports,
        None,
        tolerance_key="tolerant",
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    exact_rules = {
        rid: _pool_rows(
            title_reports,
            rid,
            tolerance_key="exact",
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        )
        for rid in rule_ids
    }
    tolerant_rules = {
        rid: _pool_rows(
            title_reports,
            rid,
            tolerance_key="tolerant",
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        )
        for rid in rule_ids
    }

    reviewed_seconds = tolerant_overall["reviewed_seconds"]
    reviewed_hours = tolerant_overall["reviewed_hours"]
    unreviewed_seconds = max(0.0, total_duration - reviewed_seconds)

    if len(selected) < 5:
        warnings.append(
            f"Small title count ({len(selected)}): title-cluster bootstrap intervals are coarse or degenerate."
        )
    if tolerant_overall["labelled"] < 30:
        warnings.append(
            f"Low event count ({tolerant_overall['labelled']} labelled events): event recall CI is wide."
        )
    if reviewed_hours < 1.0:
        warnings.append(
            f"Short reviewed exposure ({reviewed_hours:.3f} h): false_alarms_per_hour uncertainty is high."
        )
    if tolerant_overall["false_alarms_count"] == 0 and reviewed_hours > 0:
        ub = tolerant_overall["uncertainty"]["false_alarms_per_hour_ci"]["upper"]
        warnings.append(f"Zero tolerance-adjusted false alarms do not prove zero rate (95% upper bound {ub:.2f}/h).")
    if tolerant_overall["events_missed"] == 0 and tolerant_overall["labelled"] > 0:
        lb = tolerant_overall["uncertainty"]["event_recall_ci"]["lower"]
        warnings.append(f"Zero observed event misses do not prove 100% recall (95% Wilson lower bound {lb:.1%}).")
    if unreviewed_seconds > EPS:
        warnings.append(
            f"{unreviewed_seconds:.2f}s of {total_duration:.2f}s are unreviewed and excluded from scoring."
        )
    if split == "held_out":
        warnings.append("Held-out split: record every evaluation; do not tune thresholds against held-out errors.")

    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": manifest.get("dataset_id", "unnamed"),
        "synthetic": bool(manifest.get("synthetic", False)),
        "split": split,
        "tolerance_seconds": tolerance,
        "manifest_sha256": manifest.get("freeze", {}).get("manifest_sha256"),
        "policy_sha256": policy_sha,
        "sample_size": {
            "titles_scored": len(selected),
            "titles_with_reviewed_time": tolerant_overall["titles_with_reviewed_time"],
            "titles_with_labels": tolerant_overall["titles_with_labels"],
            "duration_seconds": total_duration,
            "reviewed_seconds": reviewed_seconds,
            "reviewed_hours": reviewed_hours,
            "unreviewed_seconds": unreviewed_seconds,
            "reviewed_fraction": reviewed_seconds / total_duration if total_duration else None,
            "labelled_events": tolerant_overall["labelled"],
            "found_events_exact": exact_overall["found"],
            "found_events_tolerant": tolerant_overall["found"],
        },
        "exact": {"overall": exact_overall, "rules": exact_rules},
        "tolerant": {"overall": tolerant_overall, "rules": tolerant_rules},
        "per_title": [
            {
                "title_id": tr["title_id"],
                "duration_seconds": tr["duration_seconds"],
                "reviewed_seconds": tr["reviewed_seconds"],
                "reviewed_fraction": tr["reviewed_fraction"],
                "tags": tr["tags"],
                "review_status": tr["review_status"],
                "exact_overall": tr["exact"]["overall"],
                "tolerant_overall": tr["tolerant"]["overall"],
            }
            for tr in title_reports
        ],
        "notes": [
            "Time recall/precision/missed/excess are exact overlap regardless of event tolerance.",
            "Event precision is omitted because one prediction can cover multiple labels or split one label.",
            "Wilson CIs assume independent events; use title-cluster bootstrap CIs when events cluster within titles.",
        ],
        "warnings": warnings,
    }


def compare_annotations(
    ann_a: dict[str, Any],
    ann_b: dict[str, Any],
    *,
    tolerance: float = 0.5,
) -> dict[str, Any]:
    """Compare two independent human annotation records on their jointly reviewed ranges."""
    dur_a, dur_b = float(ann_a["duration"]), float(ann_b["duration"])
    if abs(dur_a - dur_b) > EPS:
        raise ValueError(f"Annotation durations do not match: {dur_a} vs {dur_b}")
    rev_a = merge([_as_interval(span, dur_a, "ann_a.reviewed") for span in ann_a["reviewed"]])
    rev_b = merge([_as_interval(span, dur_b, "ann_b.reviewed") for span in ann_b["reviewed"]])
    shared = _intersect(rev_a, rev_b)
    truth_a = {
        "version": SCHEMA_VERSION,
        "duration": dur_a,
        "labels": ann_a["labels"],
        "unlabelled": reviewed_to_unlabelled(dur_a, shared),
    }
    res = evaluate(ann_b["labels"], truth_a, tolerance=tolerance)
    overall = res["overall"]
    denom = overall["labelled_seconds"] + overall["found_seconds"]
    time_f1 = 2.0 * overall["covered_seconds"] / denom if denom > 0 else None
    per_rule_f1 = {}
    for rid, row in res["rules"].items():
        rd = row["labelled_seconds"] + row["found_seconds"]
        per_rule_f1[rid] = 2.0 * row["covered_seconds"] / rd if rd > 0 else None
    return {
        "duration_seconds": dur_a,
        "reviewed_a_seconds": _seconds(rev_a),
        "reviewed_b_seconds": _seconds(rev_b),
        "reviewed_overlap_seconds": _seconds(shared),
        "reviewed_only_a_seconds": _seconds(subtract(rev_a, rev_b)),
        "reviewed_only_b_seconds": _seconds(subtract(rev_b, rev_a)),
        "tolerance_seconds": tolerance,
        "overall_time_f1": time_f1,
        "per_rule_time_f1": per_rule_f1,
        "a_as_reference": res,
    }


def make_template(title_id: str, duration: float, *, media_group: str | None = None) -> dict[str, Any]:
    if not title_id.strip():
        raise ValueError("title_id must be non-empty")
    if not (0.0 < duration < math.inf):
        raise ValueError("duration must be positive and finite")
    return {
        "title_id": title_id.strip(),
        "split": None,
        "duration": float(duration),
        "media_group": media_group,
        "content_sha256": None,
        "review_status": "draft",
        "annotators": [],
        "tags": [],
        "reviewed": [],
        "labels": [],
    }


def build_synthetic_demo(*, timestamp: str = "2026-01-01T00:00:00Z") -> tuple[dict[str, Any], dict[str, Any]]:
    """Create a deterministic, fully synthetic dev/held-out benchmark fixture (no real media)."""
    raw_manifest = {
        "version": SCHEMA_VERSION,
        "dataset_id": "synthetic-demo-v1",
        "synthetic": True,
        "titles": [
            {
                "title_id": "syn_dev_01",
                "split": "dev",
                "duration": 600.0,
                "media_group": "syn_group_d1",
                "content_sha256": "0" * 64,
                "review_status": "adjudicated",
                "annotators": ["annotator_a", "annotator_b"],
                "tags": ["dim", "short_event"],
                "reviewed": [[0.0, 240.0], [300.0, 600.0]],
                "labels": [
                    {"label": "nudity", "start": 30.0, "end": 34.0, "modality": "shot"},
                    {"label": "profanity", "start": 120.0, "end": 120.8, "modality": "word"},
                    {"label": "gore", "start": 400.0, "end": 405.0, "modality": "shot"},
                ],
            },
            {
                "title_id": "syn_dev_02",
                "split": "dev",
                "duration": 600.0,
                "media_group": "syn_group_d2",
                "content_sha256": "1" * 64,
                "review_status": "adjudicated",
                "annotators": ["annotator_a", "annotator_b"],
                "tags": ["safe_window", "crowd"],
                "reviewed": [[0.0, 600.0]],
                "labels": [
                    {"label": "combat", "start": 80.0, "end": 95.0, "modality": "shot"},
                    {"label": "kissing", "start": 210.0, "end": 214.0, "modality": "shot"},
                ],
            },
            {
                "title_id": "syn_dev_03",
                "split": "dev",
                "duration": 600.0,
                "media_group": "syn_group_d3",
                "content_sha256": "2" * 64,
                "review_status": "reviewed",
                "annotators": ["annotator_a"],
                "tags": ["background_screen", "multilingual"],
                "reviewed": [[0.0, 600.0]],
                "labels": [
                    {"label": "background_sensitive", "start": 150.0, "end": 156.0, "modality": "box"},
                    {"label": "profanity", "start": 330.0, "end": 331.0, "modality": "word"},
                ],
            },
            {
                "title_id": "syn_held_01",
                "split": "held_out",
                "duration": 900.0,
                "media_group": "syn_group_h1",
                "content_sha256": "3" * 64,
                "review_status": "adjudicated",
                "annotators": ["annotator_a", "annotator_b"],
                "tags": ["action", "dim"],
                "reviewed": [[0.0, 450.0], [510.0, 900.0]],
                "labels": [
                    {"label": "explicit_sex", "start": 100.0, "end": 112.0, "modality": "shot"},
                    {"label": "profanity", "start": 220.0, "end": 220.9, "modality": "word"},
                    {"label": "gore", "start": 600.0, "end": 606.0, "modality": "shot"},
                ],
            },
            {
                "title_id": "syn_held_02",
                "split": "held_out",
                "duration": 900.0,
                "media_group": "syn_group_h2",
                "content_sha256": "4" * 64,
                "review_status": "adjudicated",
                "annotators": ["annotator_a", "annotator_b"],
                "tags": ["short_event", "safe_window"],
                "reviewed": [[0.0, 900.0]],
                "labels": [
                    {"label": "nudity", "start": 50.0, "end": 53.0, "modality": "shot"},
                    {"label": "intimate_audio", "start": 400.0, "end": 404.0, "modality": "audio"},
                    {"label": "safe", "start": 700.0, "end": 720.0, "modality": "shot"},
                ],
            },
            {
                "title_id": "syn_held_03",
                "split": "held_out",
                "duration": 900.0,
                "media_group": "syn_group_h3",
                "content_sha256": "5" * 64,
                "review_status": "reviewed",
                "annotators": ["annotator_a"],
                "tags": ["crowd", "background_screen"],
                "reviewed": [[0.0, 900.0]],
                "labels": [
                    {"label": "background_sensitive", "start": 300.0, "end": 305.0, "modality": "box"},
                    {"label": "profanity", "start": 520.0, "end": 520.7, "modality": "word"},
                    {"label": "nudity", "start": 760.0, "end": 764.0, "modality": "shot"},
                ],
            },
        ],
    }
    manifest = freeze_manifest(raw_manifest, timestamp=timestamp)
    predictions = {
        "syn_dev_01": {
            "version": "1.0",
            "signals": [
                {"label": "nudity", "start": 30.25, "end": 34.25},  # within tolerance
                {"label": "profanity", "start": 120.0, "end": 120.8},  # exact
                {"label": "nudity", "start": 260.0, "end": 265.0},  # inside unreviewed gap (ignored)
                {"label": "gore", "start": 401.0, "end": 404.0},  # partial overlap
            ],
        },
        "syn_dev_02": {
            "decisions": [
                {"category": "kissing", "status": "approved", "start": 210.0, "end": 214.0},
                {"category": "gore", "status": "provisional", "start": 85.0, "end": 88.0},  # false alarm on combat
                {"category": "nudity", "status": "rejected", "start": 500.0, "end": 504.0},  # inactive
            ]
        },
        "syn_dev_03": {
            "version": "1.0",
            "signals": [
                {"label": "background_sensitive", "start": 150.0, "end": 156.0},
                {"label": "profanity", "start": 330.0, "end": 331.0},
            ],
        },
        "syn_held_01": {
            "decisions": [
                {"category": "explicit_sex", "status": "approved", "start": 100.5, "end": 112.0},
                {"category": "profanity", "status": "approved", "start": 220.0, "end": 220.9},
                {"category": "nudity", "status": "approved", "start": 470.0, "end": 474.0},  # unreviewed gap
                {"category": "nudity", "status": "approved", "start": 600.0, "end": 606.0},  # wrong rule for gore
            ]
        },
        "syn_held_02": {
            "version": "1.0",
            "signals": [
                {"label": "nudity", "start": 50.0, "end": 53.0},
                # intimate_audio missed intentionally
                {"label": "gore", "start": 705.0, "end": 707.0},  # false alarm on safe window
            ],
        },
        "syn_held_03": {
            "decisions": [
                {"category": "background_sensitive", "status": "approved", "start": 300.2, "end": 305.2},
                {"category": "profanity", "status": "approved", "start": 520.0, "end": 520.7},
                {"category": "nudity", "status": "approved", "start": 760.0, "end": 764.0},
            ]
        },
    }
    return manifest, predictions


def _fmt(value: float | None, spec: str = ".1%") -> str:
    return format(value, spec) if value is not None else "-"


def _fmt_ci(ci: dict[str, Any] | None, spec: str = ".1%") -> str:
    if not ci or ci.get("lower") is None or ci.get("upper") is None:
        return "-"
    return f"[{format(ci['lower'], spec)}, {format(ci['upper'], spec)}]"


def format_score_table(report: dict[str, Any]) -> str:
    s = report["sample_size"]
    lines = [
        f"Dataset: {report['dataset_id']} | Split: {report['split']} | Tolerance: {report['tolerance_seconds']:.2f}s",
        f"Synthetic: {report['synthetic']} | Titles: {s['titles_scored']} "
        f"(with labels: {s['titles_with_labels']}) | Reviewed: {s['reviewed_seconds']:.1f}s "
        f"({s['reviewed_hours']:.3f}h, {_fmt(s['reviewed_fraction'])})",
        "",
        "Rule     Labels Found  TimeRec TimePrec  TimeF1  EvtRec(tol)  EvtRec 95%CI      Miss(s) Exc(s)  FA/h(tol) FA/h 95%CI",
    ]
    for key, row in {**report["tolerant"]["rules"], "Overall": report["tolerant"]["overall"]}.items():
        u = row["uncertainty"]
        lines.append(
            f"{key:8} {row['labelled']:6} {row['found']:5} "
            f"{_fmt(row['time_recall']):>8} {_fmt(row['time_precision']):>8} {_fmt(row['time_f1']):>7} "
            f"{_fmt(row['event_recall']):>12} {_fmt_ci(u['event_recall_ci']):>17} "
            f"{row['missed_seconds']:8.2f} {row['excess_seconds']:6.2f} "
            f"{_fmt(row['false_alarms_per_hour'], '.2f'):>9} "
            f"{_fmt_ci(u['false_alarms_per_hour_ci'], '.2f')}"
        )
    bs = report["tolerant"]["overall"]["uncertainty"]["bootstrap"]
    if bs["available"]:
        lines.append("")
        lines.append(
            f"Bootstrap 95% CI ({bs['resamples']} title-cluster draws, seed={bs['seed']}): "
            f"time_recall={_fmt_ci(bs['time_recall'])} "
            f"time_precision={_fmt_ci(bs['time_precision'])} "
            f"event_recall={_fmt_ci(bs['event_recall'])} "
            f"fa/h={_fmt_ci(bs['false_alarms_per_hour'], '.2f')}"
        )
    if report["warnings"]:
        lines.append("")
        lines.append("Warnings:")
        for w in report["warnings"]:
            lines.append(f"  - {w}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tmpl = sub.add_parser("template", help="Print a blank title annotation template with empty reviewed=[].")
    p_tmpl.add_argument("--title-id", required=True)
    p_tmpl.add_argument("--duration", type=float, required=True)
    p_tmpl.add_argument("--media-group")
    p_tmpl.add_argument("--out", type=Path)

    p_val = sub.add_parser("validate", help="Validate manifest schema, explicit reviewed ranges, and disjointness.")
    p_val.add_argument("manifest", type=Path)
    p_val.add_argument("--require-splits", action="store_true")
    p_val.add_argument("--json", action="store_true")

    p_frz = sub.add_parser("freeze", help="Freeze title-disjoint dev/held_out splits with SHA-256 hashes.")
    p_frz.add_argument("manifest", type=Path)
    p_frz.add_argument("--out", type=Path, required=True)
    p_frz.add_argument("--dev-ratio", type=float, default=0.5)
    p_frz.add_argument("--seed", type=int, default=42)
    p_frz.add_argument("--timestamp")

    p_ver = sub.add_parser("verify", help="Verify frozen manifest integrity and split disjointness.")
    p_ver.add_argument("manifest", type=Path)
    p_ver.add_argument("--json", action="store_true")

    p_scr = sub.add_parser("score", help="Score predictions against one frozen split using purecut.evaluate.")
    p_scr.add_argument("manifest", type=Path)
    p_scr.add_argument("predictions", type=Path)
    p_scr.add_argument("--split", choices=VALID_SPLITS, required=True)
    p_scr.add_argument("--tolerance", type=float, default=0.5)
    p_scr.add_argument("--bootstrap", type=int, default=2000)
    p_scr.add_argument("--seed", type=int, default=42)
    p_scr.add_argument("--json", action="store_true")

    p_agr = sub.add_parser("agree", help="Measure inter-annotator agreement on jointly reviewed ranges.")
    p_agr.add_argument("ann_a", type=Path)
    p_agr.add_argument("ann_b", type=Path)
    p_agr.add_argument("--tolerance", type=float, default=0.5)
    p_agr.add_argument("--json", action="store_true")

    p_demo = sub.add_parser("demo", help="Run synthetic-only end-to-end benchmark workflow demonstration.")
    p_demo.add_argument("--out-dir", type=Path)
    p_demo.add_argument("--tolerance", type=float, default=0.5)
    p_demo.add_argument("--bootstrap", type=int, default=500)
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "template":
            doc = make_template(args.title_id, args.duration, media_group=args.media_group)
            if args.out:
                write_json(args.out, doc)
            else:
                print(json.dumps(doc, indent=2, allow_nan=False))
            return 0

        if args.cmd == "validate":
            result = validate_manifest(read_json(args.manifest), require_splits=args.require_splits)
            if args.json:
                print(json.dumps(result, indent=2, allow_nan=False))
            else:
                print("VALID" if result["valid"] else "INVALID")
                for e in result["errors"]:
                    print(f"ERROR: {e}")
                for w in result["warnings"]:
                    print(f"WARN: {w}")
            return 0 if result["valid"] else 1

        if args.cmd == "freeze":
            frozen = freeze_manifest(
                read_json(args.manifest),
                dev_ratio=args.dev_ratio,
                seed=args.seed,
                timestamp=args.timestamp,
            )
            write_json(args.out, frozen)
            print(json.dumps(frozen["freeze"], indent=2, allow_nan=False))
            return 0

        if args.cmd == "verify":
            result = verify_freeze(read_json(args.manifest))
            if args.json:
                print(json.dumps(result, indent=2, allow_nan=False))
            else:
                print("FROZEN_OK" if result["valid"] else "FROZEN_INVALID")
                for e in result["errors"]:
                    print(f"ERROR: {e}")
                for w in result["warnings"]:
                    print(f"WARN: {w}")
            return 0 if result["valid"] else 1

        if args.cmd == "score":
            report = score_split(
                read_json(args.manifest),
                read_json(args.predictions),
                split=args.split,
                tolerance=args.tolerance,
                bootstrap_resamples=args.bootstrap,
                bootstrap_seed=args.seed,
                base_dir=args.predictions.resolve().parent,
            )
            if args.json:
                print(json.dumps(report, indent=2, allow_nan=False))
            else:
                print(format_score_table(report))
            return 0

        if args.cmd == "agree":
            report = compare_annotations(
                read_json(args.ann_a), read_json(args.ann_b), tolerance=args.tolerance
            )
            if args.json:
                print(json.dumps(report, indent=2, allow_nan=False))
            else:
                print(
                    f"Shared reviewed: {report['reviewed_overlap_seconds']:.2f}s | "
                    f"Time F1: {_fmt(report['overall_time_f1'])}"
                )
            return 0

        if args.cmd == "demo":
            manifest, predictions = build_synthetic_demo()
            if args.out_dir:
                args.out_dir.mkdir(parents=True, exist_ok=True)
                write_json(args.out_dir / "manifest.frozen.json", manifest)
                write_json(args.out_dir / "predictions.json", predictions)
            dev_report = score_split(
                manifest,
                predictions,
                split="dev",
                tolerance=args.tolerance,
                bootstrap_resamples=args.bootstrap,
                bootstrap_seed=args.seed,
            )
            held_report = score_split(
                manifest,
                predictions,
                split="held_out",
                tolerance=args.tolerance,
                bootstrap_resamples=args.bootstrap,
                bootstrap_seed=args.seed,
            )
            if args.out_dir:
                write_json(args.out_dir / "dev_report.json", dev_report)
                write_json(args.out_dir / "held_out_report.json", held_report)
            if args.json:
                print(
                    json.dumps(
                        {"dev": dev_report, "held_out": held_report},
                        indent=2,
                        allow_nan=False,
                    )
                )
            else:
                print(format_score_table(dev_report))
                print("\n" + "=" * 80 + "\n")
                print(format_score_table(held_report))
            return 0
    except (KeyError, OSError, TypeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
