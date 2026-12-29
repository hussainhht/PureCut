# Accuracy Benchmarks Workflow

`tools/title_benchmark.py` implements a reproducible, title-disjoint evaluation workflow built directly on `purecut.evaluate`. It uses synthetic fixtures only and stores no media, transcripts, or identifying titles.

> **Status:** Synthetic workflow verified; **no real-world accuracy benchmark exists yet**. Zero errors or high scores on the synthetic demo do not establish production recall or false-alarm rates.

## Design rules

- **Explicitly reviewed ranges:** Every title record must declare a `reviewed` list of `[start, end]` intervals in source seconds (use `[]` if nothing was reviewed). Unmentioned time is converted to `unlabelled` via `purecut.core.timeline.subtract([(0, duration)], merge(reviewed))` and is never treated as safe.
- **No unreviewed labels:** Labels extending outside `reviewed` fail validation.
- **Frozen title-disjoint splits:** `freeze` validates the manifest, keeps shared `media_group` and `content_sha256` entries in the same split, checks zero cross-split leakage, and stamps canonical SHA-256 hashes for `dev`, `held_out`, the full manifest, and the active policy (`policy_sha256`). Any post-freeze edit fails `verify` and blocks `score`.
- **Single scoring engine:** Interval matching, rule separation (wrong rule cannot earn a hit), preserved labels (`combat`, `blood_mild`, `minor_injury`, `safe`), and active EDL filtering (`from_edl`) are delegated directly to `purecut.evaluate`.
- **Both exact and tolerant passes:** Every `score` call runs `tolerance=0.0` (`exact`) and `tolerance=T` (`tolerant`, default `0.5s`). Time recall, time precision, time F1, missed seconds, and excess seconds are always exact overlap. Event recall, false alarm counts, and false alarms per reviewed hour are reported per rule (`R1..R6`) and pooled (`Overall`), alongside macro-averaged per-title means.
- **Sample size and uncertainty:** Every report includes title count, reviewed hours, unreviewed seconds, labelled event count, Wilson 95% CI for event recall, exact Garwood Poisson 95% CI for false alarms per reviewed hour (Wilson-Hilferty fallback for `k > 500`), and deterministic title-cluster nonparametric bootstrap 95% CIs (when `>= 2` titles). Event precision is intentionally omitted because one prediction can span multiple labels or split one label.
- **Small-sample warnings:** Reports automatically flag synthetic data, `< 5` titles, `< 30` labelled events, `< 1.0` reviewed hour, zero observed false alarms (with 95% upper bound), zero observed misses (with 95% Wilson lower bound), partial review coverage, and held-out evaluations.

## CLI usage

Run from the repository root using the project environment:

```powershell
# 1. Generate a blank annotation template (starts with reviewed: [])
.venv\Scripts\python tools/title_benchmark.py template --title-id syn_new_01 --duration 600 --media-group grp_01 --out title.json

# 2. Validate schema, explicit reviewed ranges, labels, and split disjointness
.venv\Scripts\python tools/title_benchmark.py validate manifest.json --require-splits --json

# 3. Freeze title-disjoint dev / held_out splits with SHA-256 integrity hashes
.venv\Scripts\python tools/title_benchmark.py freeze manifest.json --out manifest.frozen.json --dev-ratio 0.5 --seed 42

# 4. Verify frozen integrity before any run
.venv\Scripts\python tools/title_benchmark.py verify manifest.frozen.json

# 5. Measure inter-annotator agreement on jointly reviewed windows only
.venv\Scripts\python tools/title_benchmark.py agree annotator_a.json annotator_b.json --tolerance 0.5 --json

# 6. Score predictions (map of title_id -> EDL JSON, signals JSON, or relative file path)
.venv\Scripts\python tools/title_benchmark.py score manifest.frozen.json predictions.json --split dev --tolerance 0.5 --bootstrap 2000 --seed 42
.venv\Scripts\python tools/title_benchmark.py score manifest.frozen.json predictions.json --split held_out --tolerance 0.5 --bootstrap 2000 --seed 42 --json

# 7. Run the self-contained synthetic demo (optionally writing fixtures and reports to --out-dir)
.venv\Scripts\python tools/title_benchmark.py demo --bootstrap 500 --seed 42
```

### Annotation & prediction shapes

- **Manifest:** `{"version": "1.0", "dataset_id": "...", "synthetic": false, "titles": [...]}`. Each title has `title_id`, `split` (`"dev"`, `"held_out"`, or `null` before freeze), `duration`, optional `media_group`, optional `content_sha256`, `review_status`, `annotators`, `tags`, required `reviewed: [[start, end], ...]`, and `labels: [{"label": "...", "start": ..., "end": ..., "policy_rule"?: "...", "modality"?: "shot|word|audio|box"}]`.
- **Predictions:** `{"<title_id>": <edl_or_signals_dict_or_path>, ...}`. EDL inputs filter through `purecut.evaluate.from_edl`; signals inputs read `doc["signals"]`.

## Synthetic demo output

Executed with `.venv\Scripts\python tools/title_benchmark.py demo --bootstrap 500 --seed 42` (3 synthetic dev titles, 3 synthetic held-out titles; **not real-world accuracy**):

| Split | Titles | Reviewed | Time recall | Time precision | Time F1 | Event recall (0.5s) | Wilson 95% CI | Missed (s) | Excess (s) | FA/h (0.5s) | Poisson 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev` | 3 | 1740.0s (0.483h, 96.7%) | 89.2% | 85.1% | 87.1% | 100.0% (6/6) | [61.0%, 100.0%] | 2.25 | 3.25 | 2.07 (1/0.483h) | [0.05, 11.53] |
| `held_out` | 3 | 2640.0s (0.733h, 97.8%) | 69.9% | 75.2% | 72.5% | 75.0% (6/8) | [40.9%, 92.9%] | 10.70 | 8.20 | 2.73 (2/0.733h) | [0.33, 9.85] |

Title-cluster bootstrap 95% CIs (500 draws, seed 42):
- `dev`: `time_recall=[77.0%, 100.0%]`, `time_precision=[57.1%, 100.0%]`, `event_recall=[100.0%, 100.0%]`, `fa/h=[0.00, 6.00]` (degenerate because all 3 dev titles had 100% event recall)
- `held_out`: `time_recall=[42.9%, 97.9%]`, `time_precision=[60.0%, 97.9%]`, `event_recall=[50.0%, 100.0%]`, `fa/h=[0.00, 4.29]`

The synthetic fixture intentionally includes a tolerance-shifted hit (`R3`), a partial overlap (`R5`), a false alarm on `combat` (`R5`) and `safe` (`R3`/`R5`), a wrong-rule confusion (`gore` labelled as `nudity`), a missed `intimate_audio` event (`R2`), an inactive `rejected` EDL decision, and predictions inside unreviewed gaps.

## Known gaps and next steps

1. **No real labelled corpus:** No licensed, anonymized, human-annotated dev/held-out dataset exists in this repository. Required categories include dim lighting, crowds, action, background screens, short events, safe windows, and all policy languages (`en`, `ar`, `ar-latn`, `hi`, `hi-latn`).
2. **Action and mask correctness not scored:** `title_benchmark.py` scores interval timing and policy-rule identity via `purecut.evaluate`. It does not score whether `blur_region` masks covered target boxes/polygons without leakage, whether `remove_segment` vs `blur_region` was the right action, or subtitle/card reading quality.
3. **Single-annotator & adjudication tracking is metadata only:** `agree` compares two records on their shared reviewed window, but the manifest does not yet enforce multi-annotator sign-off or record adjudication diffs.
4. **No tag-stratified breakdown yet:** Titles carry `tags` (e.g. `dim`, `crowd`, `short_event`, `safe_window`, `background_screen`), and `score` preserves them per title, but pooled metrics are not yet sliced by tag.
5. **No held-out access audit log:** `score --split held_out` emits a warning, but nothing persists a counter or append-only audit log of how many times the held-out split has been evaluated during development.
6. **Wilson CI independence assumption:** `wilson_ci` treats events as independent; when events cluster inside a title, prefer the title-cluster bootstrap CI (which itself requires more than 3–5 titles to avoid degenerate bounds).
7. **Timing drift / frame-level alignment:** All inputs are assumed to be source-container seconds; the benchmark tool does not verify frame-table integrity or audio/subtitle drift against media files.
8. **Policy drift:** `verify` warns (rather than fails) if the active policy SHA-256 differs from `freeze.policy_sha256` so historical manifests remain inspectable, so callers comparing runs must check `policy_sha256`.

## Verification

```powershell
.venv\Scripts\python -m pytest tests/test_title_benchmark.py tests/test_evaluate.py tests/test_evaluation_session.py -v
```

Result: `34 passed in 11.08s` (9 new tests in `tests/test_title_benchmark.py`, 13 in `tests/test_evaluate.py`, 12 in `tests/test_evaluation_session.py`).

## Boundary metrics

For each rule and the pooled score, `boundary_pairs` counts strictly overlapping one-to-one reviewed intervals. Start and end mean absolute errors are in seconds, null without pairs. Splits, merges, misses and tolerance-only hits stay outside that denominator. Always report missed and excess seconds alongside it. Freeze and archive the manifest before tuning. Keep labels, title mappings and outputs outside version control.
