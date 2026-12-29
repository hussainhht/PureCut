# Tracking and masking

Run `python tools/mask_trial.py NEW_FOLDER` and then `python tools/mask_trial.py OTHER_NEW_FOLDER --oracle`. These synthetic 640x360 tests use the actual tracker, mask painter and FFmpeg renderer. Four scenarios, 36 seconds per style, three styles per condition. Source presentation times come from FrameTable. Each target is a patterned ellipse with a known trajectory. The oracle adds a perfect visible box every second to the original sparse path anchors. Production has no such oracle.

|Scenario|Visible frames|Target area without full opacity, sparse → oracle|Background touched, sparse → oracle|Full-mask seconds, sparse → oracle|Changed full-mask area per step, sparse → oracle|
|---|---:|---:|---:|---:|---:|
|Crossing|192|14.66% → 0.57%|3.71% → 4.10%|0 → 0|0.31% → 0.28%|
|Occlusion|240|0% → 0.01%|34.31% → 26.85%|2.87 → 2.08|0.83% → 0.85%|
|Erratic motion|233|22.54% → 11.74%|31.85% → 20.63%|2.71 → 1.37|1.32% → 2.21%|
|Shot boundary|192|0.02% → 0%|6.72% → 3.08%|0.17 → 0|1.20% → 0.18%|

Percentages average per-visible-frame fractions. The geometry is reconstructed from the tracked boxes and bilinear mask upscaling. Partial feather counts as incomplete coverage and as obstruction outside the target. Stability includes intended motion. Full-mask time is distinct from internal tracker loss. Crossing scores use the union, which can hide identity swaps. The irregular target leaves view for seven frames.

Mean absolute RGB change on target pixels for blur, pixelate and solid respectively was 80.11, 49.94, 131.48 for crossing and 90.34, 79.71, 119.28 for erratic motion with sparse anchors. Larger change does not prove less recognizability. No style recovered an area outside its mask. No default style or tracking threshold changed.

**Implemented separately.** A turn inside a single long display interval was outside the endpoint hull. Including interior keyframes covered all 100 previously unmasked test pixels. The guard can obscure more background during a reversal. The trial above tests tracker behavior, not an estimate of the effect of this guard on films.
