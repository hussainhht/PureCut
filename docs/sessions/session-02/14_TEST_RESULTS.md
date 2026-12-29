# Integration results

Windows project environment, from the repository root.

```powershell
$env:PURECUT_FILMCRAFT = (Resolve-Path .tools/filmcraft/filmcraft-cli.exe).Path
.venv/Scripts/python -m pytest -n 4 -q -rs --tb=short
.venv/Scripts/python -m pytest --run-models -m models -q -rs
```

|Run|Passed|Skipped or deselected|Wall seconds|
|---|---:|---:|---:|
|Opening standard|547|5 skipped|192.24|
|Opening local models|5|586 deselected during parallel development|163.81|
|Intermediate integration|615|5 skipped|179.74|
|Final standard|617|5 skipped|156.87|
|Final local models|5|617 deselected|91.15|

622 distinct passing tests including the five model cases, up 70 from 552. No final failures. Model tests cover FLEURS speech, alignment and story behavior. They do not validate visual recall.

New controls include a changed file at the same path, regression after a corrective render, restored sidecars and metadata, 5.1 mute and leak, cropped marker detection, boundary-pair exclusions, motion reversal, damaged timestamps, caching, mixed flash evidence, synthetic voice confounders, mask trials, annotation agreement and split integrity. The full CLI regression test compared the retained fingerprint and report and confirmed no rejected render was published to history.

See [experimental failures](15_FAILED_EXPERIMENTS.md) for early failures and test-harness fixes. The title benchmark demo also ran with 500 bootstrap resamples and seed 42. No cross-platform or commercial package test.

## Installed visual model smoke test

A new four-second synthetic clip ran through the actual local suite (Marqo, CLIP, SigLIP 2, Freepik levels and D-FINE configured). Regular analysis inspected 8 frames in 3.56 s. With that workspace warm, stagger inspected 16 in 2.53 s, adaptive 9 in 1.14 s. These sequential times are not a cold speed comparison. The resulting export yielded one whole-frame and four crop scores with no alerts. Speech recognition was disabled for this visual test and second listening correctly returned not_run. No positive semantic claim follows from a geometric clip.
