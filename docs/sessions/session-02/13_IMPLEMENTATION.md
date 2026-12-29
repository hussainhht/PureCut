# Implementation guide

Use the existing editable installation and virtual environment. No setup change.

- `purecut analyze VIDEO --sampling stagger --json` adds a midpoint pass. Substitute adaptive for motion-based proposals. Both options also work with edit. See [visual](07_VISUAL_INTELLIGENCE.md).
- `python tools/audio_events.py VIDEO --list-tracks` then `python tools/audio_events.py VIDEO --track 0 --subtitles MATCHING.srt --out NEW.json` after confirming track 0 is intended. Review-only diagnostics can contain local metadata. Store outside the repository.
- `purecut verify VIDEO -o OUTPUT --audit-tiles 4 --json` adds up to 16 views. [Recovery](10_INDEPENDENT_VERIFICATION.md) is automatic in edit. Never overwrite an earlier output for an experiment.
- `python tools/title_benchmark.py demo --bootstrap 500 --seed 42` exercises split validation and scoring. [Annotation workflow](11_ACCURACY_BENCHMARKS.md).
- `python tools/mask_trial.py NEW_FOLDER` generates local fixtures. See [mask results](09_TRACKING_AND_MASKS.md).

The CLI and pipeline own sampling configuration. The visual analyzer preserves flash labels. Speech extraction has a distinct FC cache. The mask painter handles reversals, FFmpeg uses render version 6. jobs, verify and report share identity fields. core/repair.py owns comparison and restoration. evaluate.py adds boundary errors. R6, the policy, renderer authority and model registry are unchanged.
