# Session 02 priorities

| Priority | Task | Expected benefit | Difficulty and dependency |
|---|---|---|---|
| 1 | Freeze development and held-out sets. Annotate independently by shot, word, audio event and target box. Include safe windows, short events, dim shots, crowds, action and background screens. | Measure actual misses, excess edits and false alarms per hour. | High. Requires rights and reviewer agreement. Mark all unreviewed ranges explicitly. |
| 2 | Benchmark proposal misses with denser staggered sampling and an independent model on the held-out set. Include false-alarm budgets. | Reduce missed short appearances and estimate marginal recall per CPU minute. | High. Depends on labels and local model license review. |
| 3 | Add center and surround isolation, then evaluate a local sound-event candidate against pain, exercise and ordinary speech. | Verify channel bleed and flag off-screen cues while protecting dialogue. | High. Requires multichannel fixtures, timing labels and conversion parity. |
| 4 | Measure per-frame mask coverage and leakage during crossings, occlusion and lost tracks. Compare local stronger masks against additional unnecessary blur area. | Fewer residual shapes, less manual review. | Medium to high. Needs box or polygon labels and local owner review. |
| 5 | Profile repeated long jobs with per-model latency, temperature, peak process-tree memory, stable output identity and hot/cold verification. | Establish sustainable speed and eliminate redundant inference safely. | Medium. Repeat on at least one additional machine. |
| 6 | Keep the best verified candidate when a repair regresses. Bind snapshots to output fingerprints and add blind review of dialogue and cards. | Better recovery and clearer audit history. | Medium. Needs a storage budget and comparison criteria. |

Before distribution, audit code, weights, translations, codecs and model conversions for the exact package. Repeat on other supported systems.
