# Reproducible benchmark

Run `python tools/benchmark_session.py --models` in the project environment. Omit the flag for a model-free engineering smoke test. The script creates the 16-second 640x360 demo with a moving disc, tone, subtitles and simulated decisions. It opens, analyzes, plans, tracks, renders and verifies twice in a temporary workspace, printing one JSON object per pass. Cold means empty PureCut caches in a new process. Warm reuses models, paths and workspace. OS caches were not flushed.

For the comparison, export `git archive --format=zip -o base.zip 74888e2 src`, unpack into an empty folder and set PYTHONPATH to its absolute src directory. Confirm purecut.__file__, run the same harness, then set PYTHONPATH to the current src and repeat. Use installed models and run sequentially. Do not add the archives to Git.

## Final paired run

| Measure | Baseline cold | Session cold | Baseline warm | Session warm |
|---|---:|---:|---:|---:|
| End to end, seconds | 32.441 | 32.931 | 3.549 | 3.267 |
| Analysis | 10.091 | 10.382 | 0.090 | 0.097 |
| First scan including decode | 9.821 | 10.132 | 0.0075 | 0.0077 |
| Detail | 0.070 | 0.061 | 0.039 | 0.041 |
| Scene grouping | 0.0084 | 0.0046 | 0.0025 | 0.0025 |
| Source transcription | 5.822 | 5.144 | 0.0068 | 0.0070 |
| Language processing | 0.0038 | 0.0033 | 0.0025 | 0.0022 |
| Plan including tracks | 2.482 | 2.236 | 0.036 | 0.034 |
| Track worker seconds | 2.401 | 2.155 | cached | cached |
| Render | 3.363 | 3.473 | 0.786 | 0.775 |
| Verification | 16.346 | 16.705 | 2.534 | 2.255 |
| Python CPU seconds | 182.58 | 183.41 | 0.625 | 0.547 |
| Python process peak bytes, cumulative | 3425083392 | 3472326656 | 3425083392 | 3472326656 |
| Workspace bytes | 1710804 | 1710788 | 1710804 | 1710788 |
| Output bytes | 459926 | 459926 | 459926 | 459926 |

Wall clocks overlap, especially transcription and scan. Stage totals cannot be summed. CPU time and peak working set exclude FFmpeg children. CPU utilization, GPU load, peak process-tree RAM and decoder-only time were NOT MEASURED. The compact generated input rarely triggers expensive detailed models. The optional extra audit was measured separately. One pair gives a 1.5% slower cold run and 7.9% faster warm run. Earlier runs varied substantially. No general speed guarantee follows.

## Long-output comparison

The original and grouped blur checks ran sequentially against the same local output and source using the saved EDL and the same hardware. The original took 206.15 seconds and grouped extraction took 85.18 seconds, down 58.7%. All 365 checks across 69 blur intervals produced an identical report, including five uncertain shape observations. This measurement preceded sharing the same grouping code with cuts and untouched checks. The audio comparison covered 33 intervals in 16.75 seconds including extraction. The separate 40-frame audit took 69.36 seconds, highest combined score 0.1103. Zero alerts do not establish recall. No full long-film processing time was measured for the final code.

## Accuracy protocol

Use `python -m purecut.evaluate EDL_OR_SIGNALS LABELS --tolerance 0 --json` on held-out labelled intervals. Repeat with agreed event tolerance. Mark unreviewed windows unlabelled. Split titles before tuning. Report time precision and recall, event recall, exact misses and excess, and tolerance-adjusted false alarms per reviewed hour. Report action and mask correctness separately. Generated detector scores and selected owner feedback do not provide real-world labels.
