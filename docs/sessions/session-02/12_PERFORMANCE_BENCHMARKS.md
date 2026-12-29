# CPU performance

A paired run of `python tools/benchmark_session.py --models` used one fresh process per revision. The first used `git archive 981885f src tools/benchmark_session.py` in a temporary directory, with its src directory on PYTHONPATH. The second used the working tree. Import location was checked. Each process generated a 16-second demo, ran a cold workspace and then reused it. Both used installed local models plus injected decisions. All nine checks passed in all four runs.

|Measurement|981885f|Session 02|
|---|---:|---:|
|Cold wall seconds|36.16|34.48|
|Warm wall seconds|4.46|3.96|
|Cold verification seconds|20.05|19.00|
|Warm verification seconds|3.27|2.65|
|Python process peak bytes|3,395,031,040|3,445,002,240|

The pair used default sampling and the pipeline API, excluding CLI snapshot hashing, repair and optional audits. The last single-label flash fix and report changes came later. A development run under contention took 49.48 s cold and 6.74 s warm. One pair cannot establish a speedup. Cold means new workspace, with OS caches uncontrolled. No thermal, child-process peak or long-film runtime measurement.

Additional sample timings and call counts are in [visual trials](07_VISUAL_INTELLIGENCE.md). The adaptive method made expensive individual seeks. For a fresh high-density experiment test the existing 4 fps scan first. Preserve the cache for deepening previous analyses. Avoid loading multiple large models concurrently with this machine's limited free memory.
