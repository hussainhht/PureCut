# Negative results and revisions

- Extra motion-driven samples missed 19 of 48 moving-background events, identical to baseline. The extra pass also launched too many decoders. Kept opt-in only.
- The original flash rule lost one of two labels. The integration control failed with only nudity where gore was also expected. The union now preserves both.
- Endpoint-only masks failed a reversal. The new test failed before the interior keyframe fix. Tracking still drifts even with accurate periodic anchors.
- Initial tracking instrumentation failed three tests due to a missing stream size. Later review found zero-duration tracks, mismatched shape geometry and an unreliable color-difference proxy. Replaced those measurements and reran all scenarios. No policy relaxation to reduce obstruction.
- The voice prototype selected all four synthetic confounders. It also flagged extensive human speech. Rejected automatic muting. Background music can suppress even target patterns.
- Rejected unconditional acceptance of a repair with zero new findings. A test injected a new blur failure and verified restoration of the first output.
- The first benchmark had substantial load interference. Both that result and the later pair are [reported](12_PERFORMANCE_BENCHMARKS.md).
- Rejected a blanket GPL claim about all PyAV wheels after querying this installation's codec library. Exact distribution still needs audit.
