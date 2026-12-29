# PureCut engineering session 02

**Disposition**  Local engineering alpha on engineering/session-02. Human-supervised use only. No remote changes and no private export. [Baseline](02_BASELINE.md) and [causes](03_ROOT_CAUSE_ANALYSIS.md).

**Implemented**  Preserved adjacent shot evidence, added two optional sampling schedules, covered mask reversals, isolated supported center mutes, added crop inspections and restored the prior verified output when corrections regress. See [decisions](06_ARCHITECTURE_DECISIONS.md), [verification](10_INDEPENDENT_VERIFICATION.md) and [usage](13_IMPLEMENTATION.md).

**Validated on controlled inputs**  On 144 generated appearances, regular sampling missed 69. Stagger missed 30 but increased extra marked time. The existing 4 fps option had less excess time than stagger. [Visual details](07_VISUAL_INTELLIGENCE.md). [Mask trials](09_TRACKING_AND_MASKS.md) expose drift. Reliable periodic positions would help, but these were supplied by an oracle.

**Experimental**  The nonverbal detector raised 62 prompts in 120 licensed speech clips. No automatic edits. See [audio](08_AUDIO_INTELLIGENCE.md) and [rejected experiments](15_FAILED_EXPERIMENTS.md).

**Not measured**  No defensible change in sensitive-content accuracy, unnecessary edits or story preservation on films. [Title-disjoint workflow](11_ACCURACY_BENCHMARKS.md) is ready for human annotations. Release remains blocked by evidence and packaging gaps.

[Research](04_RESEARCH_DISCOVERIES.md) · [Models](05_MODEL_COMPARISON.md) · [Licenses](18_LICENSE_REVIEW.md) · [Performance](12_PERFORMANCE_BENCHMARKS.md) · [Tests](14_TEST_RESULTS.md) · [Team](16_AGENT_ACTIVITY.md) · [Usage and resources](17_TOKEN_AND_RESOURCE_USAGE.md) · [Limits](19_REMAINING_LIMITATIONS.md) · [Next session](20_NEXT_SESSION.md)
