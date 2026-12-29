# Causes and limits of attribution

The Session 01 [findings](../session-01/FINDINGS.md), [implementation](../session-01/IMPLEMENTATION.md), [failed experiments](../session-01/FAILED_EXPERIMENTS.md) and [priorities](../session-01/NEXT_SESSION.md) informed these controls.

|Observed failure|Where evidence was lost|Disposition|
|---|---|---|
|A short marker between two ordinary observations received no close look|First-pass sampling|Optional extra pictures, [experiment](07_VISUAL_INTELLIGENCE.md)|
|A single gore cue after a nudity cue lost its own label|Flash handling replaced the current labels with preceding ones|Reproduced on regular samples, preserved both in the default path|
|A moving target reversed inside one mask interval|The endpoint hull missed the interior extremum|Old mask covered 0 of 100 target pixels. Added intermediate keyframes and changed render cache version|
|A center mute could only return uncertainty|Mono mix retains unrelated channels|Separate FC extraction where both layouts support it|
|Replacement file at the same path picked up another render's EDL|Snapshot selection used the path alone|Fingerprint and EDL checks for new CLI renders|
|A corrective export could displace a better one even with a new technical failure|The stop decision occurred after replacement|Restore prior state, tested with an injected failure|

## Local regression evidence

Read-only aggregate check of four historical snapshots, one surviving output, 427 stored visual signals and 97 prior feedback entries. The editable draft has 141 decisions versus 162 in the surviving snapshot. All feedback concerned selected edits on earlier versions. Of 97 entries, 50 were marked correct, 28 false positives, 7 needing improvement, 6 wrong category, 3 wrong timing, 2 inadequate blur and 1 unnecessary cut. Matching by historical render and exact decision ID linked 77. Of 18 linked false positives, 8 concerned R5, 4 R2, 3 R6, 2 R3 and 1 R1. The 20 unmatched entries were not guessed.

The saved report remained uncertain for masks, visual rescan and listening. No owner feedback was used to tune thresholds. These selections cannot measure missed content or establish a current error rate. No causal attribution to darkness, object size, model calibration or narrative context can be made from an edit verdict alone.
