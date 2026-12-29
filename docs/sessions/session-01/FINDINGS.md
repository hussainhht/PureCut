# Findings and disposition

| ID | Severity | Expected and observed | Cause, action and evidence |
|---|---|---|---|
| S01-01 | High | Reversing adjacent short R1 candidates changed the score from 0.166 to 0.500. Only the latter reached review. | Joining intervals extended the end while ignoring later skin evidence. Every qualifying member now raises the review floor. Both orders reach 0.500. Neither authorizes a cut. |
| S01-02 | High | The first aftermath disappeared when another blow occurred later in the shot. | Analysis started at the final blow. A chronological pass now restarts after each blow and stops on harmless evidence, a shot change or the existing time cap. Generated sequences verify both intervals. |
| S01-03 | High | A carried value could lower the confidence of a single-frame blow. | The carry was averaged as another observation. The signal builder excludes marked carry-only votes. Real observations of the same numeric value remain eligible. |
| S01-04 | High | Audible original sound across a cut, in a card or in a 60 ms mute escaped checking. Center-only edits could pass with no comparison. | Midpoint selection and fixed 30 ms margins dropped evidence. Each retained span and replay now has its own mapping and adaptive margins. Unsupported comparisons become uncertain. Synthetic leaks now fail. |
| S01-05 | High | A second fresh request scored 15 pictures versus 26 in the first test run. | Source reuse was disabled while output caches stayed active. Fresh picture scans and careful checks now use disposable storage. Two calls match. |
| S01-06 | High | A changed draft could be used to check a previous render. | CLI loaded the current EDL regardless of target. It now uses the latest matching snapshot unless an EDL is specified. Path identity alone cannot detect a file externally replaced in place. |
| S01-07 | Medium | Duplicate seeks dominated blur comparison time. | Nearby indices now share a bounded decode. Same long-file check result in 85.18 s versus 206.15 s. |
| S01-08 | High, open | Visual verification shares proposal errors with detection. | Optional output sampling bypasses proposals. It still shares the detailed classifier. More independent labelled evidence is required. |
| S01-09 | High, open | Coarse shapes survived at one location. Another had residual violence scores in the prior report. | Five coarse readings over threshold at three instants reproduced. Context versus inadequate masks remains unresolved. Inspect locally before changing masks. Other historical weak alerts remain disputed. |
| S01-10 | High, open | No independent semantic check for intimate sounds, target identity, dialogue meaning or story loss. | Physical comparison tests only planned suppression. Evaluate sound events with hard negatives, spatial annotations and human story review. |
| S01-11 | Medium | Automatic retries lacked progress criteria. | The CLI counts findings, problems and failing checks. It limits retries and retains unresolved evidence. Unit tests cover plateau, regression and cap. |

Synthetic coordinates and inputs are in the tests. Real timestamps, signal references and expected actions stay local. No title, media, transcript or identifying path is needed to reproduce the engine defects.
