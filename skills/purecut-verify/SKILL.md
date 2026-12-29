---
name: purecut-verify
description: Check a video edited by PureCut - playback, sync, cuts, blurs, mutes, subtitles - look and listen for anything that was missed, and write an honest report. Use after rendering, when someone asks whether a filtered film is really clean, or when an edited film still seems to contain something.
license: Apache-2.0
compatibility: Needs the purecut command and the original file. The second look uses the same local models as the analysis.
metadata:
  version: "0.2.0"
---

# Checking the result

`purecut verify "FILE"` checks the last rendered file (`-o OTHER` for a different one) against the original and writes
`report.md` and `verify.json` to the working folder. `--quick` skips decoding the whole file.
Pictures that are the same as in the original keep the scores they have there; `--fresh` scores all of them again and takes much longer.

| Check | What it proves |
|---|---|
| `original_unchanged` | The source file is still the one that was analysed |
| `playable` | Every expected picture is there, tracks have the right length, the file decodes without errors |
| `cuts`, `untouched_parts` | Cuts are where they belong, unedited parts match the original, sound is in sync |
| `blurs`, `mutes` | Samples of the masked area lose fine detail and coarse shapes. Muted audio is checked against the source |
| `subtitles` | No known profanity is left in any subtitle |
| `second_look`, `second_listening` | The detectors were run again on the edited film. For nudity, only what no blur covers counts, because blurred skin still looks like skin to the model. Explicit scenes that are still in the copy are reported as a whole. English and Arabic are also heard by a second, different speech model; what only that one hears makes the result `uncertain`, not `fail` |

Add `--audit-samples 40` for optional output sampling independent of earlier proposals.
Report sample_audit uncertainty with output times. This uses the detailed nudity classifier and does not assess non-verbal audio.
For small background regions, `--audit-tiles 4` checks four overlapping crops on each of four independently chosen frames.
Report tile_audit observations as review cues. The same classifier can repeat mistakes.
The CLI selects the latest matching render snapshot by path and checks the media fingerprint and edit-list digest when recorded.
If an automatic repair was reverted, report the selected pass and its remaining issues. Use `--edl FILE` for an explicit reference.

## Reading the result

- `pass`: this check found nothing wrong. It is not a guarantee, and the report says so.
- `fail` (exit code 7): do not hand over the file. Read `problems`, fix the edit list, render again.
- `uncertain` (exit code 3): look at the listed moments in the **edited** file: `purecut frame "OUT.mp4" --at SECONDS`.
- `not_run`: something was not checked. Tell the user.

Check the render ID when applying feedback. The saved `renders/rNNN.edl.json` records the decisions used in that copy.
Planning again can change the meaning of a decision ID. Match the source fingerprint, original range and decision
before changing a separate draft. A below-threshold candidate may never have changed playback.

The blur check samples each surviving range, including its edges. It flags uncovered intervals and reports
recognisable violence or intimacy detected through an existing mask. A low detail score alone cannot establish safety.

New findings are stored automatically. Then run `purecut plan "FILE"`, `purecut render "FILE" --overwrite` and
`purecut verify "FILE"` once more. If something is left after the second round, report it instead of looping.

## Compare and correct

`purecut studio` opens a page on this computer with the original and the copy side by side, in step also after cuts. A person can
judge every edit there, mark what was missed, and copy the report as a prompt. Reports are stored in `feedback.json` in the
working folder and are never sent anywhere. When you get such a prompt: find out why the detection failed and improve the general
rule. Do not write the film or the time into the program.

If the user wants to compare with an earlier copy, render to a new name instead of `--overwrite`.

## Your report

1. The output file, and that the original is unchanged.
2. What was edited: scenes removed or blurred, words censored, seconds removed.
3. What the second check found.
4. What is still uncertain or was not checked, with times.

Do not write "100% clean", "guaranteed" or "certified". The detectors miss things: small or dark pictures, unusual angles,
mumbled words, languages without a word list. Suggest watching the listed moments before showing the film to children.
