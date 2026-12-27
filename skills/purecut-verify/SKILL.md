---
name: purecut-verify
description: Check a video edited by PureCut - playback, sync, cuts, blurs, mutes, subtitles - look and listen for anything that was missed, and write an honest report. Use after rendering, when someone asks whether a filtered film is really clean, or when an edited film still seems to contain something.
license: Apache-2.0
compatibility: Needs the purecut command and the original file. The second look uses the same local models as the analysis.
metadata:
  version: "0.1.0"
---

# Checking the result

`purecut verify "FILE"` checks the last rendered file (`-o OTHER` for a different one) against the original and writes
`report.md` and `verify.json` to the working folder. `--quick` skips decoding the whole file.

| Check | What it proves |
|---|---|
| `original_unchanged` | The source file is still the one that was analysed |
| `playable` | Every expected picture is there, tracks have the right length, the file decodes without errors |
| `cuts`, `untouched_parts` | Cuts are where they belong, unedited parts match the original, sound is in sync |
| `blurs`, `mutes` | The hidden detail and the original words are really gone |
| `subtitles` | No known profanity is left in any subtitle |
| `second_look`, `second_listening` | The detectors were run again on the edited film. For nudity, only what no blur covers counts, because blurred skin still looks like skin to the model. English and Arabic are also heard by a second, different speech model; what only that one hears makes the result `uncertain`, not `fail` |

## Reading the result

- `pass`: this check found nothing wrong. It is not a guarantee, and the report says so.
- `fail` (exit code 7): do not hand over the file. Read `problems`, fix the edit list, render again.
- `uncertain` (exit code 3): look at the listed moments in the **edited** file: `purecut frame "OUT.mp4" --at SECONDS`.
- `not_run`: something was not checked. Tell the user.

New findings are stored automatically. Then run `purecut plan "FILE"`, `purecut render "FILE" --overwrite` and
`purecut verify "FILE"` once more. If something is left after the second round, report it instead of looping.

## Your report

1. The output file, and that the original is unchanged.
2. What was edited: scenes removed or blurred, words censored, seconds removed.
3. What the second check found.
4. What is still uncertain or was not checked, with times.

Do not write "100% clean", "guaranteed" or "certified". The detectors miss things: small or dark pictures, unusual angles,
mumbled words, languages without a word list. Suggest watching the listed moments before showing the film to children.
