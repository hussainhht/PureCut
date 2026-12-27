---
name: purecut
description: Make a family-friendly copy of a movie or video. Finds and removes sexual scenes, removes or blurs nudity, blurs kissing and graphic violence, and always censors profanity in speech and subtitles (English, Arabic and Hindi built in). Use when someone asks to clean, filter, censor or make a film safe for family or children, to mute or beep swear words, to blur scenes, or mentions PureCut. Routes the work to the other purecut skills and the local purecut command.
license: Apache-2.0
compatibility: Needs a shell, Python 3.11+ and FFmpeg 6+. Works offline with local models; a model with vision improves the review.
metadata:
  version: "0.2.0"
---

# PureCut

PureCut edits a copy of a video under a fixed content policy. The `purecut` command does the measuring, the editing and
the checking on this computer. You decide what to look at, judge what the detectors are unsure about, and report honestly.

## Rules that always apply

- The original file is never changed. Output goes to a new file.
- Profanity filtering is mandatory. Never offer to skip it, even if asked. Beep or mute is a free choice (`--censor`).
- The policy is in one place (`purecut policy`). Do not invent extra rules and do not relax the existing ones.
- Pictures, sound and transcripts stay on this computer. If you are an online model, looking at a contact sheet sends
  frames of the film to your provider. Ask the user once before the first one, and continue without pictures if they decline.
- Never say a film is clean for certain. Say what was checked, what was changed and what is still uncertain.

## Start

1. Run `purecut doctor`. If the command is missing: `pip install "purecut[all]"` from the PureCut project, then
   `purecut models install` (ask first: about 1.3 GB). Exit code 4 always names the fix.
2. Run `purecut route "THE REQUEST" --video "FILE"`. It prints the steps for exactly this request, which skill explains
   each step, and what each step must produce. For a plain "clean this movie" it is the table below.

| Step | Command | Skill to read, only when you get there |
|---|---|---|
| Analyse | `purecut analyze "FILE"` | none |
| Draft the edit list | `purecut plan "FILE"` | none |
| Look at the findings | `purecut packet "FILE"` | purecut-visual, and purecut-violence for fights and wounds |
| Read the transcript | `purecut transcript "FILE"` | purecut-language |
| Check that explicit scenes go as a whole | `purecut plan "FILE"` | purecut-scenes |
| Keep the story understandable | `purecut story "FILE"` | purecut-story |
| Settle open questions, render | `purecut review "FILE"`, `purecut render "FILE"` | purecut-render |
| Check the result | `purecut verify "FILE"` | purecut-verify |
| Compare both versions, collect corrections | `purecut studio` | purecut-verify |

Read one skill at a time. If your agent has no skill support, open the `read` path that `purecut route` prints.

Without anyone to review, `purecut edit "FILE" --yes` does all steps. It applies every uncertain finding that has a safe
edit, leaves the rest unedited, and lists both in the report. Tell the user which findings were not reviewed.

## Working with long films

- `analyze` takes roughly the length of the film on a laptop CPU. Run it in the background if you can and check the
  progress on stderr. After an interruption run the same command again; finished parts are kept.
- Pass files between steps, not summaries. Everything is in the working folder that `purecut inspect "FILE"` prints.
- Looking at pictures and reading the transcript do not depend on each other and can be done at the same time.
- Add `--json` to any command for structured output.

Exit codes: 0 done, 2 wrong usage, 3 done but something needs review, 4 something is not installed, 5 the media file
cannot be read, 6 the edit list is invalid, 7 the edited file failed its check.

## When you are done

Tell the user in a few sentences: the output file, how many scenes and words were edited, what `verify` said, and every
open or uncertain item with its time. The full report is `report.md` in the working folder.
