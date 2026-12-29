# Using PureCut

## With an agent

After [installing](INSTALL.md), ask in your own words:

> Clean "D:\Films\Example.mkv" using PureCut.

> Mute the swear words in this episode, use a beep.

> نظف هذا الفيلم للعائلة

The agent runs the steps below, looks at the findings and asks you about what it cannot decide. If it is an online model, it
asks before it looks at pictures of your film.

If the agent does not pick up the skill by itself, write: "Read skills/purecut/SKILL.md and follow it", or give it the output of
`purecut route "clean this movie" --video FILE`.

## By hand

```
purecut doctor                                 is everything installed?
purecut analyze "Film.mkv"                     look and listen (one to two times the length of the film on a laptop)
purecut plan "Film.mkv"                        make the edit list under the policy
purecut story "Film.mkv"                       short English cards where a removed scene took dialogue with it
purecut packet "Film.mkv"                      contact sheets of every finding
purecut transcript "Film.mkv"                  what was said, profanity masked
purecut review "Film.mkv"                      open questions
purecut review "Film.mkv" --approve d0007 --reject d0009 --note "boxing match, no wound"
purecut render "Film.mkv" -o "Film (family).mkv"
purecut verify "Film.mkv"                      compare, look again, write the report (--fresh: also score unchanged pictures again)
purecut studio                                 compare both versions in the browser
```

Or all in one: `purecut edit "Film.mkv" --yes`. It applies every uncertain finding that has a safe edit and lists what nobody
confirmed.

An interrupted command continues where it stopped when you run it again. The original is only read.

## Choices

| You want | Option |
|---|---|
| A beep, or only silence | `plan --censor beep`, `plan --censor mute` |
| Black boxes or pixels instead of blur | `render --blur-style solid` or `pixelate` |
| A better or a smaller file | `render --crf 16`, `render --crf 23` |
| Faster encoding | `render --preset veryfast`, or a hardware encoder such as `--encoder h264_nvenc` |
| Only the sound checked | `analyze --no-vision`. The picture is then copied unchanged |
| More care with small figures | `analyze --thorough` (much slower) |
| Only one certain Whisper model | `analyze --whisper medium` or `base`, after `purecut models install whisper-medium`. Without this, OmniASR listens to Hindi and Arabic and Whisper to the rest |
| A fixed language | `analyze --language ar`. Only if detection fails: with a wrong setting profanity is missed |
| All audio tracks of a film with more than three | `analyze --audio-tracks all` |
| Working files in another place | `--workdir FOLDER` on every command |
| Finish in FilmCraft | `render --project "Film.fcproj"` |
| Skip scenes in the player instead of a new file | `export --format kodi` |

`--json` gives structured output on every command. Exit codes: 0 done, 1 error, 2 wrong usage, 3 done but something needs
review, 4 something is not installed, 5 media cannot be read, 6 invalid edit list, 7 the new file failed its check.

## Review Studio

`purecut studio` opens a page in your browser that shows the original and the edited video side by side. It runs only on this
computer: nothing is uploaded and no account is needed. Add `--workdir FOLDER` if you used that option before, `--job ID` to open a
certain film, `--port N` if port 8765 is taken, and stop it with Ctrl+C.

- **Compare**: original, filtered or both. Both stay at the same moment, also after removed scenes. `T` switches between the two.
- **Timeline**: every edit on its own track, also what the program was unsure about. Click to go there, scroll to zoom.
- **Judge**: choose an edit and say whether it is right. `L` goes to the next edit, `Shift+L` to the next one nobody has judged.
- **Report what was missed**: press `I` at the start and `O` at the end, choose what it is, draw a box if you like, save.
- **Copy feedback**: makes a complete description for a coding agent. You decide where to paste it. Reports stay in `feedback.json`
  in the working folder and can be exported as JSON or Markdown.

`?` shows all keys. If the browser cannot play a file, or its time stamps are damaged, open *Previews* and make a preview copy; the
video itself is not changed.

**Two edits of the same film**: give each its own name with `render -o`, then choose the earlier one under *Compare with*. It takes the
place of the original, and the track *Changes* shows every place that is treated differently: what the earlier copy did there and what
this one does. `L` goes to the next change. The earlier copy may come from another file of the film: PureCut lines the two up by their
scene changes. It does not offer files that run at another speed.

## Story cards

When a removed scene contained dialogue that matters, a card can say in one or two English sentences what was said. `purecut story`
writes them with small models on this computer and checks each statement against the spoken lines. A statement that is not supported
is not shown. Without these models, or where they are unsure, the scene is listed as open: write the card yourself (see
[answer-format.md](../skills/purecut-visual/references/answer-format.md)) or leave it out.

## Your own findings

Anything the detectors miss can be added. Write an answer file (format:
[answer-format.md](../skills/purecut-visual/references/answer-format.md)) and store it:

```
purecut frame "Film.mkv" --at 754.5            one picture with a grid for reading box positions
purecut annotate "Film.mkv" answer.json
purecut plan "Film.mkv"
```

Review decisions you already made are kept when `plan` runs again.

## Try it without a film

`purecut demo FOLDER` creates a small harmless test video with findings and prints the commands to run on it.
[examples/](../examples/) holds the same video with the finished result.

## Measuring

`python -m purecut.evaluate edl.json labels.json` compares an edit list with your own labels and prints recall, precision and false
alarms per hour for each rule. Format of the labels: `{"version": "1.0", "duration": 5400, "labels": [{"label": "kissing",
"start": 61.0, "end": 66.5}], "unlabelled": [[0, 30]]}`.

## Cleaning up

`purecut clean FILE` deletes temporary data and keeps the edit list and reports. `purecut clean FILE --all` deletes everything
PureCut stored for that video. The video itself is not touched.

## Additional quality checks

For an existing analysis, try `purecut analyze "Film.mkv" --sampling stagger` to score midpoints between ordinary samples.
The alternative `--sampling adaptive` targets skipped shots and paired changes, but camera motion can hide them.
Both options are experimental and available with `edit`. The default is off. For a new high-density analysis compare
`--fps 4`. More observations can produce extra false alarms. See [the sampling experiment](sessions/session-02/07_VISUAL_INTELLIGENCE.md).


Use `purecut verify "Film.mkv" -o "copy.mp4" --audit-samples 40 --json` for a separate sample of actual output frames alongside the usual checks.
The local nsfw-levels model scores these even where the first pass proposed nothing. The budget is 1 to 1000, with zero disabling the extra work.
Read sample_audit for output and source seconds, scores and uncertainty. Cards have no source picture. Sparse samples can miss short appearances.

Use `--audit-tiles 4` for four separately timed frames with four overlapping views each. Read `tile_audit` for boxes and times.
This is additional review with the same classifier. It cannot authorize an edit.

Verification uses the newest render snapshot matching the output path. New CLI snapshots check the video fingerprint
and edit-list digest. Older records only match paths. Use `--edl FILE` to specify another reference.
If you replace a file outside PureCut, check the snapshot yourself. `--fresh` bypasses source and output picture-score caches.
Center-only edits use the isolated front center channel when both layouts support it. Unknown layouts and insufficient audio remain uncertain.

`purecut edit` accepts the same sample budget. Up to three automatic corrections can follow the first render.
The planner uses stored findings and the renderer reuses unchanged chunks. The prior version is restored if a retry
fails to reduce findings or worsens a check. See `repair.selected_pass` (zero-based), pass summaries and stop reason in verify.json.
A sample-only alert never authorizes an edit. Review unresolved findings before using the result.
