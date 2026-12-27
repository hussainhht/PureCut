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
purecut analyze "Film.mkv"                     look and listen (about as long as the film on a laptop)
purecut plan "Film.mkv"                        make the edit list under the policy
purecut packet "Film.mkv"                      contact sheets of every finding
purecut transcript "Film.mkv"                  what was said, profanity masked
purecut review "Film.mkv"                      open questions
purecut review "Film.mkv" --approve d0007 --reject d0009 --note "boxing match, no wound"
purecut render "Film.mkv" -o "Film (family).mkv"
purecut verify "Film.mkv"                      compare, look again, write the report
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
