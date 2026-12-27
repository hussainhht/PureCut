---
name: purecut-render
description: Settle open decisions in a PureCut edit list and create the edited video with FFmpeg, or a FilmCraft project for manual finishing. Use when decisions need approval, rejection or new times, when the clean copy should be made, when quality, speed, encoder or blur style matter, or when a render was interrupted or failed.
license: Apache-2.0
compatibility: Needs the purecut command and FFmpeg 6 or newer with libx264 and libass. FilmCraft 0.21 or newer is optional.
metadata:
  version: "0.2.0"
---

# Deciding and rendering

The edit list (`edl.json` in the working folder) is the only thing the renderer follows. Change it with the commands below,
not by hand.

## Open decisions

`purecut review "FILE"` lists what is open and why. Exit code 3 means something is.

| Status | Meaning |
|---|---|
| `approved` | Will be applied |
| `provisional` | Will be applied, but nobody confirmed it |
| `pending` | Will **not** be applied until it is approved |
| `rejected` | Dismissed, with a reason |

- `--approve ID` (or `all`), `--reject ID --note "why"`, `--set-range ID START END` (seconds or h:mm:ss.s).
- Look or listen before you decide: `purecut frame "FILE" --at SECONDS`, `purecut transcript "FILE"`.
- For another area or label, store a finding (see the purecut-visual skill) and run `plan` again. Your decisions are kept.
- Cannot tell? Leave it open and ask the user. Do not reject to get rid of a question.

## Rendering

`purecut render "FILE" -o "OUT.mp4"`. Without `-o` it writes `NAME.purecut.mp4` (or `.mkv`) next to the original.

- It stops when findings are pending. `--allow-pending` renders anyway and leaves them visible: only with the user's consent.
- If only sound is edited, the picture is copied unchanged and it takes a minute. Otherwise expect a full encode.
- `--crf 16` better, `--crf 22` smaller; `--preset fast` quicker. `--encoder h264_nvenc`, `h264_qsv`, `h264_amf` or
  `hevc_videotoolbox` use the graphics chip. `--jobs 2` if there is enough memory.
- `--blur-style solid` hides completely, `pixelate` and `blur` are softer to watch.
- An interrupted render continues when you run the same command again. An existing output needs `--overwrite`.

## Finishing by hand

`purecut render "FILE" --project "NAME.fcproj"` writes a FilmCraft project with every cut, blur, mute and a marker for each
decision. It needs `filmcraft-cli` (set `PURECUT_FILMCRAFT` to its path). The notes it prints say what FilmCraft cannot
carry over. For the finished film the normal render is the reference; `purecut verify` can also check a file exported there.

`purecut export "FILE" --format kodi` or `mcf` writes the edits for players that skip scenes in the untouched original.

Next: the purecut-verify skill.
