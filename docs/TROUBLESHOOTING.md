# Troubleshooting

| Problem | What to do |
|---|---|
| `purecut` is not recognised | Activate the environment, or run `python -m purecut` |
| Exit code 4, something is missing | `purecut doctor` names the command that fixes it |
| "decision(s) are waiting for review" | `purecut review FILE`, then approve or reject. `render --allow-pending` leaves them visible |
| Analysis is slow | About real time on a laptop CPU is normal. `--whisper base` and `--fps 1` are faster and miss more. Close other programs, or limit PureCut with `PURECUT_THREADS` |
| Rendering is slow | An hour of 1080p takes about an hour on a laptop CPU. `render --preset veryfast` takes about a third of that. `--smart-copy` only encodes the changed parts |
| Not enough memory | `PURECUT_THREADS=3`, `render --jobs 1`, `--whisper base` |
| A word is still audible | Find its time, then store a `profanity` signal for it (skill purecut-language), or widen the decision with `purecut review FILE --set-range ID START END` |
| An innocent word is censored | `purecut review FILE --reject ID --note "reason"`. Clear profanity cannot be rejected. Is a name affected? Report it, so the word list can be corrected |
| Wrong language recognised | `purecut analyze FILE --language en` |
| The whole picture is blurred | The person could not be located or was lost. Add a box: `purecut frame`, then `purecut annotate` |
| The blur jumps or comes late | Add more keyframes for that finding |
| "Only n of m frames could be decoded", missing timestamps | The file is damaged. `ffmpeg -i in.mkv -c copy repaired.mkv` and try again |
| Report says "damaged timing" | The file was joined from streaming pieces and gives several pictures the same time. PureCut counts the pictures and writes even times. Nothing to do; reading is a little slower. A FilmCraft project made from such a file can be a few pictures off |
| Audio track or subtitle missing in the result | It could not be checked. The report says why. `analyze --audio-tracks all` checks every sound track |
| Subtitles inside an MP4 look plain | MP4 only holds simple subtitles. Use `-o NAME.mkv` to keep ASS styling |
| "already exists" | `--overwrite`, or another name with `-o`. The original can never be the target |
| Verify took over scores from the original | Only for pictures that are the same in both files. `purecut verify FILE --fresh` scores every picture again |
| Verify says `uncertain` | Look at the listed moments in the new file. It is not an error |
| Verify says `fail` | Do not use the file. Read the problems, correct, render again. If it stays, please report it with `verify.json` |
| FilmCraft is not found | Set `PURECUT_FILMCRAFT` to the full path of `filmcraft-cli` |

Working files are in `.purecut` beside the video. `purecut inspect FILE` prints the exact folder. Attach `edl.json`, `verify.json`
and the output of `purecut doctor --json` to a report, but look through them first: they contain file names and times of your film.
