# Example

A harmless generated video: a checked disc crosses a background of colored tiles while tones play. The findings in `demo.signals.json`
are made up. They stand for a person to blur, a word to silence and a scene to remove. The barcode in the corner holds the
frame number, which is how the tests prove that the right frames were kept.

| File in `demo/` | |
|---|---|
| `demo.mp4`, `demo.en.srt` | The input |
| `demo.signals.json` | Findings, as a detector or an agent would write them |
| `edl.json` | The edit list the planner made from them |
| `contact-sheet.jpg` | What a reviewer gets to see |
| `demo.purecut.mp4`, `demo.purecut.en.srt` | The result: the disc is blurred, one word is silenced and masked, the last scene is replaced by a card |
| `report.md`, `verify.json` | The check of the result |

Made with these commands (run them on a copy, or add `--overwrite` to `render`):

```
purecut demo demo
purecut analyze demo/demo.mp4 --no-vision --no-speech
purecut plan demo/demo.mp4 --signals demo/demo.signals.json
purecut review demo/demo.mp4 --approve all
purecut render demo/demo.mp4
purecut verify demo/demo.mp4 --no-vision --no-speech
```

The result says `not_run` because no AI model looked at it a second time: there is nothing real to detect in it.
