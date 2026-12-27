# Installing PureCut

Needs Python 3.11 or newer, FFmpeg 6 or newer, and about 1.3 GB of disk space for the models. No GPU is needed.

## 1. FFmpeg

| System | Command |
|---|---|
| Windows | `winget install Gyan.FFmpeg` |
| macOS | `brew install ffmpeg` |
| Debian, Ubuntu | `sudo apt install ffmpeg` |

The build must contain `libx264` and `libass`. Builds without them work for sound-only edits. FFmpeg somewhere else? Set
`PURECUT_FFMPEG` and `PURECUT_FFPROBE`.

## 2. PureCut

From a copy of this repository:

```
python -m venv .venv
.venv\Scripts\activate          (macOS and Linux: source .venv/bin/activate)
pip install ".[all]"
```

`pip install .` alone installs the editing engine without AI models. Then an agent or a person provides the findings.
To have `purecut` available in every folder, use `pipx install ".[all]"` or `uv tool install ".[all]"`.

## 3. Models

```
purecut models                  what exists, size and licence
purecut models install          the default set
purecut doctor                  checks everything and names the fix for what is missing
```

Models are stored in `%LOCALAPPDATA%\purecut` (Windows), `~/Library/Caches/purecut` (macOS) or `~/.cache/purecut` (Linux).
Set `PURECUT_HOME` for another place. Every download is checked against a stored checksum. After that PureCut works offline.

Optional: story cards for removed scenes need three more files, together about 0.9 GB:
`purecut models install llama-cpp-win-x64 story-qwen35-0.8b story-nli-mdeberta` (macOS: `llama-cpp-macos-arm64`, Linux:
`llama-cpp-linux-x64`). `story-qwen35-2b` (1.2 GB) writes better and is used automatically when it is installed.

Optional: `purecut models install nudenet-320n --accept-license` adds tighter boxes for nudity. It is licensed under AGPL-3.0,
which is why it is not a default.

## 4. Your agent

```
purecut skills install          into .agents/skills and .claude/skills of this folder
purecut skills install --user   for all your projects
```

See [COMPATIBILITY.md](COMPATIBILITY.md) for the folder each agent reads.

## 5. FilmCraft (optional)

For finishing by hand. Download version 0.21 or newer from https://github.com/storytold/filmcraft and set
`PURECUT_FILMCRAFT` to the path of `filmcraft-cli`.

## Settings

| Variable | Meaning |
|---|---|
| `PURECUT_FFMPEG`, `PURECUT_FFPROBE` | Path of the programs |
| `PURECUT_HOME` | Folder for models |
| `PURECUT_THREADS` | How many threads PureCut works with. Default: all logical processors but two for pictures, about half of them for speech |
| `PURECUT_ORT_PROVIDERS` | ONNX Runtime providers, for example `CUDAExecutionProvider`. Default: the best one available |
| `PURECUT_FILMCRAFT` | Path of `filmcraft-cli` |
