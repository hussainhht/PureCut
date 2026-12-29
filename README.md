# PureCut

PureCut makes a family-friendly copy of a film or video. It finds sexual scenes, nudity, kissing, graphic gore and
profanity, removes or hides only what is necessary, and checks the result. The original file is never changed.

It is an **Agent Skill** plus a **local engine**: tell your AI agent "Clean this movie using PureCut", or use the `purecut` command
yourself. It works with Claude Code, OpenAI Codex, OpenCode, Gemini CLI and any other agent that can run a command. The
models run on your own computer, there is nothing to pay for and the engine uploads nothing. Only if you let your agent look at
pictures itself, its provider sees them; the skill asks you first.

> Automated filtering can miss content. PureCut reports what was checked, what was changed and what is uncertain; it never
> certifies a video as completely clean.

## Quick start

```
winget install Gyan.FFmpeg              (macOS: brew install ffmpeg, Linux: apt install ffmpeg)
python -m venv .venv && .venv\Scripts\activate
pip install ".[all]"
purecut models install                  about 1.3 GB, once
purecut skills install --user           for your agents
purecut doctor
```

Then ask your agent to clean a video, or run:

```
purecut edit "Film.mkv"
```

It stops when something needs your decision. `purecut edit "Film.mkv" --yes` goes on and lists the open points in its report.

`purecut studio` then shows the original and the copy side by side in your browser. You can judge every edit, mark what was missed and
copy the result as a task for your agent. It runs only on your computer.

## What it does

| Content | Edit |
|---|---|
| Explicit sexual scenes | The whole scene is cut at shot changes. If important dialogue is lost, a short English card says what was said |
| Kissing, intimate moments | Blurred, intimate sound muted, other dialogue kept |
| Nudity | Blur that follows the person while someone speaks. A nude shot without dialogue is removed |
| Sensitive posters, screens, background | Only that area is blurred |
| Graphic violence | Wounds and what is left of them are blurred. Fights and light blood stay |
| Profanity in English, Arabic (with dialects) and Hindi | Always muted or beeped, word by word, and masked in subtitles |

The full rules are in the [content policy](src/purecut/policies/POLICY.md).

## How well does it work?

PureCut checks cut positions, sampled mask strength, muted audio and sync against the source.
More than 300 automatic tests check this on generated videos.

Available recognition measurements are limited.

| | Measured |
|---|---|
| Kissing | Found in both versions of The Kiss (1896) |
| Harmless films | Nothing wrong found in Sintel and Tears of Steel. The second one first had eight false alarms for gore and was then used to correct them, so expect some in other films |
| Clear English, Arabic and Hindi speech | 6.5%, 16% and 27% of the words are written wrong, so a swear word can be missed |
| Nudity and explicit scenes | Not measured. The models reported many moments in one real episode; nobody has checked yet how many were right or what was missed |

Review the result before watching with family or friends. A reviewer, your agent or you, makes it clearly better: the picture models only
suggest, they do not understand a scene.

[RESEARCH.md](docs/RESEARCH.md) has all measurements, including the errors.

## Documentation

- [Install](docs/INSTALL.md), [use](docs/USAGE.md), [solve problems](docs/TROUBLESHOOTING.md)
- [Which agents, systems and files work](docs/COMPATIBILITY.md)
- [Architecture](docs/ARCHITECTURE.md), [research and measurements](docs/RESEARCH.md), [roadmap](docs/ROADMAP.md)
- [Session 01 quality report](docs/sessions/session-01/SESSION_REPORT.md)
- [Example with input and result](examples/README.md)
- [Notes for agents and contributors](AGENTS.md)

## Use it responsibly

Edit only videos you are allowed to edit, for private viewing unless you hold the rights. PureCut does not remove copy protection.

## Licence

[Apache-2.0](LICENSE). Parts adapted from other projects, libraries and models are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
