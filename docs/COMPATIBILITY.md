# Compatibility

## Agents

PureCut's skills follow the open Agent Skills format (https://agentskills.io/specification.md) and use only its standard fields.

| Agent | Folder it reads | `purecut skills install` | Status on 27 December 2026 |
|---|---|---|---|
| Claude Code | `.claude/skills`, `~/.claude/skills` | yes | Claude Code 2.1.358 lists all five skills here. PureCut was developed with it |
| OpenAI Codex | `.agents/skills`, `~/.agents/skills` | yes | Codex CLI 0.180.0 lists all five skills here |
| OpenCode | `.opencode/skills`, `.claude/skills`, `.agents/skills` | yes | OpenCode 2.6.7 lists all five skills here |
| Gemini CLI | `.gemini/skills`, `.agents/skills` | yes | Folder and format checked against its documentation and source. Not run here |
| Cursor, GitHub Copilot | `.agents/skills` | yes | Folder checked against the documentation. Not run here |
| Any agent that can run a command | reads `AGENTS.md`, or `purecut route` | not needed | Works through the command line |
| Chat without a shell | no | no | Can judge contact sheets and transcripts that you upload, and return `answer.json`. You run the commands |

An agent without vision can do everything except judging pictures. The findings then stay marked as unconfirmed.

Sources: [Claude Code](https://code.claude.com/docs/en/skills.md), [Codex](https://developers.openai.com/codex/skills.md),
[Gemini CLI](https://raw.githubusercontent.com/google-gemini/gemini-cli/main/docs/cli/skills.md), [OpenCode](https://opencode.ai/docs/skills/),
[Cursor](https://cursor.com/docs/context/skills), [Copilot](https://docs.github.com/en/copilot/concepts/agents/about-agent-skills).

## Systems

| System | Status |
|---|---|
| Windows 11, Python 3.12, FFmpeg 7.1.1 | Developed and tested here |
| macOS, Linux | No system-specific code outside the folder for models. Not tested |
| GPU | Used when ONNX Runtime finds one, or with `--encoder` for a hardware encoder. Not tested, no such GPU here |

## Files

| | Works | Limits |
|---|---|---|
| Containers | MP4, MOV, MKV, WebM, AVI, TS as input. MP4, MOV, MKV as output | |
| Video | Everything FFmpeg decodes: 8 and 10 bit, variable frame rate, rotation, interlaced | Dolby Vision and HDR10+ dynamic data are lost when the picture is encoded. HDR10 static data is kept |
| Sound | All tracks that were checked, mono to 7.1. The format is kept if FFmpeg can write it | Atmos and DTS:X objects are lost in edited tracks |
| Subtitles | SRT, ASS, WebVTT, mov_text, embedded or beside the video, UTF-8 and older Arabic encodings | Subtitles stored as pictures (PGS, VobSub) are left out |
| Encrypted discs and streams | no | PureCut does not remove copy protection |

## Editors and players

| | Status |
|---|---|
| FilmCraft 0.21 | Project export tested with the real `filmcraft-cli`: cuts, blurs, mutes and markers. See the limits below |
| Kodi, MPlayer, mpv | `purecut export --format kodi`: cuts and mutes. No blur in this format |
| MCF players | `purecut export --format mcf` |
| Kdenlive | Not included. See [ROADMAP.md](ROADMAP.md) |

FilmCraft is an editing and finishing option, not the default renderer. Its limits, as found in tests with version 0.21.1:
the export has one mixed sound track and no subtitles, works in Rec. 709 (no HDR), uses a constant frame rate, and mutes without
room noise. PureCut writes these notes for each project. That is why FFmpeg makes the finished film.
