# Architecture

PureCut has two halves. The **skills** tell an agent what to do and when. The **engine** measures, edits and checks on this
computer. They meet only at the `purecut` command and at JSON files, so either half can be replaced.

```mermaid
flowchart TD
    U["User: clean this movie"] --> A["Any agent<br/>Claude Code, Codex, Gemini CLI, OpenCode, a script, a person"]
    A --> R["Skill purecut (router)<br/>or: purecut route"]
    R -.->|"loaded only when needed"| S["purecut-visual, purecut-language,<br/>purecut-render, purecut-verify"]
    R --> CLI["purecut command"]

    subgraph Engine["Engine on this computer"]
        CLI --> AN["Analyse<br/>shots, picture models, speech, subtitles"]
        AN --> SIG["signals/*.json<br/>what, when, where, how sure"]
        SIG --> PL["Planner"]
        POL["Content policy<br/>purecut-policy-v1.json"] --> PL
        PL --> EDL["edl.json<br/>validated edit list"]
        EDL --> RES["Resolver<br/>frames, tracks, words, subtitles"]
        RES --> FF["FFmpeg renderer"]
        RES --> FC["FilmCraft project (optional)"]
        FF --> OUT["New video"]
        OUT --> V["Verify<br/>structure, pixels, sound, second look"]
        V -->|"new findings"| SIG
    end

    A -->|"looks at contact sheets, reads the transcript"| SIG
    A -->|"approve, reject, move"| EDL
    O["Original video"] -->|"read only"| AN
    O -->|"read only"| FF
```

## The stages

| # | Stage | Code | Result in the working folder |
|---|---|---|---|
| 1-3 | Open, read exact frame times, fingerprint | `core/media.py`, `core/workspace.py` | `cache/` |
| 4 | Shots from every frame, model scores from two frames per second | `analyzers/scan.py` | `scan/`, `shots.json` |
| 5 | A closer look at every suspicious range, with boxes | `analyzers/visual.py`, `tiling.py` | `signals/visual.json` |
| 6 | Speech to words with times | `analyzers/speech.py` | `analysis.json`, `transcript.txt` |
| 7 | Profanity in speech and subtitles, exact word edges, listening again | `analyzers/language.py`, `align.py`, `core/lexicon.py` | `signals/language.json` |
| 8 | Findings of an agent or person | `packet.py`, `annotate` | `review/`, `signals/*.json` |
| 9-10 | Policy decisions, conflicts, story budget | `core/planner.py`, `core/policy.py` | `edl.json` |
| 11 | Review: approve, reject, move | `core/edl.py` | `edl.json` |
| 12 | Tracking, exact frames, audio and subtitle edits | `core/resolve.py`, `editors/` | `cache/` |
| 13-14 | Render in pieces, join, check the file, publish | `adapters/ffmpeg/render.py` | `chunks/`, `render.json` |
| 15-16 | Compare with the original, detect again | `verify.py` | `verify.json` |
| 17 | Report | `report.py` | `report.md` |

## Decisions that shape the code

- **Signals, policy and edits are separate.** A detector never edits. It writes a label, a range, a score and, if it can, boxes.
  Only the planner knows the policy. That is what makes models and agents interchangeable, and it keeps a wrong model from
  cutting a film: labels that a general picture model guesses are capped below the threshold for acting alone.
- **The edit list is a contract.** It has a JSON schema and more checks in code, and it can be written by hand or by another program.
  The renderer needs nothing else and no AI.
- **One clock.** Every time is in seconds since the start of the container. The real presentation time of every frame is read
  once. Nothing is calculated from an average frame rate, so variable frame rates, late streams and open GOPs stay in sync.
- **Errors hide more, not less.** A lost track becomes a full-frame blur. An unchecked audio track is left out. A word whose
  position is only estimated is silenced over a wider range and flagged. A failed render never replaces an existing file.
- **Everything is resumable.** Results are stored under a key made of the file's fingerprint, the parameters and a version number. A
  film is analysed in pieces of four minutes, and memory use does not grow with its length.
- **No server.** A command line with JSON output works in every agent that can run a command. An MCP server would add a
  process to install and keep running, without adding a function, so version 1 has none.

## Rendering

If only sound is edited, the video stream is copied bit for bit. Otherwise the film is encoded piece by piece: plain
pieces go straight through FFmpeg, blurred pieces get a mask picture for every frame. With `--smart-copy` untouched pieces are
copied when they begin at a clean keyframe and the encoder can match the source. Sound is edited on decoded samples, one
continuous stream per track. Muted words are filled with quiet noise shaped like the scene, not with digital silence.
On surround tracks the center channel is treated alone when that is enough.

## Parts you can replace

| Part | Interface | Included |
|---|---|---|
| Picture model | an object with `id` and `scores(frames)`; functions for people and exposed parts (`analyzers/vision.py: Suite`) | Marqo NSFW, CLIP, D-FINE, optional NudeNet |
| Speech model | `Transcriber` (`analyzers/speech.py`, `analyzers/ctc.py`) | faster-whisper, OmniASR. `Ears` picks one by the spoken language |
| Word edges | `Aligner` (`analyzers/align.py`) | OmniASR, wav2vec2 |
| Reviewer | `answer.json` (`schemas/signals.schema.json`) | any agent, any person |
| Editor | `RenderPlan` (`core/resolve.py`) | FFmpeg, FilmCraft project |
| Player lists | `adapters/interchange` | Kodi EDL, MCF |
| Policy | `purecut-policy-v1.json` | version 1.0.0 |

## Skill router

`skills/registry.json` describes each skill: purpose, source, version, licence, dependencies, inputs, outputs and compatibility,
and the steps with their order, the check for each result and the fallback. The router skill is the short prose form of it.
`purecut route "REQUEST"` gives the same answer as data for agents without skill support. An agent reads one skill when its step
begins, so a normal run loads the router and four pages of instructions, never the documentation. Skills of other people can
be added to the registry; PureCut names them only if they are installed and never downloads or runs them by itself.
