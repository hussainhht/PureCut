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
- **No server for agents.** A command line with JSON output works in every agent that can run a command. An MCP server would add a
  process to install and keep running, without adding a function, so there is none. The Review Studio is for people; it listens on
  this computer only and runs while you use it.

## Finding things in pictures

1. **First pass**: two pictures a second go through three fast models. Each model's results have their own file, so a new model does
   not repeat the work of the others. A miniature of every picture is kept too, for the final check.
2. **Close look**: only where something is suspicious. Five pictures a second, every person alone, tiles to locate wounds, and a slower
   nudity model with four levels.
3. **Judgement** (`analyzers/evidence.py`): the only place with thresholds. No model decides alone.
   - *Gore* needs two models that agree. A killing blow, where no wound can be seen yet, also needs a weapon or a fight in the picture:
     a razor at a neck fits "beheading" as well. Where a wound was found, the second model is asked again about the clearest pictures and
     about that place alone, now with harmless look-alikes to choose from: an implant, a red lamp, a roast. If one of them clearly fits
     better, the finding is taken back and kept as a weak one. A blow is never taken back this way.
   - *Nudity* is proposed by the fast model and settled by the slow one. Both fast models together can overrule a no, but only to hide,
     never to cut.
   - *See-through clothes* are nudity too, but the nudity models see a dressed person. So where a whole picture hints at a thin dress,
     everybody in it is asked about alone. Once such a dress is clear, its whole scene is searched, up to a minute away and at least three
     shots to each side: there the same person is recognised by their looks, also where they are turned away or far off and the dress alone
     would score below the limit. That limit does not change anywhere else. Everybody is followed on their own, by place and looks, from the
     first to the last picture they are in. The finding is always uncertain: the person is hidden from head to foot and flagged, the rest
     of the picture stays, and nothing is cut.
   - *What a blow leaves behind* stays hidden after the blow itself, until the picture turns harmless, for 1.5 seconds at most.
   - *Men without a shirt* are not nudity. The nudity models do not know that, so the people of the whole scene are compared one by one
     with "a shirtless man" and "a naked woman". One clearly naked person in a spot keeps its verdict. In a crowd, where nobody is
     large enough for that, "naked" may lead by less if it fits exceptionally well; the place is then hidden, never cut.
   - *The act*: the picture has to fit "a couple having sex" better than "a naked woman", and it has to fit at all: where no description
     fits, one of them is still the best. A bath is nudity, not a sex scene, and keeps its dialogue. Two people who talk in bed are a
     question for the owner and stay as they are until it is answered.
4. **Scenes** (`analyzers/scenes.py`, `explicit.py`): shots that look alike and alternate belong to one scene. Shots of one scene that show
   the act support each other, nudity close to them belongs to it, and the whole sequence becomes one finding. A single such shot, also one
   that is only half convincing, is hidden and asked about, and says nothing about the shots around it.

The planner then applies the policy. The final check (`verify.py`) repeats 1, 3 and 4 on the finished file. It does not score the same
picture twice: where a frame of the copy comes from a frame of the source that was scored, lies outside every blur, and its miniature is
the same, the stored score counts. Everything else is scored anew, and `verify --fresh` recomputes picture scores in a temporary workspace. The optional `--audit-samples N` uses a separate schedule across the actual output, bypassing proposal selection and score caches. It shares the careful classifier and can only flag uncertainty.

### Speed

- A picture is given to a model alone, by one thread, and many pictures are worked on side by side (`analyzers/onnx.py: together`). That
  is twice as fast as many threads on one picture. It is also more exact: 8-bit models scale their numbers to the whole call, so
  with several pictures in one call each would change the result of the others.
- While speech is recognised the picture models leave half of the computer to it, and take it back when it is done.
- Long commands run below normal priority and keep the computer from falling asleep.
- Whatever makes a model see less was measured first and not taken over: see "Speed" in [RESEARCH.md](RESEARCH.md).

## Review Studio

`studio/server.py` serves a page without a build step or framework, streams the videos in ranges, and stores reports next to the edit
list. Every render is kept with its edit list and a **time map** made from the renderer's own plan (`core/jobs.py`): which part of the
source, or which card, is on screen when. Playback, markers, reports and prompts all use this one map.
`studio/compare.py` puts another copy of the film on the same clock and lists what the two edit lists treat differently.

## Rendering

If only sound is edited, the video stream is copied bit for bit. Otherwise the film is encoded piece by piece: plain
pieces go straight through FFmpeg, blurred pieces get a mask picture for every frame. With `--smart-copy` untouched pieces are
copied when they begin at a clean keyframe and the encoder can match the source. Sound is edited on decoded samples, one
continuous stream per track. Muted words are filled with quiet noise shaped like the scene, not with digital silence.
On surround tracks the center channel is treated alone when that is enough.

## Parts you can replace

| Part | Interface | Included |
|---|---|---|
| Picture model | an object with `id` and `scores(frames)`; functions for people and exposed parts (`analyzers/vision.py: Suite`) | Marqo NSFW, CLIP, SigLIP 2, Freepik levels, D-FINE, optional NudeNet |
| Speech model | `Transcriber` (`analyzers/speech.py`, `analyzers/ctc.py`) | faster-whisper, OmniASR. `Ears` picks one by the spoken language |
| Word edges | `Aligner` (`analyzers/align.py`) | OmniASR, wav2vec2 |
| Reviewer | `answer.json` (`schemas/signals.schema.json`) | any agent, any person |
| Editor | `RenderPlan` (`core/resolve.py`) | FFmpeg, FilmCraft project |
| Player lists | `adapters/interchange` | Kodi EDL, MCF |
| Policy | `purecut-policy-v1.json` | version 1.2.0 |

## Skill router

`skills/registry.json` describes each skill: purpose, source, version, licence, dependencies, inputs, outputs and compatibility,
and the steps with their order, the check for each result and the fallback. The router skill is the short prose form of it.
`purecut route "REQUEST"` gives the same answer as data for agents without skill support. An agent reads one skill when its step
begins, so a normal run loads the router and four pages of instructions, never the documentation. Skills of other people can
be added to the registry; PureCut names them only if they are installed and never downloads or runs them by itself.
