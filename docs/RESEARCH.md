# Research and measurements

Sources were read between 26 and 27 December 2026. The full reports with a link for every claim are in `research/`.
"Measured" means measured by us on this machine: Ryzen 7 5700U, 16 GB memory, no usable GPU, Windows 11.

## Choices

| Need | Chosen | Also examined | Why |
|---|---|---|---|
| Rendering | FFmpeg | FilmCraft, MLT, Kdenlive | Exact, everywhere available, keeps all tracks. FilmCraft's export has one sound mix and no subtitles |
| Editing by hand | FilmCraft project | Kdenlive through [kdenlive-mcp](https://github.com/SrijanCherupally/kdenlive-mcp) | FilmCraft has a real command line that our tests can drive. kdenlive-mcp needs Node.js and has no regional blur |
| Nudity, whole picture | [Marqo NSFW](https://huggingface.co/Marqo/nsfw-image-detection-384), 22 MB, Apache-2.0 | Falconsai, NudeNet | Small, fast, clear licence |
| Nudity, exact place | People from [D-FINE](https://huggingface.co/onnx-community/dfine_n_coco-ONNX), each scored alone | [NudeNet](https://github.com/notAI-tech/NudeNet) | NudeNet's package says MIT, its repository says AGPL-3.0. It is optional and asks first |
| Kissing, intimacy, gore | [CLIP](https://huggingface.co/Xenova/clip-vit-base-patch32) with example sentences | Larger vision-language models | No small open model for these exists. CLIP finds candidates, a reviewer decides |
| Speech, English and most others | [faster-whisper](https://github.com/SYSTRAN/faster-whisper), Whisper small | whisper.cpp, WhisperX, Parakeet, Canary, Cohere Transcribe | MIT, no PyTorch, tells languages apart. Parakeet and Canary have no Arabic |
| Speech, Hindi and Arabic | [OmniASR CTC 300M](https://github.com/facebookresearch/omnilingual-asr) in the [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) export, Apache-2.0 | Whisper small | Fewer errors and four to six times faster, measured below |
| Word edges | The same OmniASR file | wav2vec2, Whisper's own times | One model for English, Arabic and Hindi |
| Shots | Own detector on every frame | PySceneDetect (used by PureFrame) | Runs in the same decode as the models, no further dependency |
| Skills | [Agent Skills](https://agentskills.io/specification.md) | MCP server, plugins per provider | Read by all major agents. A command line is enough for the rest |

## Six projects examined for reuse

| Project | Licence | Taken over | Left out, and why |
|---|---|---|---|
| [PureFrame](https://github.com/xenoaitham/PureFrame) | MIT | HDR10 metadata, search in tiles for small figures, evaluation by interval, limits for brightening dark frames | Renderer (converts variable frame rates first, ours does not need to), tracker, audio classifier, NudeNet as a fixed dependency |
| [Bleeparr CLI](https://github.com/davidpeele/bleeparr_CLI) | MIT according to the README, no licence file | The idea of listening again where only the subtitle has the word. Written anew | Code, because the licence is unclear and it works on whole words without context |
| [profanity-filter](https://github.com/adeel-raza/profanity-filter) | MIT | Low voice threshold, shortening overlong words | Its default of cutting the picture together with the word; it drops other tracks |
| [Cleanarr](https://github.com/chadpriddle/cleanaar) | MIT | Nothing | A service that watches a folder and mutes words. PureCut's own steps already cover it |
| [kdenlive-mcp](https://github.com/SrijanCherupally/kdenlive-mcp) | MIT | Nothing yet. Shows that a small `.kdenlive` export is possible | Node.js, no regional blur |
| [Bowdler](https://bowdler.app/) | Closed source | Nothing | macOS only. The address bowdler.dev did not resolve |

What the word lists were compared with: [dsojevic/profanity-list](https://github.com/dsojevic/profanity-list) (MIT),
[profanity-i18n](https://github.com/aashahin/profanity-i18n) (MIT),
[LDNOOBW](https://github.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words) (CC-BY-4.0, also its Hindi list).

## Measured: the engine

These tests use generated videos in which the truth is known exactly. They show that edits land where the edit list says. They
say **nothing** about how well real content is recognised.

| Property | Result |
|---|---|
| Cut position | Exact to the frame, also with variable frame rate, open GOPs, and files with doubled or missing time stamps |
| Sound against picture after cuts | Within 5 ms |
| A muted tone in the result | Below 1% of its original level |
| Blur against picture | Same frame |
| Picture when only sound is edited | Bit for bit the original |
| Original file after every run | Unchanged checksum |

376 automatic tests pass (Windows 11, Python 3.12, FFmpeg 7.1). Seven of them drive a real FilmCraft, four need the downloaded speech and
alignment models; both kinds are skipped where these are missing. macOS and Linux have not been tried.

## Measured: speech recognition

The first 20 clips of the development part of [FLEURS](https://huggingface.co/datasets/google/fleurs) (Google, CC-BY-4.0): clear, read speech with
known text. Share of words written wrong, after folding spelling variants; time as a share of the length of the sound.

| | OmniASR | Whisper small |
|---|---|---|
| Hindi | **27%**, 0.21 | 48%, 1.19 |
| Arabic (Egypt) | **16%**, 0.21 | 20%, 0.84 |
| English | 13%, 0.21 | **6.5%**, 1.34 |

This decides who listens: OmniASR to Hindi and Arabic, Whisper to the rest. Twenty clips are few, and film sound is harder than read
speech. The numbers compare the two models; they do not promise a rate for a film.

The model that did not write the transcript listens again in the final check. OmniASR as that second ear found 6 of 8 profanities in generated
English, two real ones in Tears of Steel, and nothing false in 21 minutes of FLEURS in three languages.

## Measured: word times

Two generated English clips with 8 profanities, true times known.

| | Start of the word, error |
|---|---|
| Whisper small alone | Median about 50 ms, worst cases 150 to 200 ms, mostly too early |
| With OmniASR alignment | Median 12 to 14 ms, 95% within 45 ms, stable down to equal loudness of speech and noise |

The recogniser found all 8 words, without false hits. When it was made to miss them, aligning the subtitle text found 5 of 6.
Arabic was checked on generated voices for plausibility only: there are no labelled word edges.

## Measured: freely licensed films

| Film | Purpose | Result |
|---|---|---|
| The Kiss (1896), two versions | Must find a kiss | Found and blurred. Score 0.60 to 0.84 |
| Sintel | Should find nothing | No kissing (at most 0.11) |
| Tears of Steel, picture | Should find nothing | No kissing or intimacy applied. Gore suspected in two places, where metal and an eye are operated on; such findings are only flagged, never blurred by themselves. White credits on black were taken for nudity (0.76): text is now recognised as text |
| Tears of Steel, sound and subtitles | Four mild swear words in the subtitle file | All four found in the speech as well, with exact edges, and masked in both. No false ones |

### One real television episode

One hour, 1080p, Hindi dub, no subtitles, tagged as English. It is copyrighted and not in the repository. Nobody has compared the findings with the film by eye,
so this shows how PureCut behaves on a real file, **not** how much it finds.

| | Result |
|---|---|
| Spoken language | Recognised as Hindi in spite of the wrong tag |
| Profanity | 9 words and phrases, all in fitting sentences of the transcript. Whisper small alone had found 3 and left out whole stretches of speech |
| Picture findings | 118 decisions: 77 nudity, 19 intimate, 9 explicit, 13 gore. Together 7.1 of 61.6 minutes are blurred, two thirds of that by area only, and 2.9 minutes are muted. Everything uncertain was hidden in this run, so false alarms are included |
| Time on a laptop without a usable graphics chip | About 1 h 50 min for the hour: 47 min to look and listen, 6 to follow the areas, 20 to make the copy, about 35 to check it. A second round after new findings needs 6 min for the copy, since unchanged pieces are kept, and the check again |

The episode showed faults that no generated video had shown. All are corrected and have tests now:

- The file gives 401 groups of pictures the same time and skips 460 others, at the joints of the streaming pieces it was made from. FFmpeg then shifts
  what follows, and blurs began up to a quarter of a second off. The final check noticed it. PureCut now counts pictures in such files.
- Told that the dub was English, Whisper translated it, and profanity was gone. The language is now checked for every stretch.
- The picture models starved the speech model when both ran at the same time.
- A completely blurred picture of skin still scores 0.8 to 0.9 as nudity. The final check therefore complained about finished work and passed over
  real gaps just beside a blur. It now looks only at what no blur covers, and hides the whole picture where that is still too much.

## What this means

- Findings of kissing, intimacy and gore are suggestions. They need a reviewer.
- We have no labelled set for nudity and explicit scenes, so there is no honest recall figure for them.
- The second look at the finished film uses the same picture models. It finds mistakes in editing, not what the models cannot see.
  For English and Arabic sound a different model listens as well.
