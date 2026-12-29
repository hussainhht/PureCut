# Third-party notices

PureCut is licensed under Apache-2.0 (see `LICENSE`). It contains small parts adapted from other projects, uses the
libraries below, and can download the models below. Licences were checked at the source on 27 December 2026.

## Code adapted from PureFrame (MIT)

https://github.com/xenoaitham/PureFrame, commit `edb0a7d`

| In PureCut | Taken from | What |
|---|---|---|
| `src/purecut/adapters/ffmpeg/hdr.py` | `pureframe/pipeline/probe.py`, `pureframe/utils/ffmpeg.py` | Reading HDR10 metadata from the first frames, x265 formatting |
| `src/purecut/analyzers/tiling.py` | `pureframe/pipeline/detect/tiling.py` | Grid with overlap, mapping boxes back, removing duplicates |
| `src/purecut/evaluate.py` | `pureframe/eval/real_footage.py` | Interval scoring per category with a tolerance |
| `src/purecut/analyzers/vision.py` (`lift`) | `pureframe/pipeline/preprocess.py` | Limits for brightening dark frames before detection |

```
MIT License

Copyright (c) 2026 PureFrame

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Ideas without copied code

- **Bleeparr CLI** (https://github.com/davidpeele/bleeparr_CLI, README says MIT, no licence file): listening again to the
  moments where only the subtitles contain a word. Written anew in `analyzers/language.py`.
- **profanity-filter** (https://github.com/adeel-raza/profanity-filter, MIT): a low threshold for voice detection and
  shortening implausibly long words.

## Libraries (installed with pip, not part of this repository)

| Library | Licence | Needed for |
|---|---|---|
| NumPy | BSD-3-Clause | everything |
| opencv-python-headless | Apache-2.0 (OpenCV); its wheels contain FFmpeg libraries under LGPL-2.1 | tracking, masks |
| jsonschema, pysubs2 | MIT | edit list, subtitles |
| faster-whisper, CTranslate2 | MIT | speech (optional) |
| [PyAV](https://github.com/PyAV-Org/PyAV) | BSD-3-Clause wrapper | optional speech dependency. Check the actual FFmpeg libraries, their build flags, licenses and notices separately before distributing wheels or binaries. |
| ONNX Runtime | MIT | picture models and word edges (optional) |
| tokenizers | Apache-2.0 | picture models (optional) |

## Programs PureCut calls (installed by you)

- **FFmpeg**: LGPL-2.1 or later; builds with x264 or x265 are GPL. It runs as a separate program.
- **FilmCraft** `filmcraft-cli` (optional, https://github.com/storytold/filmcraft): MIT or Apache-2.0. Only its command line and project
  format are used.

## Models (downloaded by `purecut models install`, not part of this repository)

| Model | Licence | Source |
|---|---|---|
| nsfw-vit-tiny-384 | Apache-2.0 | https://huggingface.co/Marqo/nsfw-image-detection-384 (ONNX conversion: KanariKanaru) |
| nsfw-levels | MIT | https://huggingface.co/Freepik/nsfw_image_detector (ONNX conversion: doppeltilde) |
| siglip2-b16, siglip2-b16-text | Apache-2.0 | Google SigLIP 2; https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX |
| clip-vit-b32, clip-vit-b32-text | MIT | OpenAI CLIP; https://huggingface.co/Xenova/clip-vit-base-patch32 |
| dfine-nano | Apache-2.0 | https://huggingface.co/onnx-community/dfine_n_coco-ONNX |
| whisper tiny, base, small, medium | MIT | OpenAI Whisper; https://huggingface.co/Systran |
| align-omniasr | Apache-2.0 | https://github.com/facebookresearch/omnilingual-asr, export by https://github.com/k2-fsa/sherpa-onnx |
| align-wav2vec2 (optional) | Apache-2.0 | https://huggingface.co/facebook/wav2vec2-base-960h |
| llama-cpp-* (optional, a program for story cards) | MIT; the Windows build contains LLVM's libomp (Apache-2.0 with LLVM exception) | https://github.com/ggml-org/llama.cpp, release b13729 |
| story-qwen35-0.8b, story-qwen35-2b (optional) | Apache-2.0 | Alibaba Qwen 3.5; https://huggingface.co/unsloth (GGUF conversion) |
| story-nli-mdeberta (optional) | MIT | https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli |
| nudenet-320n (optional) | **AGPL-3.0** | https://github.com/notAI-tech/NudeNet. Never installed by default; asks for `--accept-license` |

## Fonts of the Review Studio (in `src/purecut/studio/web/fonts`, with their licence files)

| Font | Licence | Source |
|---|---|---|
| Archivo | OFL-1.1 | https://github.com/Omnibus-Type/Archivo |
| JetBrains Mono | OFL-1.1 | https://github.com/JetBrains/JetBrainsMono |

## Data made with the models

`src/purecut/analyzers/data/concepts.npz`, `lookalikes.npz`, `clothes.npz` and `clip-prompts.npz` hold numbers that SigLIP 2 and CLIP produced for our own descriptions
(`tools/embed_concepts.py`).
`typical-look.npy` is an average that CLIP produced for Sintel, Tears of Steel (Blender Foundation, CC BY 3.0) and The Kiss (1896,
public domain). Neither contains pictures.

## Word lists

The sources of the profanity lists are named in `src/purecut/lexicon/README.md`.
