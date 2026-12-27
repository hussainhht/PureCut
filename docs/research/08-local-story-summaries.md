# Local Story-Preservation Text Cards: Translation, Small-LLM Summarisation, Faithfulness, Fallbacks & Film Typography

**Target Environment:** Windows 11 · Python 3.12 · CPU-only (AMD Ryzen 7 5700U, 8C/16T Zen 2 AVX2, 16 GB RAM, no usable GPU) · Existing dependencies: `onnxruntime`, `faster-whisper` (`ctranslate2`), `tokenizers`, `numpy`, `pysubs2`, `jsonschema`, FFmpeg (no PyTorch) · Permissive licences only (Apache-2.0 / MIT / CC-BY-4.0) · Single-file downloads targeted at ≤1.2 GB (larger sizes flagged explicitly for owner approval).  
**Verification Date:** 27 December 2026. Every cited URL was opened directly via HTTP/API; claims without a directly opened primary source are explicitly marked *unverified*.

---

## Context in PureCut

- `src/purecut/core/planner.py` (`_story`) collects up to 40 dialogue cues overlapping a `remove_segment` (R1 explicit scene) cut (`overlap > 0.2 s`), masks profanity via `ctx.mask(text)[:240]`, and attaches `decision["story"]`. If a `story_card` is supplied, `_story` enforces `grounded_in` (non-empty supporting cue IDs) and `max_words` (`45` in `src/purecut/policies/purecut-policy-v1.json`) and sets `card_seconds` (`5.0` s). If dialogue is lost and no card is present, it sets `requires_review = True`.
- `src/purecut/analyzers/speech.py` + `ctc.py` transcribe English with `faster-whisper` (`whisper-small`, **6.5% WER** measured on 20 FLEURS clips) and Arabic/Hindi with `OmniASR CTC 300M` int8 ONNX (**16% WER** Egyptian Arabic, **27% WER** Hindi on FLEURS; `docs/RESEARCH.md`). OmniASR emits character-level CTC text without punctuation or translation.
- `src/purecut/editors/subtitles.py` (`card_ass`) renders full-screen black cards via FFmpeg `libass` (`Arial` / `Segoe UI`, `size = max(18, round(height * 0.05))`, `margin = round(width * 0.12)`, `#E8E8E8` on `#000000`, `fade = min(400, round(seconds * 150))` ms).

---

## 1. Local Translation into English (Hindi & Arabic Dialects)

### 1.1 Candidate Comparison

| Model | Licence (Model Card / Repo) | Gated / Downloadable Directly? | CT2 or ONNX Ready & Exact Size | FLORES / Published Quality (`hi→en`, `ar→en`) | Verdict |
|---|---|---|---|---|---|
| **OPUS-MT** `opus-mt-hi-en` / `opus-mt-ar-en` ([hi-en card](https://huggingface.co/Helsinki-NLP/opus-mt-hi-en), [ar-en card](https://huggingface.co/Helsinki-NLP/opus-mt-ar-en), [OPUS-MT-train](https://github.com/Helsinki-NLP/OPUS-MT-train)) | **Apache-2.0** (HF cards) / **MIT** (GitHub repo) | Ungated | ONNX int8 ([Xenova/opus-mt-hi-en](https://huggingface.co/Xenova/opus-mt-hi-en)): enc **50.7 MB** + dec_merged **58.0 MB** = **108.7 MB**; ([Xenova/opus-mt-ar-en](https://huggingface.co/Xenova/opus-mt-ar-en)): enc **51.6 MB** + dec_merged **58.9 MB** = **110.5 MB**. MarianMT natively supported in CT2 ([CT2 docs](https://raw.githubusercontent.com/OpenNMT/CTranslate2/master/docs/guides/transformers.md)). | `hi-en` card: `newstest2014` **13.6 BLEU** (`0.409` chrF), `Tatoeba` **40.4 BLEU**. `ar-en` card: `Tatoeba` **49.4 BLEU** (`0.661` chrF). FLORES-200 BLEU/COMET *unverified*. | Tiny & permissive, but 2019-era `hi-en` is weak on open-domain/noisy Hindi; `ar-en` is MSA-heavy. |
| **OPUS-MT `tc-big`** `opus-mt-tc-big-ar-en` ([card](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-ar-en)) *(Note: `opus-mt-tc-big-hi-en` does not exist — HTTP 401; `opus-mt-inc-en` exists, Apache-2.0, 305.5 MB FP32)* | **CC-BY-4.0** (`tc-big-ar-en` card) / **MIT** (repo) | Ungated | CT2 ([ai-path/opus-mt-tc-big-ar-en-ct2](https://huggingface.co/ai-path/opus-mt-tc-big-ar-en-ct2)): `model.bin` **480.1 MB** (CC-BY-4.0). No `tc-big` Hindi pair. | `ar-en` card: `flores101-devtest` **42.6 BLEU**, `tatoeba` **47.3 BLEU**, `tico19` **44.4 BLEU**. COMET *unverified*. | Strong permissive `ar→en` NMT (480 MB CT2), but no `hi→en` counterpart and MSA-oriented. |
| **IndicTrans2** `indic-en-dist-200M` & `1B` ([GitHub](https://github.com/AI4Bharat/IndicTrans2), [LICENSE](https://raw.githubusercontent.com/AI4Bharat/IndicTrans2/main/LICENSE), [HF 200M](https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M), [arXiv:2305.16307](https://arxiv.org/abs/2305.16307)) | **MIT** (both HF card & GitHub `LICENSE`) | **HF repo is `gated=auto`** (blocks anonymous `urllib`); Fairseq tar.gz on [BPCC dataset](https://huggingface.co/datasets/ai4bharat/BPCC/resolve/main/additional/indic-en-dist.tar.gz) & community ONNX ungated. | Official CT2 conversion via `fairseq-ct2-converter` ([README](https://raw.githubusercontent.com/AI4Bharat/IndicTrans2/main/README.md)); community ONNX int8 ([hari31416/indictrans2-indic-en-dist-200M-ONNX-int8](https://huggingface.co/hari31416/indictrans2-indic-en-dist-200M-ONNX-int8), MIT): enc **120.1 MB** + dec **110.1 MB** + tok **27.8 MB** ≈ **263 MB**. | Paper ([arXiv:2305.16307](https://arxiv.org/pdf/2305.16307)): FLORES-200 Indic-En 22-lang avg **57.7–58.1 chrF++**; `IN22-Conv` Indic-En **52.2–53.5 chrF++**. Exact per-language `hin_Deva` BLEU/COMET for `dist-200M` *unverified* (PDF tables not machine-extracted). | Best permissive **Hindi-only** NMT; requires Indic script pre-processing (`IndicTransToolkit`) and does not cover Arabic. |
| **NLLB-200 distilled** `600M` / `1.3B` ([600M card](https://huggingface.co/facebook/nllb-200-distilled-600M), [1.3B card](https://huggingface.co/facebook/nllb-200-distilled-1.3B), [fairseq nllb README](https://raw.githubusercontent.com/facebookresearch/fairseq/nllb/examples/nllb/modeling/README.md)) | **CC-BY-NC-4.0** (weights, confirmed on HF cards AND `fairseq` `LICENSE.model.md`); code MIT | Ungated | CT2 supported natively; ONNX int8 ([Xenova/nllb-200-distilled-600M](https://huggingface.co/Xenova/nllb-200-distilled-600M), CC-BY-NC-4.0): dec_merged_int8 **1,515.8 MB** + enc. | In [MADLAD-400 Table](https://arxiv.org/html/2309.04662v1), full NLLB scores `hi_en` **44.4 BLEU / 68.3 chrF**, `ar_en` **45.3 / 68.6**, `ars_en` **43.8 / 67.8**, `arz_en` **37.2 / 62.7**. Exact `distilled-600M` per-pair CSV *unverified* (Meta tinyurl SSL error). | **DISQUALIFIED** — NonCommercial (`CC-BY-NC-4.0`) weights violate PureCut's permissive default rule. |
| **M2M100 418M** ([HF card](https://huggingface.co/facebook/m2m100_418M), [fairseq LICENSE](https://raw.githubusercontent.com/facebookresearch/fairseq/main/LICENSE), [arXiv:2010.11125](https://arxiv.org/abs/2010.11125)) | **MIT** (HF card & GitHub `fairseq`) | Ungated | CT2 int8 ([mydubber-org/m2m100-418M-ct2-int8](https://huggingface.co/mydubber-org/m2m100-418M-ct2-int8), MIT): `model.bin` **490.7 MB**. ONNX ([Xenova/m2m100_418M](https://huggingface.co/Xenova/m2m100_418M)): dec_int8 **859.7 MB** + enc. | Covers `hi`, `ar` (MSA only, no dialect tags). FLORES-200 `hi-en`/`ar-en` BLEU/COMET *unverified* (older 2020 baseline, consistently trails NLLB/MADLAD/IndicTrans2). | Permissive & already runs on `ctranslate2` (491 MB), but 2020 quality & lacks Arabic dialect coverage. |
| **MADLAD-400 3B** ([HF card](https://huggingface.co/google/madlad400-3b-mt), [arXiv:2309.04662](https://arxiv.org/html/2309.04662v1)) | **Apache-2.0** (HF card) | Ungated | CT2 int8 ([Nextcloud-AI/madlad400-3b-mt-ct2-int8](https://huggingface.co/Nextcloud-AI/madlad400-3b-mt-ct2-int8), Apache-2.0): `model.bin` **2,950.2 MB** (**2.95 GB**). | Directly verified in [arXiv:2309.04662v1](https://arxiv.org/html/2309.04662v1) FLORES-200 table (BLEU / chrF): `hi_en` **40.4 / 65.1**, `ar_en` **41.7 / 66.4**, `ars_en` (Najdi/Gulf) **40.3 / 65.4**, `arz_en` (Egyptian) **30.2 / 57.5**, `ar_MA_en` (Moroccan) **23.0 / 50.3**. | High quality & Apache-2.0, **but 2.95 GB** (2.5× over 1.2 GB limit) just for MT, plus slow T5-3B CPU decoding. |
| **SeamlessM4T** `v2-large` / `medium` ([v2-large card](https://huggingface.co/facebook/seamless-m4t-v2-large), [medium card](https://huggingface.co/facebook/hf-seamless-m4t-medium), [GitHub LICENSE](https://raw.githubusercontent.com/facebookresearch/seamless_communication/main/LICENSE)) | **CC-BY-NC-4.0** (confirmed on HF cards & GitHub `LICENSE`) | Ungated | PyTorch primary; 1.2B–2.3B params (>2.4 GB). | S2TT & T2TT paper ([arXiv:2308.11596](https://arxiv.org/abs/2308.11596), [arXiv:2312.05187](https://arxiv.org/abs/2312.05187)); exact FLORES numbers omitted due to licence disqualification. | **DISQUALIFIED** — NonCommercial (`CC-BY-NC-4.0`) + oversized. |
| **TranslateGemma 4B** ([HF card](https://huggingface.co/google/translategemma-4b-it), [arXiv:2601.09012](https://arxiv.org/abs/2601.09012)) | **Gemma Terms of Use** (`license: gemma`, non-OSI, prohibited-use restrictions) | **Gated (`manual`)** on HF | GGUF / LiteRT community exports (~2.5 GB at Q4_K_M, same Gemma 3 4B trunk). | Verified in [arXiv:2601.09012](https://arxiv.org/e-print/2601.09012): WMT24++ 55-pair avg MetricX↓ **5.32** / COMET **80.1** (vs Gemma 3 4B **6.97** / **77.2**); `en→ar_EG` **3.57**, `en→ar_SA` **3.43**, `en→hi_IN` **4.33** MetricX (`X→en` per-lang not in appendix). | **DISQUALIFIED** — non-OSI Gemma licence, gated, and ~2.5 GB. |
| **Tencent `HY-MT1.5-1.8B`** ([HF card](https://huggingface.co/tencent/HY-MT1.5-1.8B), [GitHub `License.txt`](https://raw.githubusercontent.com/Tencent-Hunyuan/HY-MT/main/License.txt)) | **Tencent HY Community License** (non-OSI; explicitly **"DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA"**) | Ungated | FP16 **4,077.1 MB** (GPTQ-Int4 repo exists). | Supports `ar` & `hi` (33+ langs); exact FLORES numbers omitted due to licence disqualification. | **DISQUALIFIED** — territorial & non-OSI custom licence. |
| **Whisper `small` (`task="translate"`)** ([arXiv:2212.04356](https://arxiv.org/abs/2212.04356), `tables/fleurs-translate.tex` & `covost2-translate.tex`) | **MIT** (`Systran/faster-whisper-small`, already installed) | Already in PureCut | **0 MB extra** (CTranslate2, 483.5 MB already downloaded). | Verified in paper LaTeX: **FLEURS X→En BLEU**: `small` = **10.6 (Arabic)**, **11.1 (Hindi)**; `medium` = **19.9 (ar)**, **19.4 (hi)**; `large-v2` = **25.5 (ar)**, **22.0 (hi)**. **CoVoST-2 Arabic**: `small` **17.7**, `medium` **30.6**, `large-v2` **39.7** (no Hindi in CoVoST-2). | **REJECT for story cards** — 10.6–11.1 BLEU on clean speech; in PureCut's own test (`docs/RESEARCH.md`) Whisper `small` had 48% Hindi WER and dropped whole stretches of a Hindi TV episode. |
| **Multilingual small LLM (`Qwen3.5-2B`)** ([HF card](https://huggingface.co/Qwen/Qwen3.5-2B)) | **Apache-2.0** (HF card & `LICENSE`) | Ungated | Single GGUF shared with summariser: **1,214.9 MB** (`Q4_0`) / **1,280.8 MB** (`Q4_K_M`). | Card reports **WMT24++** (55 langs, XCOMET-XXL): `Qwen3.5-2B` **45.8** vs `Qwen3-1.7B` **39.3** vs `Qwen3.5-0.8B` **27.2** vs `Qwen3.5-4B` **66.6**. FLORES `hi-en`/`ar-en` per-pair *unverified*. | **BEST FIT** — one Apache-2.0 model handles translation + extraction + summarisation across `en`, `ar` dialects, and `hi`. |

### 1.2 Tolerance to ASR Recognition Errors (16% Arabic / 27% Hindi WER)

- Cascaded ASR→MT suffers from **error propagation**: sentence-level NMT models (`OPUS-MT`, `IndicTrans2`, `M2M100`) are trained on clean, punctuated written text. Missing punctuation, dropped function words, and homophone/character substitutions (common in character-level CTC output like OmniASR) distort syntactic parsing and cause literal mistranslations or garbled clauses (well documented in spoken language translation literature; exact WER-to-BLEU degradation slope for OmniASR→OPUS-MT on Hindi/Arabic film audio is *unverified*).
- **Arabic diglossia & Hindi code-switching compound the gap:** Spoken Egyptian/Levantine/Gulf Arabic diverges heavily from MSA training corpora used by `OPUS-MT` and `M2M100`, while Bollywood/Indian TV Hindi frequently code-switches into English (`Hinglish`) written phonetically in Devanagari by OmniASR (`ALPHABETS["hi"]` in `ctc.py` restricts decoding strictly to Devanagari `U+0900–U+097F`, so spoken English words inside a Hindi dub are transcribed as phonetic Devanagari approximations!). Sentence-level NMT cannot recover cross-utterance meaning from phonetic Devanagari loanwords nearly as well as a scene-context multilingual LLM (`Qwen3.5-2B`, trained on 201 languages & dialects) reading all 10–40 cues together.

---

## 2. Small Local Instruction Models (0.5B–4B) & PyTorch-Free Runtimes

### 2.1 Candidate Model Comparison (December 2026)

| Model (HF Repo) | Licence (Card & Upstream) | Gated? | Arabic & Hindi Support (Verified on Card) | Exact 4-bit File Size (Verified via HF API) | Multilingual / Instruction Benchmarks (Card) | Est. CPU Speed (Ryzen 7 5700U, DDR4-3200, 8t)* |
|---|---|---|---|---|---|---|
| **`Qwen/Qwen3.5-0.8B`** ([card](https://huggingface.co/Qwen/Qwen3.5-0.8B), GGUF: [ggml-org/Qwen3.5-0.8B-GGUF](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF)) | **Apache-2.0** | No | **Yes** — 201 languages & dialects (ar dialects + hi) | `Qwen3.5-0.8B-Q4_0.gguf`: **563.0 MB** | IFEval **52.1** (non-think), MMLU-ProX **34.6**, WMT24++ **27.2**, MAXIFE **39.2** | ~35–55 tok/s *(unverified; too weak on IFEval/WMT)* |
| **`Qwen/Qwen3-1.7B`** ([card](https://huggingface.co/Qwen/Qwen3-1.7B), GGUF: [unsloth/Qwen3-1.7B-GGUF](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF)) | **Apache-2.0** | No | **Yes** — 100+ languages & dialects (ar + hi) | `Qwen3-1.7B-Q4_K_M.gguf`: **1,107.4 MB** (`Q4_0`: **1,056.8 MB**; `Q8_0`: 1,834.4 MB) | IFEval **68.2** (non-think) / **72.5** (think), MMLU-ProX **49.4**, WMT24++ **39.3**, MAXIFE **50.7** ([Qwen3.5-2B card table](https://huggingface.co/Qwen/Qwen3.5-2B)) | ~22–32 tok/s *(unverified; bandwidth est.)* |
| **★ `Qwen/Qwen3.5-2B`** ([card](https://huggingface.co/Qwen/Qwen3.5-2B), GGUF: [unsloth/Qwen3.5-2B-GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF)) | **Apache-2.0** | No | **Yes** — **201 languages & dialects** (ar dialects + hi); non-thinking default | `Qwen3.5-2B-Q4_0.gguf`: **1,214.9 MB** (`1.21 GB`); `Q4_K_M`: **1,280.8 MB** (`1.28 GB`) | IFEval **61.2** (non-think) / **78.6** (think), MMLU-ProX **52.3**, **WMT24++ 45.8**, **MAXIFE 60.6** (+9.9 over Qwen3-1.7B) | ~18–28 tok/s *(unverified; bandwidth est. for 1.21 GB)* |
| **`Qwen/Qwen3-4B`** ([card](https://huggingface.co/Qwen/Qwen3-4B), GGUF: [Qwen/Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF)) | **Apache-2.0** | No | **Yes** — 100+ languages & dialects | `Qwen3-4B-Q4_K_M.gguf`: **2,497.3 MB** (`2.50 GB`) | `Qwen3-4B-2507`: IFEval **83.4**, MMLU-ProX **62.4**, WMT24++ **58.9**, MAXIFE **72.1** | ~10–15 tok/s *(unverified; 2.1× over 1.2 GB)* |
| **`Qwen/Qwen3.5-4B`** ([card](https://huggingface.co/Qwen/Qwen3.5-4B), GGUF: [ggml-org/Qwen3.5-4B-GGUF](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF)) | **Apache-2.0** | No | **Yes** — 201 languages & dialects | `Qwen3.5-4B-Q4_K_M.gguf`: **3,032.1 MB** (`3.03 GB`) | IFEval **89.8**, MMLU-ProX **71.5**, WMT24++ **66.6**, MAXIFE **78.0** | ~8–12 tok/s *(unverified; 2.5× over 1.2 GB; best opt-in upgrade)* |
| **`google/gemma-4-E2B-it`** ([card](https://huggingface.co/google/gemma-4-E2B-it), GGUF: [ggml-org/gemma-4-E2B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF), [official QAT](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf)) | **Apache-2.0** (switched from Gemma Terms in Gemma 4!) | No | **Yes** — 35+ OOB, 140+ pre-trained; **2.3B effective / 5.1B total** (Per-Layer Embeddings) | `ggml-org`: **2,841.5 MB** (`Q4_0`); Google QAT `q4_0`: **3,349.5 MB** (`3.35 GB`) | MMLU Pro **60.0%**, MMMLU **67.4%** (card) | ~12–20 tok/s *(unverified; PLE keeps compute ~2.3B but disk/RAM is 2.8–3.3 GB — 2.4× over 1.2 GB)* |
| **`google/gemma-4-E4B-it`** ([card](https://huggingface.co/google/gemma-4-E4B-it), GGUF: [ggml-org/gemma-4-E4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF)) | **Apache-2.0** | No | **Yes** — **4.5B effective / 8.0B total** with PLE | `ggml-org`: **4,590.8 MB** (`Q4_0`); Google QAT: **5,154.9 MB** (`5.15 GB`) | MMLU Pro **69.4%**, MMMLU **76.6%** | ~8–12 tok/s *(unverified; 3.8× over 1.2 GB)* |
| **`google/gemma-3-1b-it` / `4b-it`** ([1B](https://huggingface.co/google/gemma-3-1b-it), [4B](https://huggingface.co/google/gemma-3-4b-it), [ggml-org 1B](https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF)) | **Gemma Terms of Use** (non-OSI) | **Manual gate** | 140+ languages | `1B Q4_K_M`: **806.1 MB**; `4B Q4_K_M`: **2,489.8 MB** | Superseded by Apache-2.0 Gemma 4 & Qwen3.5 | **DISQUALIFIED** — non-OSI licence + gated. |
| **`HuggingFaceTB/SmolLM3-3B`** ([card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B), GGUF: [ggml-org/SmolLM3-3B-GGUF](https://huggingface.co/ggml-org/SmolLM3-3B-GGUF)) | **Apache-2.0** | No | **NO Hindi.** Natively 6 European langs (`en, fr, es, de, it, pt`); limited standard Arabic (Belebele **40.22** vs Qwen2.5-3B 51.78). | `SmolLM3-Q4_K_M.gguf`: **1,915.3 MB** (`1.92 GB`) | Strong on Western European; weak on Arabic, lacks Hindi. | **REJECT** — missing Hindi, weak Arabic, 1.92 GB. |
| **`microsoft/Phi-4-mini-instruct`** ([card](https://huggingface.co/microsoft/Phi-4-mini-instruct), [GGUF](https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF), [ONNX](https://huggingface.co/microsoft/Phi-4-mini-instruct-onnx)) | **MIT** | No | **NO Hindi** in official supported languages list (lists Arabic + 22 others, omits Hindi). | GGUF `Q4_K_M`: **2,491.9 MB** (`2.49 GB`); official ONNX `cpu-int4`: **4,856.6 MB** (`4.86 GB`!) | 3.8B dense; primarily English + listed languages. | **REJECT** — omits Hindi & ≥2.49 GB. |
| **`meta-llama/Llama-3.2-1B / 3B-Instruct`** ([1B](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct), [3B](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct), [GGUF 3B](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF)) | **Llama 3.2 Community License** (non-OSI; 700M MAU cap, AUP, mandatory notice) | **Manual gate** | Official 8 langs include Hindi, **omit Arabic**. | `1B Q4_K_M`: **807.7 MB**; `3B Q4_K_M`: **2,019.4 MB** | Superseded by Qwen3/3.5. | **DISQUALIFIED** — non-OSI licence, gated, omits Arabic. |

*\*CPU speed note:* Exact measured `llama-bench` `tg128` on a Ryzen 7 5700U for Qwen3.5-2B / Gemma 4 E2B is **unverified**. Autoregressive token generation on CPU is memory-bandwidth-bound: dual-channel DDR4-3200 delivers ~35–45 GB/s theoretical (~25–35 GB/s sustained in `llama.cpp` AVX2 with `-t 8` physical cores). Reading 1.21 GB/token bounds generation to ~18–28 tok/s (~2–3 seconds to emit a 45-word card + JSON wrapper, plus ~1–2 s prompt eval for 400 tokens). Since a 2-hour film has at most a handful of R1 removed scenes, even 5–10 seconds per card is negligible compared to the ~110-minute video scan (`docs/RESEARCH.md`).

### 2.2 Running Without PyTorch: Runtime Comparison

| Runtime | Licence | Windows Py 3.12 Install / Packaging | Supported Small LLMs (Verified Dec 2026) | CPU 4-bit Support & Overhead | Verdict |
|---|---|---|---|---|---|
| **`ctranslate2` `4.9.5`** ([PyPI](https://pypi.org/pypi/ctranslate2/json), [transformers.md](https://raw.githubusercontent.com/OpenNMT/CTranslate2/master/docs/guides/transformers.md), [quantization.md](https://raw.githubusercontent.com/OpenNMT/CTranslate2/master/docs/quantization.md)) | **MIT** | **Already installed** (`faster-whisper` dep) | Encoder-decoder: MarianMT, M2M-100, NLLB, MADLAD-400, T5, BART, Whisper. Decoder-only: Llama 3.1–3.3, Phi-3/4, Gemma 2/3, Gemma 4 (**12B/31B dense ONLY; E2B/E4B NOT supported**), Qwen 2.5/3/3.5 (dense text-only). | **NO 4-bit on CPU!** Confirmed in `docs/quantization.md`: 4-bit AWQ is **NVIDIA GPU (CC ≥ 7.5) ONLY**. AMD x86-64 CPU runs `int8_float32` only → **~2× larger downloads** (`Qwen3-1.7B` int8 ≈ 1.8 GB; `4B` ≈ 4.2 GB) and ~2× slower CPU decode. Also lacks GBNF JSON-grammar constraints. | **Great for NMT (`M2M100`/`OPUS-MT`), poor for CPU LLMs** due to no CPU 4-bit quantization. |
| **`onnxruntime-genai` `0.20.0`** ([PyPI](https://pypi.org/pypi/onnxruntime-genai/json), [README](https://raw.githubusercontent.com/microsoft/onnxruntime-genai/main/README.md), [builder.py](https://raw.githubusercontent.com/microsoft/onnxruntime-genai/main/src/python/py/models/builder.py)) | **MIT** | Official PyPI wheel: `onnxruntime_genai-0.20.0-cp312-cp312-win_amd64.whl` (**5.15 MB**). Zero compilation. | `builder.py` supports `qwen3`, `qwen3_5`, `gemma3`, `gemma4`, `smollm`, `phi3`, `phi4`, `llama`, `lfm2`, `granite`; has grammar/tool constraints. | Supports CPU INT4 RTN/AWQ, **but** ready-to-download `onnxruntime-genai` INT4 HF repos are scarce/oversized: `microsoft/Phi-4-mini-instruct-onnx` INT4 is **4.86 GB**, and `onnx-community/Qwen3.5-2B-ONNX` is Transformers.js format (no `genai_config.json`, **1,555 MB** for decoder+embeddings+tokenizer). PureCut would have to build & host its own ONNX GenAI exports. | **Cleanest Python-native runner**, viable if PureCut hosts its own ONNX-GenAI conversions; otherwise blocked by prebuilt model bloat. |
| **`llama-cpp-python` `0.3.38`** ([PyPI](https://pypi.org/pypi/llama-cpp-python/json), [CPU wheel index](https://abetlen.github.io/llama-cpp-python/whl/cpu/llama-cpp-python/), [README](https://raw.githubusercontent.com/abetlen/llama-cpp-python/main/README.md)) | **MIT** | **Poor on Windows:** PyPI distributes **sdist only** (`tar.gz`, requires MSVC + CMake). Official `abetlen` CPU `win_amd64` wheel index stopped at **`0.1.30` (cp38/cp39)**. Recent releases only publish Vulkan/ROCm/Metal or community CUDA wheels. | Tracks `llama.cpp` with lag. | High packaging fragility on Windows 11 / Python 3.12+. | **AVOID** as a Python dependency. |
| **★ Official `llama.cpp` binary** (`llama-cli` / `llama-server`) ([releases](https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=5), [README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/README.md)) | **MIT** | **Zero Python dependency / zero compilation.** Official `b13729` (2026-12-27): `llama-b13729-bin-win-cpu-x64.zip` = **27.79 MB**, downloadable & SHA-256 pinned in `src/purecut/core/models.py` using existing `ModelFile` + `_unpack` + subprocess pattern (identical to FFmpeg). | Supports **Qwen3, Qwen3.5 (hybrid Gated DeltaNet), Gemma 3/4, SmolLM3, Phi-4, Llama 3.2** day-one; native **JSON schema / GBNF constrained decoding** (`--json-schema`) guarantees valid structured output. | Native AVX2 CPU Q4_0 / Q4_K_M kernels; lowest RAM & smallest files (`1.21 GB` for `Qwen3.5-2B-Q4_0.gguf`). | **RECOMMENDED** — adds 0 pip packages, 27.8 MB pinned zip, full GGUF ecosystem, day-one Qwen3.5 + JSON grammar support. |

---

## 3. Faithfulness & Hallucination Control for Small Models

Small models (1.7B–4B) are prone to three fatal card errors: (a) inventing plot outcomes from training priors, (b) paraphrasing ambiguous/garbled ASR into confident falsehoods, and (c) leaking sexual descriptions onto a family card.

### 3.1 Published Mitigation Techniques

1. **Extract-then-Rewrite (Two-Stage Grounded Generation):**
   - **Zhang et al. (2023)**, *Extractive Summarization via ChatGPT for Faithful Summary Generation* ([arXiv:2304.04193](https://arxiv.org/html/2304.04193)): forcing an intermediate extractive step (`Ext-Abs`) before abstractive rewriting raised FactCC faithfulness dramatically across every benchmark vs direct abstractive (`Abs`):
     - **Reddit** (noisy conversational text): FactCC **9.46 → 60.40** (+50.94 pts), QuestEval **40.79 → 49.45**.
     - **XSum**: FactCC **5.42 → 55.73** (+50.31 pts), QuestEval **46.14 → 53.25**.
     - **CNN/DM**: FactCC **6.35 → 51.65** (+45.30 pts), QuestEval **45.32 → 51.72**.
   - Applied to PureCut: Step 1 extracts 1–3 plot-relevant cue IDs and literal English glosses; Step 2 writes the ≤30-word card *only* from those extracted facts.
2. **Per-Claim Source Attribution (`grounded_in`) + Programmatic Guardrails:**
   - PureCut's `_story()` (`src/purecut/core/planner.py`) already expects `grounded_in` (cue IDs) and flags cards lacking it. Requiring JSON output `{"show": bool, "claims": [{"fact": str, "cues": ["a0-12"]}], "card": str}` via `llama.cpp --json-schema` lets PureCut programmatically reject any card that: (i) cites non-existent cue IDs outside the removed span, (ii) exceeds `max_words`, (iii) contains explicit/sexual terms or profanity (`Lexicon` + explicit-action blocklist), or (iv) references events/names absent from the transcript.
3. **Sentence-Level NLI / Fact-Checking Models (SummaC Paradigm):**
   - **Laban et al. (2022)**, *SummaC* ([arXiv:2111.09525](https://arxiv.org/abs/2111.09525)): document-level NLI fails due to granularity mismatch; splitting premise and summary into sentences and computing `min_claim(max_premise(P(entail | premise_i, claim_j)))` dramatically improves inconsistency detection and bypasses 512-token encoder limits.
   - **Small Permissive ONNX Fact-Checkers Verified:**

| Verifier Model (HF Repo) | Licence | Languages | Ready ONNX Size | Published Accuracy (Primary Source) | Fit for PureCut |
|---|---|---|---|---|---|
| **`MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary`** ([card](https://huggingface.co/MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary)) | **MIT** | **English only** | **87.2 MB** (`onnx/model_quantized.onnx`, official in repo!) | MNLI-m **92.5%**, Fever-NLI **89.2%**, ANLI-all **67.6%**, LingNLI **88.8%**; 6.0 texts/s on CPU (batch 128). | Ultra-lightweight EN-only verifier; **cannot** verify an English card directly against raw Arabic/Hindi cues. |
| **`MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c`** ([card](https://huggingface.co/MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c)) | Base MIT *(HF card omits `license` YAML)* | **English only** | No official ONNX (FP32 `model.safetensors` **567.6 MB**). | MNLI-m **92.7%**, Fever-NLI **89.2%**, ANLI-all **68.4%**; trained on 1.28M pairs incl. DocNLI. | Needs custom ONNX export; EN-only. |
| **★ `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`** ([card](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli)) | **MIT** | **100 languages** (XNLI: **`en`, `ar`, `hi`** + 12 more) | **338.7 MB** (`onnx/model_quantized.onnx`, official in repo!) | XNLI accuracy: **`en` 88.3%**, **`ar` 80.2%**, **`hi` 77.1%**, 15-lang avg **80.8%**. | **BEST CROSS-LINGUAL VERIFIER** — checks English card claims directly against **raw `en`/`ar`/`hi` dialogue cues**, breaking circularity (catches translation hallucinations too!). |
| **`vectara/hallucination_evaluation_model`** (HHEM-2.1-Open, [card](https://huggingface.co/vectara/hallucination_evaluation_model)) / ONNX: [`FamiliarTools/HHEM-2.1-Open-onnx`](https://huggingface.co/FamiliarTools/HHEM-2.1-Open-onnx) | **Apache-2.0** | **English only** | **438.8 MB** FP32 (`model.onnx`; <600 MB RAM) | AggreFact-SOTA BAcc **76.55%** (beats GPT-4 73.78%), RAGTruth-Summ **64.42%** (beats GPT-4 62.62%), RAGTruth-QA **74.28%**; unlimited context. | Best **English-only** summarization fact-checker (~110M Flan-T5-base); needs English-translated premise for `ar`/`hi`. |
| **`lytang/MiniCheck-Flan-T5-Large`** / `DeBERTa-v3-Large` / `RoBERTa-Large` ([GitHub](https://github.com/Liyan06/MiniCheck), [arXiv:2404.10774](https://arxiv.org/html/2404.10774v2)) | **MIT** (770M/355M HF repos; code Apache-2.0) | **English only** | No official ONNX; PyTorch weights **3,132.8 MB** (FT5-L), **1,740.4 MB** (Dbta-L), **1,421.6 MB** (Rbta-L). | LLM-AggreFact 10-set avg BAcc: `FT5` **74.7%** (75.1% decomp), `Rbta` **72.7%**, `Dbta` **72.6%** vs GPT-4 **75.3%**, SummaC-ZS **67.9%**. | Too heavy for CPU / >1.2 GB limit; no ready ONNX. |
| **`bespokelabs/Bespoke-MiniCheck-7B`** ([card](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B)) | **CC BY-NC 4.0** (confirmed on card) | English | 15.5 GB FP16 | Top of [LLM-AggreFact](https://llm-aggrefact.github.io/). | **DISQUALIFIED** — NonCommercial + 7B too large. |

4. **Selective Abstention:** Explicitly instructing the model to return `{"show": false}` whenever dialogue is purely romantic/explicit, small talk, or unintelligible—and **failing closed** (suppressing the card) whenever any verifier check fails—eliminates forced-summary hallucinations.

### 3.2 Highest Value-per-Byte Single Check

**Per-claim SummaC-style cross-lingual NLI gating with `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (`onnx/model_quantized.onnx`, 338.7 MB, MIT)** paired with zero-cost deterministic checks (valid `grounded_in` cue IDs, word count ≤45, profanity/sexual-term blocklist).  
- **Why this single model gives the most for the least:** It runs directly on PureCut's existing `onnxruntime` + `tokenizers` stack (no extra runtime), takes <0.5 s for 1–3 short claims against 5–20 dialogue cues, requires no separate MT model, and independently verifies each English claim against the **untranslated source cue** (`en`, `ar`, or `hi`). If `Qwen3.5-2B` misreads a garbled Hindi or Arabic line and invents a plot twist, `mDeBERTa-v3` scores `P(entailment)` low and blocks the card. *(For English-only installations wanting minimal disk footprint, `DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary` at **87.2 MB** MIT is a drop-in swap.)*

---

## 4. No-Model Fallback & Existing Family-Edit Products

### 4.1 What Existing Family-Edit Products Do

Direct inspection of primary product pages and repository code shows **no major family-edit product generates on-screen story summary cards for skipped scenes**:
- **VidAngel** ([vidangel.com/how-it-works](https://www.vidangel.com/how-it-works), [help.vidangel.com](https://help.vidangel.com/hc/en-us)): Human taggers mark timestamps; the player mutes profanity or silently skips flagged segments to keep playback seamless. No in-video summary card is shown.
- **ClearPlay** ([web.clearplay.com](https://web.clearplay.com/)): Silently skips or mutes tagged segments during playback. No summary cards.
- **Enjoy Movies Your Way** ([enjoymoviesyourway.com](https://www.enjoymoviesyourway.com/)): Timestamp-based mute/skip filtering plus optional blur/audio leveling; no automated text cards.
- **PureFrame** (`docs/research/04-pureframe.md`): Never cuts segments and has no ASR or subtitle editing; only applies blur/pixelate/black-box/emoji overlays.

### 4.2 Honest No-Model Fallback Options for PureCut

| Fallback Option | Honesty & Safety | Usefulness | Recommendation |
|---|---|---|---|
| **1. No card (silent cut)** + `requires_review = True` | **100% safe** — zero risk of hallucination, mistranslation, or explicit leakage. | Matches VidAngel/ClearPlay; user or consented AI agent can still add a card via `story_cards` (`planner.py:_story`). | **Recommended default** when no local LLM is installed or when NLI verification fails. |
| **2. Neutral continuity card** (*"A brief scene was omitted here."*, 2.5 s) | **100% safe** — states only a verified fact (an R1 cut removed dialogue). | Tells viewers why a jump cut occurred without pretending to know the plot. | **Recommended opt-in fallback** (`--card-fallback notice`) when dialogue cues exist (`len(lost) > 0`) and no verified summary is available. |
| **3. Heuristic "key line" quote** (e.g., longest or TF-IDF line, optionally translated with OPUS-MT) | **Unsafe** — inside an explicit scene, a heuristic cannot tell plot dialogue from suggestive/sexual dialogue that lacks swear words, and 16–27% WER produces embarrassing garbled text. | Low; a single out-of-context ASR line rarely conveys plot cleanly. | **Do NOT use.** |

---

## 5. Typography and Timing of Film Text Cards

### 5.1 Primary Industry Standards Verified

| Parameter | Netflix Timed Text Style Guide ([General](https://partnerhelp.netflixstudios.com/hc/en-us/articles/215758617-Timed-Text-Style-Guide-General-Requirements), [English USA](https://partnerhelp.netflixstudios.com/hc/en-us/articles/217350977-English-Timed-Text-Style-Guide)) | BBC Subtitle Guidelines ([bbc.co.uk](https://www.bbc.co.uk/accessibility/forproducts/guides/subtitles/)) | Broadcast Safe Areas ([EBU R 95 PDF](https://tech.ebu.ch/docs/r/r095.pdf)) |
|---|---|---|---|
| **Reading speed** | Adult: **up to 20 CPS**; Children's: **up to 17 CPS** (chars include spaces & punctuation). | **160–180 WPM** (**0.33–0.375 s/word**; minimum ~0.3 s/word). | N/A |
| **Min / Max duration** | Min **5/6 s** (`0.833 s`, 20 frames @ 24 fps); Max **7 s** per subtitle event (credits up to 5 s). | Min ~`0.3 s × words` (e.g. 1.2 s for 4 words); avoid flashing <1 s. | N/A |
| **Line length & count** | **42 chars/line**, max **2 lines** (subtitles). | **37 chars** (broadcast Teletext) / **68% of 16:9 width** (online); max 2 lines preferred (3 if no picture obscured). | N/A |
| **Safe area / margins** | Center-justified; bottom/top safe placement avoiding on-screen graphics. | Teletext ~90% video height safe area; online landscape width **68%** (`~16%` L/R margins); `tts:lineHeight = 8%` height; sans-serif (`ReithSans, Arial, Roboto`). | **16:9 Action Safe: 3.5% margin (93% area)**; **Graphics/Title Safe: 5% margin (90% area)** on all four sides. *(SMPTE ST 2046-1 / RP 218 legacy 80% CRT title-safe PDF paywalled — exact clause unverified.)* |
| **Fades** | Not specified for subtitles; standard film title-card dip-to-black is **0.3–0.5 s** (8–12 frames @ 24 fps) *(editorial convention, unverified in a single formal spec)*. | Not specified for subtitles. | N/A |

### 5.2 Audit of PureCut's Current Card Implementation

Inspecting `src/purecut/policies/purecut-policy-v1.json` (`card_seconds: 5.0`, `max_words: 45`) and `src/purecut/editors/subtitles.py` (`card_ass`):
1. **Timing bug (too fast):** A 45-word card (~250–270 characters) displayed for a fixed **5.0 s** (with 0.8 s spent in fade-in/out → 4.2 s full opacity) forces **~540 WPM / ~60 CPS** — **3.5× faster** than Netflix's 17 CPS children's limit and BBC's 160–180 WPM!
2. **Dynamic duration formula needed:** Compute card duration from text length targeting **15 CPS / ~155 WPM** (safely below Netflix's 17 CPS family/children cap and BBC's 160–180 WPM, accounting for viewers switching attention from film action to reading a full-screen card):
   $$\text{seconds} = \text{clamp}\!\left(2 \cdot t_{\text{fade}} + 0.8 + \max\!\left(\frac{\text{chars}}{15.0},\ \frac{\text{words}}{2.6}\right),\ 3.0,\ 12.0\right)$$
   - Example: 20 words / 115 chars → `0.8 + 0.8 + 7.7 = 9.3 s` (or **7.5 s** at 17 CPS with `0.4 s` fades). Prompting for **12–28 words** keeps cards within **5.5–9.5 s** while keeping policy `max_words = 45` as an upper safety cap.
3. **Margins & typography:** Current `margin = round(width * 0.12)` (76% width/height) safely clears EBU R 95's **5%** title-safe margin (90% area); widening horizontal margin to **15–16%** (~68–70% width, matching BBC online guidelines) prevents wide eye-sweep lines at 1080p/4K and keeps lines around 45–55 characters at `size = round(height * 0.045)` (4.5–5% of video height).
4. **Fades & HDR brightness:** Current `fade = min(400, round(seconds * 150))` ms (400 ms in/out) is well-calibrated; keep **350–500 ms** fades and `#E8E8E8` on `#000000` for SDR. For **HDR10 (PQ)** videos, `#E8E8E8` in sRGB ASS subtitles can map near peak luminance if rendered unfiltered — clamp card text to SDR reference white (~203 nits / `#949494` in PQ-direct or apply proper SDR-to-HDR tone-mapping).

---

## Recommendation

### 1. Concrete Local Pipeline (Zero PyTorch, Zero New Pip Packages, Permissive Licences)

| Role | Exact Repository & File | Exact Size | Licence (Verified) | Runtime |
|---|---|---|---|---|
| **LLM Runner** | [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp/releases) release `b13729` (2026-12-27): `llama-b13729-bin-win-cpu-x64.zip` (`llama-cli.exe` / `llama-server.exe` + DLLs) | **27.79 MB** | **MIT** | Subprocess via `core/proc.py` (pinned in `core/models.py`) |
| **Multilingual Extractor + Summariser** | [`unsloth/Qwen3.5-2B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF) (`f6d5376be1ed`): **`Qwen3.5-2B-Q4_0.gguf`** *(upstream [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B))* | **1,214.9 MB** *(1.21 GB; `Q4_K_M` is 1,280.8 MB if owner approves +66 MB; smaller fallback: [`unsloth/Qwen3-1.7B-GGUF`](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF) `Qwen3-1.7B-Q4_K_M.gguf`, **1,107.4 MB**, Apache-2.0)* | **Apache-2.0** | `llama.cpp` CPU (`-t 8`, `--json-schema`, non-thinking mode, temp `0.0`) |
| **Cross-Lingual Faithfulness Verifier** | [`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) (`8adb042d524e`): **`onnx/model_quantized.onnx`** + `spm.model` / `tokenizer.json` | **338.7 MB** *(English-only ultra-light option: [`MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary) `onnx/model_quantized.onnx`, **87.2 MB**, MIT)* | **MIT** | Existing `onnxruntime` + `tokenizers` |

*Total optional download for local story cards:* **1,581.4 MB** split across 3 files (largest single file **1,214.9 MB**; opt-in via `purecut models install story-local`, never downloaded without user action). If the owner later approves a ~3 GB single download for higher multilingual accuracy, [`ggml-org/Qwen3.5-4B-GGUF`](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF) (`Qwen3.5-4B-Q4_K_M.gguf`, **3,032.1 MB**, Apache-2.0) is a drop-in swap with WMT24++ **66.6** (+20.8 pts) and IFEval **89.8**.

### 2. Prompt Outline (Single Structured Extract-Then-Rewrite Call with GBNF JSON Schema)

Run `llama-cli` with `--temp 0 --seed 42 --no-thinking` (or explicit non-thinking chat template) and `--json-schema` enforcing:
```json
{
  "type": "object",
  "required": ["show", "claims", "card"],
  "properties": {
    "show": { "type": "boolean" },
    "claims": {
      "type": "array",
      "maxItems": 3,
      "items": {
        "type": "object",
        "required": ["fact", "cues"],
        "properties": {
          "fact": { "type": "string" },
          "cues": { "type": "array", "items": { "type": "string" }, "minItems": 1 }
        }
      }
    },
    "card": { "type": "string" }
  }
}
```
- **System prompt outline:**
  1. Role: You write neutral, family-friendly English story cards for a film scene that was removed.
  2. Rules: Use **ONLY** spoken facts explicitly stated in the numbered dialogue lines below (which may be English, Arabic, or Hindi with speech-recognition errors). Never describe physical intimacy, romance, nudity, or sexual acts. Never guess names, motives, or outcomes not clearly spoken. Never use outside knowledge.
  3. Abstain rule: If the lines contain only small talk, romantic banter, unintelligible fragments, or nothing needed to follow the story, return `{"show": false, "claims": [], "card": ""}`.
  4. Format: First list 1–3 atomic plot facts in `claims`, each with the exact `[cue_id]`(s) that state it. Then write `card`: 1–2 neutral past-tense English sentences, **12–30 words** (never over 45), combining ONLY the listed `claims`.
- **User prompt:** Pass only the masked `story["dialogue"]` lines from the removed span (`[a0-14] 00:42:11 - 00:42:14  ...`) — **never** include cues from later scenes so future-scene leakage is structurally impossible.

### 3. Decision Gate (When a Card Is Shown)

A generated card is accepted **only if ALL five gates pass**; otherwise it is discarded (abstain):
1. **Input-quality gate:** At least 2 non-empty dialogue cues (or ≥12 words) in the removed span, and mean word probability (`words[].p` from `speech.py`/`ctc.py`) ≥ `0.45` (skip if transcript is mostly acoustic garbage; subtitle cues pass automatically).
2. **Model abstention gate:** `show == true`, `claims` non-empty, `card` non-empty.
3. **Deterministic policy gate:** Every `cue_id` in `claims[].cues` exists in `story["dialogue"]`; `1 <= len(card.split()) <= 45`; `Lexicon.scan(card)` returns 0 hits and a dedicated sexual/intimate-activity blocklist (`sex`, `naked`, `bed`, `kiss`, `undress`, `affair`, `lover`, etc. unless explicitly safe) returns 0 hits.
4. **SummaC-style cross-lingual NLI gate (`mDeBERTa-v3-base-mnli-xnli` int8 ONNX):**
   - For each `claim` in `claims`, run NLI with `premise = concatenated text of its cited cue_id(s)` (plus ±1 adjacent cue for context) and `hypothesis = claim["fact"]`. Require `P(entailment) >= 0.70` and `P(contradiction) <= 0.15` for **every** claim.
   - Also run each sentence of `card` against the concatenation of all cited cues with the same threshold.
   - *Any* single failing claim or card sentence rejects the entire card (fail-closed) and adds a review reason in `decision["review"]["reasons"]`.
5. **Duration calculation:** Compute `card["seconds"]` via the 15 CPS formula in Section 5.2 (range 3.0–12.0 s).

### 4. Fallback

- **No local story model installed, or any gate fails:** Show **no card** by default (`story["impact"] = "possible"`, `requires_review = True`) so the user can review the masked dialogue or let their own AI agent write a grounded card after explicit consent.
- **Optional `--card-fallback notice`:** When dialogue cues exist in a cut and no verified card was produced, insert a 2.5 s neutral card: *"A brief scene was omitted here."*

### 5. What Will Go Wrong at 27% Hindi Word Error Rate (and 16% Arabic WER)

1. **Corrupted proper nouns & numbers:** Character names, places, and times are out-of-vocabulary for character-level CTC (`OmniASR`), turning e.g. *"meet Vikram at 6"* into phonetically similar common Hindi words. The LLM will either drop the name (safe, vague card) or invent a plausible spelling (partially caught if NLI rejects, missed if phonetically ambiguous).
2. **Negation & polarity flips:** Dropping a single short word like Hindi `नहीं` (*nahī̃*, "not") or Arabic `مش`/`ما` (*mish/mā*) reverses the plot fact (*"agreed to tell the police"* vs *"agreed NOT to tell the police"*). **Neither the LLM nor the NLI verifier can detect an ASR-dropped negation** — both see the corrupted transcript as ground truth.
3. **Phonetic Devanagari code-switching (`Hinglish`):** `ctc.py` restricts Hindi decoding strictly to Devanagari letters, so English loanwords in Hindi dialogue (*"police"*, *"contract"*, *"secret"*) arrive as noisy Devanagari phonetic spellings, lowering both LLM comprehension and `mDeBERTa-v3` cross-lingual entailment scores (causing higher false-abstention rates).
4. **Missing speaker turns & punctuation:** OmniASR groups words purely by 0.7 s pauses (`ctc.py:PAUSE = 0.7`), merging two alternating speakers into one cue or splitting one sentence across cues. The LLM can misattribute who promised/confessed what ("he told her" vs "she told him"); prompting for plural/agent-neutral phrasing (*"During their conversation, it was revealed that..."*) reduces wrong-speaker errors.
5. **High false-abstention rate on noisy scenes:** At 27% WER, `mDeBERTa-v3` (77.1% XNLI Hindi accuracy on *clean* text) will score lower entailment on garbled Hindi premises, causing the fail-closed gate to suppress some genuinely plot-bearing cards. This bias (missing a card rather than printing a false plot summary) is intentional and aligns with PureCut's `never_invent: true` rule; where embedded or sidecar subtitles exist, always prefer subtitles over ASR as the story-card input.
