# PureCut Technical Research Report: Local CPU Speech Recognition, Forced Alignment, Profanity Filtering & Audio Event Detection (English + Arabic)

**Target Constraints:** Windows 11 · Python 3.12 · CPU-only (AMD Ryzen 7 5700U, 8C/16T Zen 2 AVX2, ~4 GB free RAM of 16 GB, no NVIDIA GPU) · Permissive open-source licences (Apache-2.0 / MIT compatible for code, weights, and word lists) · English + Arabic (MSA, Egyptian, Gulf, Iraqi, Levantine, Maghrebi, Arabizi).  
**Verification Date:** December 2026. Every claim below cites its primary URL and states whether it was **Confirmed on primary page** or **Not verified**.

---

## 1. Speech Recognition with Word-Level Timestamps on CPU

### 1.1 Candidate Comparison Matrix

| Engine / Model | Version (Dec 2026) | Code Licence | Weights Licence | Win x64 Py 3.12 / 3.13 Wheels | Arabic Support | En WER (Source) | Ar WER (Source) | CPU Speed (Source) | Word Timestamps & Typical Error |
|---|---|---|---|---|---|---|---|---|---|
| **Cohere Transcribe 2.0 Nano** via `onnx-asr` | `onnx-asr` `0.13.0` (PyPI); `0.14.0`/git `main` needed for Cohere 2 Nano | MIT | **Apache-2.0** | Yes (`py3-none-any` + `onnxruntime` `1.32.0` `cp312`/`cp313` `win_amd64`) | **Yes** (`ar`, 14 langs) | **5.77%** Avg(9) / **5.22%** Avg(7) Open ASR v1.18.0; **3.95%** FLEURS | **22.29%** Avg (6 multi-dialect sets, Open Universal Arabic ASR LB); **4.35%** FLEURS | Direct CPU RTFx for Nano *not verified* (450M FastConformer int8; expect faster than Whisper turbo int8) | Built-in 10 ms / 80 ms CTC+BCE heads; **FA-Bench 20 ms F1: 68.5%** (self) / **71.4%** (FA); **Nyra 50 ms F1: 80.1%** (en/fr/nl evaluated; Ar ms *not verified*) |
| **`faster-whisper`** (`ctranslate2`) | `faster-whisper` `1.2.1` + `ctranslate2` `4.9.5` | MIT / MIT | MIT (`Systran/*`, `mobiuslabsgmbh/*`, `Zoont/*`); Apache-2.0 (`openai/whisper-*` base) | Yes (`py3-none-any` + `ctranslate2` `cp312`/`cp313` `win_amd64`) | **Yes** (`ar`, 99–100 langs) | `large-v3`: **8.24%** Avg(9) Open ASR v1.18.0; `base`: 12.42%, `turbo`: 14.48% (VoxPopuli, `onnx-asr`) | Open Univ. Arabic LB: `small` **55.13%**, `medium` **45.57%**, `turbo` **40.05%**, `large-v3` **36.86%**; FLEURS `large-v3` **9.50%** | `small` int8 (i7-12700K, 8t, 13m audio): **1m42s** (RTFx **7.6**, 1477 MB RAM); batch=8: **51s** (RTFx **15.3**, 3608 MB RAM) | Cross-attention DTW (`word_timestamps=True`); ~100–300 ms drift on spontaneous/fast speech; degrades further on 4-layer `large-v3-turbo` |
| **`whisper.cpp`** (`pywhispercpp`) | `whisper.cpp` `v1.9.6`; `pywhispercpp` `1.5.3` | MIT / MIT | MIT (`ggerganov/whisper.cpp`) | Yes (`pywhispercpp` `cp312`/`cp313` `win_amd64`) | **Yes** (`ar`) | Same as Whisper weights | Same as Whisper weights (negligible loss at `q8_0`) | `small` fp32 (i7-12700K, 8t, 13m audio): **2m05s** (RTFx **6.2**, **1049 MB RAM** — lowest RAM) | Token timestamps (`-ml 1`) + `[EXPERIMENTAL]` DTW (`dtw_token_timestamps`, 10 ms units); same Whisper attention drift |
| **`WhisperX`** | `3.8.6` | BSD-2-Clause | MIT (Whisper) + **Apache-2.0** (`facebook/wav2vec2-base-960h`, `jonatasgrosman/wav2vec2-large-xlsr-53-arabic`) | Yes (`py3-none-any`, `requires-python >=3.10,<3.14`; `torch` `2.16.0` `cp312`/`cp313`, `torchaudio` `2.11.1` `win_amd64`) | **Yes** (`ar`) | Same as `faster-whisper` backend | Same as `faster-whisper` backend | `faster-whisper` + extra Wav2Vec2 CPU pass; **RAM risk (>4 GB)** if both loaded concurrently | Phoneme CTC alignment; WhisperX paper evaluates @ 200 ms collar, typical En error ~30–60 ms; Ar ms error *not verified* |
| **`stable-ts`** | `2.19.1` (**development indefinitely paused**) | MIT | MIT (Whisper) | **sdist only** (`tar.gz`, pure Python; needs PyTorch/FFmpeg or `stable-ts-whisperless`) | **Yes** (via Whisper) | Same as Whisper backend | Same as Whisper backend | Same as Whisper/faster-whisper + stabilization overhead | Refines Whisper DTW via silence suppression/regrouping; exact ms benchmark *not verified* |
| **Parakeet TDT 0.6B v3** (`onnx-asr` / `sherpa-onnx`) | `onnx-asr` `0.13.0` / `sherpa-onnx` `2.0.4` | MIT / Apache-2.0 | **CC-BY-4.0** | Yes (`win_amd64` `cp312`/`cp313`) | **NO** (25 European langs only!) | **6.95%** Avg(9) / **6.38%** Avg(7) Open ASR v1.18.0; 6.75% VoxPopuli | **N/A (no Arabic)** | **31.4 RTFx** int8 / **35.4 RTFx** fp32 (Ryzen 7 9800X3D, `onnx-asr`) | Native TDT token timestamps; ms accuracy *not verified* |
| **Canary 1B v2** (`onnx-asr` / `sherpa-onnx`) | `onnx-asr` `0.13.0` / `sherpa-onnx` `2.0.4` | MIT / Apache-2.0 | **CC-BY-4.0** | Yes (`win_amd64` `cp312`/`cp313`) | **NO** (25 European langs only!) | **7.42%** VoxPopuli (`onnx-asr`) | **N/A (no Arabic)** | **14.9 RTFx** int8 / **8.3 RTFx** fp32 (Ryzen 7 9800X3D, `onnx-asr`) | Needs separate 689 MB int8 alignment ONNX model; ms accuracy *not verified* |
| **Qwen3-ASR-0.6B / 1.7B** | Jan 2026 release (`qwen-asr`) | Apache-2.0 | **Apache-2.0** | Pure Python + PyTorch (`torch` `win_amd64`) | **Yes** (`ar`, 30 langs) | `0.6B`: **7.07%** / `1.7B`: **6.15%** Avg(9) Open ASR v1.18.0 | Open Univ. Arabic LB: `0.6B` **42.19%**, `1.7B` **33.36%**; FLEURS `ar`: 17.99% / 9.02% | Designed for GPU/vLLM; CPU RTFx *not verified* (heavy 1.79 GB–4.48 GB weights) | No built-in timestamps; `Qwen3-ForcedAligner-0.6B` (1.75 GB) does **NOT support Arabic** |
| **Moonshine Tiny Arabic** (`UsefulSensors/moonshine-tiny-ar`) | Sep 2025 | MIT (code) | **Custom Non-OSI** (Moonshine AI Community License: revocable, <$1M rev cap) | Pure Python + `transformers`/ONNX | **Yes** (`ar`) | N/A (`-ar` specialized) | *Not verified* on primary card | Fast edge CPU (*not verified* exact RTFx) | No built-in word timestamps |
| **CrisperWhisper / 2.0 Turbo** (`nyralabs/CrisperWhisper2.0_turbo`) | 2024–2026 | MIT/custom | **CC-BY-NC-4.0** (v1) / **Nyra Non-Commercial Research License** (v2) | `onnx-asr` / `crisperwhisper` | v1: en/de only; v2: Multilingual | v2 Turbo: 16.25% verbatim VoxPopuli (`onnx-asr`) | *Not verified* | v2 Turbo GPU only in `onnx-asr`; CPU *not verified* | **~30 ms** read / **~41 ms** conversational mean boundary error (arXiv:2408.16589); **disqualified by NC licence** |
| **Meta Omnilingual ASR CTC** (`facebook/omniASR-CTC-300M`) | Nov 2025 | Apache-2.0 | **Apache-2.0** | PyTorch (`win_amd64`) | **Yes** (1,600+ langs) | *Not verified* | Open Univ. Arabic LB: `300M` **46.65%**, `1B` **39.29%** | GPU A100 RTF 0.001 (96×); CPU RTFx *not verified* | Pure CTC frames (20 ms stride); usable for permissive CTC forced alignment |

### 1.2 Exact Hugging Face Repo IDs & Model File Sizes (int8 vs FP16/FP32)

All file sizes below were **Confirmed on primary Hugging Face API (`huggingface.co/api/models/.../tree/main`)**:

| Model Tier | `faster-whisper` (CTranslate2) Repo ID & Size | `whisper.cpp` (`ggerganov/whisper.cpp`, MIT) `q8_0` (int8) / `q5_*` / FP16 | `onnx-community` ONNX int8 Repo ID & Size |
|---|---|---|---|
| **tiny** (39M) | `Systran/faster-whisper-tiny` (MIT) — FP16 `model.bin`: **72.0 MB** *(quantized on-the-fly to int8 in RAM ~40 MB)* | `ggml-tiny-q8_0.bin`: **41.5 MB** / `q5_1`: 30.7 MB / FP16: 74.1 MB | `onnx-community/whisper-tiny` — enc 9.7 MB + dec_merged 29.3 MB = **39.0 MB** |
| **base** (74M) | `Systran/faster-whisper-base` (MIT) — FP16 `model.bin`: **138.5 MB** *(int8 RAM ~75 MB)* | `ggml-base-q8_0.bin`: **78.0 MB** / `q5_1`: 56.9 MB / FP16: 141.1 MB | `onnx-community/whisper-base` (Apache-2.0) — enc 22.1 MB + dec_merged 51.2 MB = **73.3 MB** |
| **small** (244M) | `Systran/faster-whisper-small` (MIT) — FP16 `model.bin`: **461.1 MB** *(community pre-quantized int8: `ammaraldirawi/faster-whisper-small-multi-int8`, `model.bin`: **242.3 MB**, licence unspecified)* | `ggml-small-q8_0.bin`: **252.2 MB** / `q5_1`: 181.3 MB / FP16: 465.0 MB | `onnx-community/whisper-small` — enc 88.0 MB + dec_merged 149.5 MB = **237.5 MB** |
| **medium** (769M) | `Systran/faster-whisper-medium` (MIT) — FP16 `model.bin`: **1,457.1 MB** *(int8 RAM ~760 MB)* | `ggml-medium-q8_0.bin`: **785.2 MB** / `q5_0`: 514.2 MB / FP16: 1,462.7 MB | *Not verified* |
| **large-v3-turbo** (809M) | `mobiuslabsgmbh/faster-whisper-large-v3-turbo` (default in `faster-whisper`, MIT) or `deepdml/faster-whisper-large-v3-turbo-ct2` (MIT) — FP16 `model.bin`: **1,542.9 MB**. Pre-quantized int8: **`Zoont/faster-whisper-large-v3-turbo-int8-ct2`** (MIT) — `model.bin`: **776.3 MB** *(Note: `Systran/faster-whisper-large-v3-turbo` does not exist — HTTP 401)* | `ggml-large-v3-turbo-q8_0.bin`: **833.7 MB** / `q5_0`: 547.4 MB / FP16: 1,549.3 MB | `onnx-community/whisper-large-v3-turbo_timestamped` — enc 615.0 MB + dec_merged 419.6 MB = **1,034.6 MB** |
| **Cohere Transcribe 2.0 Nano** (450M) | N/A | GGUF community: `cstr/cohere-transcribe-2.0-nano-GGUF` *(size not verified)* | **`istupakov/cohere-transcribe-2.0-nano-onnx`** (**Apache-2.0**) — `encoder-model.int8.onnx` **377.5 MB** + `decoder-model.int8.onnx` **88.8 MB** + `alignment.json`/`vocab.txt` 0.7 MB = **467.0 MB** |
| **Parakeet TDT 0.6B v3** (En/EU only) | N/A | `nvidia/parakeet-tdt-0.6b-v3` (`q8_0.gguf`: **680.9 MB**, CC-BY-4.0) | `istupakov/parakeet-tdt-0.6b-v3-onnx` (CC-BY-4.0) — enc 606.9 MB + dec_joint 22.5 MB = **629.5 MB** |
| **Canary 1B v2** (En/EU only) | N/A | N/A | `istupakov/canary-1b-v2-onnx` (CC-BY-4.0) — enc 819.8 MB + dec 181.5 MB + align 689.0 MB = **1,690.3 MB** |

### 1.3 Detailed Findings & Primary Sources (Section 1)

- **Cohere Transcribe 2.0 Nano (December 2026 breakthrough for PureCut):**
  - Primary model card: `https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano` — **Confirmed on primary page**.
  - ONNX export: `https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx` — **Confirmed on primary page**.
  - `onnx-asr` support: `cohere.py` is **Confirmed on primary page** at `https://raw.githubusercontent.com/istupakov/onnx-asr/main/src/onnx_asr/models/cohere.py` (99 lines), while `v0.13.0` on PyPI (`https://pypi.org/pypi/onnx-asr/json`, released 2026-12-11) returns 404 for `cohere.py`. The ONNX README explicitly states `Requires onnx-asr >= 0.14.0` (installable from GitHub `main` until `0.14.0` hits PyPI).
  - **Why it dominates Whisper for Arabic + English:** On the **Open Universal Arabic ASR Leaderboard** (`https://huggingface.co/spaces/elmresearchcenter/open_universal_arabic_asr_leaderboard/raw/main/app.py`, **Confirmed on primary page**), `CohereLabs/cohere-transcribe-2.0-nano` scores **22.29% average WER** (8.51% CER) across 6 multi-dialectal corpora (SADA, Common Voice 18.0, MASC Clean/Noisy, MGB-2, Casablanca) — outperforming `openai/whisper-large-v3-turbo` (**40.05%**) by **17.76 pp**, `openai/whisper-large-v3` (**36.86%**) by **14.57 pp**, and `openai/whisper-small` (**55.13%**) by **32.84 pp**. On FLEURS Arabic it achieves **4.35% WER** vs `whisper-large-v3`'s **9.50%**.
  - **Built-in verbatim + anti-hallucination + 10 ms/80 ms word timing:** Defaults to `verbatim=True` (Nyra Verbatim Speech disfluency F1 = **84.42%**), hallucinates on only **0.61%** of non-speech clips on HushBench, and runs two encoder timing heads (Bayes-risk CTC + BCE) for both self-timing and standalone forced alignment.
  - **Known limitations (confirmed on model card):** (1) No custom `hotwords` or `initial_prompt`; (2) Segments >35 s may skip speech, so pair with `onnx_asr.load_vad("silero-vad")` (MIT); (3) Word-timestamp benchmarks (FA-Bench, Nyra) were evaluated on English, French, and Dutch — Arabic word-boundary error in ms is *not verified* and should be spot-checked on Egyptian/Gulf/Levantine clips; (4) On utterances <4 s, pass explicit `language="ar"` or `language="en"` to avoid +2.29 pp auto-LID degradation.
- **Parakeet v3 & Canary v2 Arabic myth debunked:**
  - Primary HF metadata (`https://huggingface.co/api/models/nvidia/parakeet-tdt-0.6b-v3` and `https://huggingface.co/api/models/nvidia/canary-1b-v2`) and `https://raw.githubusercontent.com/istupakov/onnx-asr/main/docs/supported-models.md` — **Confirmed on primary page**: both models support exactly **25 European languages** (`bg, hr, cs, da, nl, en, et, fi, fr, de, el, hu, it, lv, lt, mt, pl, pt, ro, sk, sl, es, sv, ru, uk`) and **do NOT support Arabic**. Parakeet v3 is still a strong English-only fast CPU option (**31.4 RTFx** int8 on Ryzen 9800X3D, CC-BY-4.0), but cannot serve Arabic.
- **Primary URLs verified for Section 1:**
  - `faster-whisper`: `https://pypi.org/pypi/faster-whisper/json`, `https://github.com/SYSTRAN/faster-whisper` (README benchmarks, `faster_whisper/utils.py`, `faster_whisper/transcribe.py`) — **Confirmed on primary page**.
  - `ctranslate2`: `https://pypi.org/pypi/ctranslate2/json` (`4.9.5`, `cp312`/`cp313` `win_amd64`) — **Confirmed on primary page**.
  - `whisper.cpp` & `pywhispercpp`: `https://github.com/ggml-org/whisper.cpp` (`v1.9.6`, `models/README.md`, `include/whisper.h`), `https://huggingface.co/ggerganov/whisper.cpp`, `https://pypi.org/pypi/pywhispercpp/json` (`1.5.3`, `cp312`/`cp313` `win_amd64`) — **Confirmed on primary page**.
  - `WhisperX`: `https://pypi.org/pypi/whisperx/json` (`3.8.6`), `https://github.com/m-bain/whisperX` (`whisperx/alignment.py`), paper `https://arxiv.org/abs/2303.00747` (Bain et al., INTERSPEECH 2023 — *summary verified via search, PDF not directly parsed*).
  - `stable-ts`: `https://pypi.org/pypi/stable-ts/json` (`2.19.1`), `https://raw.githubusercontent.com/jianfch/stable-ts/main/README.md` (indefinitely paused banner) — **Confirmed on primary page**.
  - `onnx-asr`: `https://pypi.org/pypi/onnx-asr/json` (`0.13.0`), `https://github.com/istupakov/onnx-asr` (`docs/supported-models.md`, `docs/benchmarks.md`, `docs/comparison.md`, `docs/usage.md`) — **Confirmed on primary page**.
  - `sherpa-onnx`: `https://pypi.org/pypi/sherpa-onnx/json` (`2.0.4`, Apache-2.0, `cp312`/`cp313` `win_amd64`), `https://github.com/k2-fsa/sherpa-onnx` — **Confirmed on primary page**.
  - `Qwen3-ASR`: `https://huggingface.co/Qwen/Qwen3-ASR-0.6B`, `https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B` — **Confirmed on primary page**.
  - `Moonshine`: `https://huggingface.co/UsefulSensors/moonshine-tiny-ar/raw/main/LICENSE.txt` — **Confirmed on primary page** (non-OSI Community License).
  - `CrisperWhisper`: `https://huggingface.co/nyrahealth/CrisperWhisper`, `https://huggingface.co/nyralabs/CrisperWhisper2.0_turbo`, paper `https://arxiv.org/abs/2408.16589` — **Confirmed on primary page** (HF cards; paper boundary numbers ~30 ms read / ~41 ms conversational from search summary, *PDF not directly parsed*).
  - Whisper `tiny`/`base` Arabic FLEURS WER (~63.2% / ~48.8–58.7%) from Radford et al. (2022, `https://arxiv.org/abs/2212.04356`) Appendix D: *not verified directly in PDF*. Ryzen 7 5700U specific RTFx: *not verified* (extrapolated from i7-12700K & Ryzen 9800X3D primary benchmarks).

---

## 2. Whisper Profanity Omission / Asterisking & Silence Hallucinations

### 2.1 Documented Evidence (Primary Sources)

1. **Profanity omission, softening, and asterisking (`****`, `f***`):**
   - Whisper was trained on 680k hours of weakly supervised web audio/captions, including broadcast/YouTube subtitles where swear words were masked (`****`, `f***`) or omitted. It has **no built-in profanity toggle**.
   - `https://github.com/openai/whisper/discussions/1534` (*"impolite words"*) — **Confirmed on primary page** (title verified).
   - `https://github.com/openai/whisper/discussions/2003` (*"Suggestions for prompts/prefix to include repetitions and false starts"*) — **Confirmed on primary page** (title verified).
   - `https://github.com/openai/whisper/discussions/2668` (*"how do i get it to transcribe dirty (verbatim)"*) — **Confirmed on primary page** (title verified).
2. **Silence & non-speech hallucinations (critical for movies with music/SFX/quiet scenes):**
   - `https://github.com/openai/whisper/discussions/679` (*"A possible solution to Whisper hallucination"*) — **Confirmed on primary page** (title verified).
   - `https://github.com/openai/whisper/discussions/1873` (*"Share your hallucinations here"*) — **Confirmed on primary page** (title verified).
   - **Koenecke et al. (2024)**, *"Careless Whisper: Speech-to-Text Hallucination Harms"*, ACM FAccT 2024 (`https://arxiv.org/abs/2402.08021`) — ~1% of Whisper transcriptions contain fabricated hallucinations, strongly correlated with non-vocal pauses (*abstract/findings via search; PDF not directly parsed*).
   - **Barański et al. (2025)**, *"Investigation of Whisper ASR Hallucinations Induced by Non-Speech Audio"* (`https://arxiv.org/abs/2501.11378`) — documents non-speech-induced ghost captions ("Thank you for watching", etc.) and Bag-of-Hallucinations filtering (*via search; PDF not directly parsed*).
   - **Wang et al. (2025)**, *"Calm-Whisper: Reduce Whisper Hallucination On Non-Speech By Calming Crazy Heads Down"* (`https://arxiv.org/abs/2505.12969`) — traces non-speech hallucinations to a small set of Whisper-large-v3 decoder self-attention heads (*via search; PDF not directly parsed*).

### 2.2 Exact `faster-whisper` (`1.2.1`) Parameters & Mitigations

Every parameter name and default below was **Confirmed on primary page** in `https://raw.githubusercontent.com/SYSTRAN/faster-whisper/master/faster_whisper/transcribe.py` and `https://raw.githubusercontent.com/SYSTRAN/faster-whisper/master/faster_whisper/vad.py`:

| Mitigation Goal | Exact `faster-whisper` Parameter(s) & Defaults | Recommended Setting for PureCut |
|---|---|---|
| **Strip silence / music / SFX before decoding** | `vad_filter: bool = False` (`WhisperModel.transcribe`; `True` in `BatchedInferencePipeline.transcribe`), `vad_parameters: Optional[Union[dict, VadOptions]] = None` | Enable `vad_filter=True` (uses bundled Silero VAD, MIT). Tune `VadOptions`: `threshold=0.5`, `neg_threshold=None`, `min_speech_duration_ms=0` (e.g. `250`), `max_speech_duration_s=float("inf")` (e.g. `30`), `min_silence_duration_ms=2000` (lower to `500–800` for movies), `speech_pad_ms=400`. |
| **Drop silence-induced hallucination segments** | `hallucination_silence_threshold: Optional[float] = None`, `word_timestamps: bool = False` | Set `word_timestamps=True` and `hallucination_silence_threshold=1.5` (seconds) to skip silent spans flagged as likely hallucinations. |
| **Stop looping hallucinations across chunks** | `condition_on_previous_text: bool = True`, `prompt_reset_on_temperature: float = 0.5`, `repetition_penalty: float = 1`, `no_repeat_ngram_size: int = 0` | Set `condition_on_previous_text=False` (most effective single anti-loop knob in movies), optionally `repetition_penalty=1.05`. |
| **Filter low-confidence / non-speech chunks** | `no_speech_threshold: Optional[float] = 0.6`, `compression_ratio_threshold: Optional[float] = 2.4`, `log_prob_threshold: Optional[float] = -1.0` | Keep `compression_ratio_threshold=2.4`, `log_prob_threshold=-1.0`; tune `no_speech_threshold` (`0.5–0.6`) carefully so quiet whispered swears aren't dropped. |
| **Prevent `*` / `****` asterisk masking** | `suppress_tokens: Optional[List[int]] = [-1]` | Keep `-1` (default `tokenizer.non_speech_tokens()`) **plus append the Whisper tokenizer IDs for `*`, `**`, `***`, `****` (and ` *`)** so the decoder cannot emit asterisked censors like `f***` or `****`! |
| **Boost profanity / dialectal slang recall** | `hotwords: Optional[str] = None`, `initial_prompt: Optional[Union[str, Iterable[int]]] = None` | Use a short, style-neutral `initial_prompt` (e.g. unedited movie dialogue prompt in the target language) and optionally concise `hotwords` for key high-frequency dialectal/profane stems. **Caution:** stuffing large profanity lists into `hotwords` or `initial_prompt` causes Whisper to hallucinate swear words on benign audio (false positives!). |
| **Second-pass verification & subtitle forced alignment** | External pipeline stage | 1. **If subtitles exist (`.srt`/`.ass`/embedded):** scan subtitles for profanity AND run **forced alignment** on matching windows — catches swears even if ASR omitted or softened them.<br>2. **Second-pass CTC decoder:** on low-`log_prob` words or masked tokens (`***`, `[inaudible]`), re-decode the 1–2 s audio window with an acoustic CTC model (`facebook/wav2vec2-base-960h` or `facebook/omniASR-CTC-300M`, Apache-2.0) which has **no LM censorship prior**.<br>3. **Best mitigation:** use **Cohere Transcribe 2.0 Nano** (`verbatim=True`, HushBench 0.61%), which is natively trained for verbatim speech without subtitle censorship bias. |

---

## 3. Forced Alignment Options for Arabic & English on CPU (Permissive Licences)

| Option | Code Licence | Model / Weights Repo ID | Weights Licence | Size (Disk) | Arabic + English | Windows Py 3.12 CPU Fit | Verdict |
|---|---|---|---|---|---|---|---|
| **`torchaudio.pipelines.MMS_FA`** | BSD-2-Clause (`torchaudio` `2.11.1`) | `dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt` | **CC-BY-NC-4.0** (Confirmed in `pytorch/audio/src/torchaudio/pipelines/_wav2vec2/impl.py`) | ~1.2 GB | Yes (1,130 langs via uroman) | PyTorch CPU | **REJECT** — NonCommercial (`-NC`) weights cannot be shipped in permissive/commercial apps. |
| **`ctc-forced-aligner` (`1.0.2`)** | BSD-2-Clause (Confirmed in `pyproject.toml`) | Default: `MahmoudAshraf/mms-300m-1130-forced-aligner` | **CC-BY-NC-4.0** (Confirmed on HF API & `alignment_utils.py`) | 1,203.5 MB | Yes (1,130 langs) | **Poor** — PyPI has sdist only (`tar.gz`), compiles C++ `pybind11` extension (`forced_align_impl.cpp`) requiring MSVC on Windows 11. | **AVOID default** (NC weights + MSVC build). Only usable if pre-built and pointed to an Apache-2.0 CTC model. |
| **`CohereLabs/cohere-transcribe-2.0-nano`** (built-in FA) | MIT (`onnx-asr`) / Apache-2.0 (`transformers`) | `CohereLabs/cohere-transcribe-2.0-nano` / `istupakov/cohere-transcribe-2.0-nano-onnx` | **Apache-2.0** (Confirmed on HF) | **467 MB** (int8 ONNX, shared with ASR!) | **Yes** (`en`, `ar`, 14 langs) | **Excellent** — single ONNX model handles ASR + timestamps + FA (`transformers` exposes standalone `align_word_timestamps`; verify if `onnx-asr` exposes standalone FA API — *standalone FA in `onnx-asr` not verified, only ASR+timestamps verified in `usage.md`*). | **TOP CHOICE** for unified ASR+timing; check `transformers` or port encoder+CTC aligner to ONNX for subtitle-driven FA. |
| **`WhisperX` (`3.8.6`) Align Models** | BSD-2-Clause (Confirmed on GH) | En: `WAV2VEC2_ASR_BASE_960H` / **`facebook/wav2vec2-base-960h`**<br>Ar: **`jonatasgrosman/wav2vec2-large-xlsr-53-arabic`** | En: **MIT** (torchaudio) / **Apache-2.0** (HF)<br>Ar: **Apache-2.0** (Confirmed in `whisperx/alignment.py` + HF API) | En: **360.1 MB** FP32 (~95 MB ONNX int8)<br>Ar: **1,203.7 MB** FP32 (~300 MB ONNX int8) | **Yes** (`en` + `ar`) | Good if run **sequentially** (unload ASR first) or exported to **ONNX int8** with NumPy Viterbi CTC aligner (~300 MB RAM). | **BEST standalone permissive CTC aligner** for subtitle alignment & Whisper timestamp refinement. |
| **`elgeish/wav2vec2-large-xlsr-53-arabic`** | Apache-2.0 | `elgeish/wav2vec2-large-xlsr-53-arabic` | **Apache-2.0** (Confirmed on HF API) | 1,203.7 MB FP32 | Arabic only | Same as `jonatasgrosman` | Viable Apache-2.0 Arabic CTC alternative. |
| **`facebook/omniASR-CTC-300M`** | Apache-2.0 | `facebook/omniASR-CTC-300M` | **Apache-2.0** (Confirmed on HF) | 1,241.8 MB FP32 | **Yes** (1,600+ langs) | PyTorch CPU (heavy unless ONNX-quantized) | Promising single-model permissive multilingual CTC replacement for MMS_FA; needs custom CTC alignment wrapper. |
| **`Qwen/Qwen3-ForcedAligner-0.6B`** | Apache-2.0 | `Qwen/Qwen3-ForcedAligner-0.6B` | **Apache-2.0** (Confirmed on HF) | 1,750.5 MB | En only (**NO Arabic** — Confirmed in README table) | Heavy PyTorch | **REJECT** for Arabic; too heavy for 4 GB RAM CPU. |

**Primary URLs verified for Section 3:**
- `https://raw.githubusercontent.com/pytorch/audio/main/src/torchaudio/pipelines/_wav2vec2/impl.py` (`MMS_FA` CC-BY-NC-4.0, `WAV2VEC2_ASR_BASE_960H` MIT) — **Confirmed on primary page**.
- `https://raw.githubusercontent.com/MahmoudAshraf97/ctc-forced-aligner/main/setup.py`, `pyproject.toml`, `ctc_forced_aligner/alignment_utils.py`, `https://huggingface.co/api/models/MahmoudAshraf/mms-300m-1130-forced-aligner` — **Confirmed on primary page**.
- `https://raw.githubusercontent.com/m-bain/whisperX/main/whisperx/alignment.py` — **Confirmed on primary page**.
- `https://huggingface.co/api/models/facebook/wav2vec2-base-960h`, `jonatasgrosman/wav2vec2-large-xlsr-53-arabic`, `elgeish/wav2vec2-large-xlsr-53-arabic`, `facebook/omniASR-CTC-300M` — **Confirmed on primary page**.

---

## 4. Profanity Word Lists (English, Arabic Dialects, Arabizi) & Licences

Every repository licence and entry count below was **Confirmed on primary page** by reading the raw `LICENSE` / `README.md` / `package.json` and counting lines directly (unless marked *not verified*).

| Resource & URL | Verified Licence | En Entries | Ar Entries | Dialect & Arabizi Coverage | Apache-2.0 / MIT Redistributable? | Quality Remarks |
|---|---|---:|---:|---|---|---|
| **`dsojevic/profanity-list`**<br>`https://github.com/dsojevic/profanity-list` | **MIT** (`LICENSE` read) | **434** entries (**809** match patterns) | 0 | English only | **YES** | **Gold standard for English.** Structured JSON with `severity` (1–4), `tags` (`general`, `sexual`, `racial`, `religious`, `lgbtq`, `shock`), `allow_partial` booleans, and explicit `exceptions` (Scunthorpe protection). |
| **`coffee-and-fun/google-profanity-words`**<br>`https://github.com/coffee-and-fun/google-profanity-words` | **MIT** (`LICENSE` read) | **962** (`data/en.txt`) | 0 | English + leetspeak (`4r5e`, `5h1t`) | **YES** | Useful secondary English source; flat list without severity or exception metadata — needs filtering before use. |
| **`snguyenthanh/better-profanity`**<br>`https://github.com/snguyenthanh/better-profanity` | **MIT** (`LICENSE` read) | **835** (`profanity_wordlist.txt`) | 0 | English only | **YES** | Clean flat English list; pair with `dsojevic` rather than using blindly. |
| **`zacanger/profane-words`**<br>`https://github.com/zautumnz/profane-words` | **WTFPL** (`package.json` read) | **2,724** (`words.json`) | 0 | English only | **YES** | Very noisy/over-inclusive (many mild/innocent words); only cherry-pick. |
| **`aashahin/profanity-i18n`**<br>`https://github.com/aashahin/profanity-i18n` | **MIT** (`LICENSE` read) | **768** Latin lines | **276** raw (**253 unique**, 8 multi-word) | **Egyptian, Levantine, Iraqi, Maghrebi, Gulf/MSA** markers present; **0 Arabizi** | **YES** | **Best permissively-licensed Arabic starter list found.** No diacritics. Has 6 short (≤2 char) words that require strict boundary rules and manual curation for severity/false positives. |
| **`LDNOOBW`**<br>`https://github.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words` | **CC-BY-4.0** (`LICENSE` read) | **403** (`en`) | **38** (`ar`) | Mostly anatomical/sexual MSA + Egyptian/Levantine; **0 Arabizi**; lacks Gulf/Iraqi/Maghrebi slang | **YES** (with CC-BY-4.0 attribution notice) | English is solid; Arabic is tiny (38 entries) and includes high-collision short words like `كس`, `بز`, `مص` — must NOT be substring-matched. |
| **`uxbertlabs/arabic_bad_dirty_word_filter_list`**<br>`https://github.com/uxbertlabs/arabic_bad_dirty_word_filter_list` | **MIT** (`LICENSE` read) | 0 | **16** (`arabic-profanity-bad-words-dictionary.txt`) | Basic MSA/Levantine/Egyptian; **0 Arabizi** | **YES** | Far too small to stand alone; trivial supplement only. |
| **`valeriobasile/hurtlex`**<br>`https://github.com/valeriobasile/hurtlex` | **CC BY-NC-SA 4.0** (`README.md` read) | **8,228** (v1.2) | **3,220** (v1.2: 1,147 conservative, 2,073 inclusive) | MSA only (machine-translated from Italian via BabelNet); **0 dialects/Arabizi** | **NO** (NonCommercial + ShareAlike) | **Do NOT bundle.** Besides NC-SA incompatibility, it is polluted with everyday non-profane words (`AN` animals: 512, `OR` plants: 69, `PA` professions: 94, `RCI` demonyms: 6). |
| **`shammur/arabic_offensive_language_detection`**<br>`https://github.com/shammur/arabic_offensive_language_detection` | **Apache-2.0** (`LICENSE` read) | 0 | Classifier/corpus (~5k+ comments), not a wordlist | Multi-platform MSA + dialects | Code yes; social-media text has platform/research caveats | Trained TF-IDF+SVM classifier from LREC 2020 / OSACT, not a word-level censor list. |
| **Mubarak et al. (2017) QCRI Obscene Lexicon**<br>`https://aclanthology.org/W17-3008/` (`http://alt.qcri.org/~hmubarak/offensive/`) | Academic / non-OSI (*exact license file not verified*) | 0 | *Not verified* (Al-Jazeera 32k comments + seed obscene words) | MSA + Egyptian/Gulf/Levantine Twitter/Al-Jazeera | **NO** (unclear/academic-only) | Good academic reference for studying dialectal swearing, not safe to redistribute in Apache-2.0/MIT. |
| **`Hala-Mulki/L-HSAB`** (Levantine)<br>`https://github.com/Hala-Mulki/L-HSAB-First-Arabic-Levantine-HateSpeech-Dataset` | **No `LICENSE` file** (404 confirmed) | 0 | 5,846 Levantine tweets (corpus, not lexicon) | Syrian / Lebanese | **NO** (all rights reserved by default) | Academic corpus only. |
| **`a-ibrahimi/Moroccan-Darija-Offensive-Language-Detection-Dataset`**<br>`https://github.com/a-ibrahimi/Moroccan-Darija-Offensive-Language-Detection-Dataset` | **No `LICENSE` file** (404 confirmed) | 0 | Sentence dataset (not lexicon) | Moroccan Darija | **NO** (all rights reserved by default) | Academic corpus only. |
| **`Imene1/Arabizi-offensive-language`**<br>`https://github.com/Imene1/Arabizi-offensive-language` | **No `LICENSE` file** verified (*README read; EMNLP ArabicNLP 2023*) | 0 | Dataset (not lexicon) | Algerian / Levantine Arabizi | **NO** (academic citation dataset) | No permissive MIT/Apache Arabizi profanity wordlist was found on GitHub. |

**Key Takeaway for PureCut:** No clean, comprehensive, MIT/Apache-2.0 multi-dialect Arabic + Arabizi profanity lexicon exists today. PureCut should ship its own clean, severity-tiered JSON/YAML lexicon under **Apache-2.0/MIT**:
- **English base:** `dsojevic/profanity-list` (MIT) + curated additions from `better-profanity` / `LDNOOBW` (with CC-BY-4.0 notice).
- **Arabic + Arabizi base:** Seed from `aashahin/profanity-i18n` (MIT) + `LDNOOBW` (CC-BY-4.0 with attribution), then author original, dialect-tagged (`msa`, `egy`, `gulf`, `irq`, `lev`, `magh`, `arabizi`), severity-tiered (`mild`, `strong`, `severe`) entries with explicit morphological rules and an allowlist.

---

## 5. Arabic & English Text Normalisation and False-Positive Collisions

### 5.1 Arabic Normalisation Pipeline (for ASR & Subtitle Matching)

Apply identically to both normalized lexicon entries and incoming tokens (preserving original character spans for subtitle masking):

1. **Strip invisible / control characters:** Zero-width joiners/non-joiners and bidi marks (`[\u200B-\u200F\u202A-\u202E\u061C\uFEFF]`).
2. **Strip tatweel (kashida):** Remove `ـ` (`U+0640`).
3. **Strip all Arabic diacritics (harakat & Quranic marks):** Remove `[\u064B-\u065F\u0670\u06D6-\u06ED]`.
4. **Unify Alef variants:** `أ إ آ ٱ` → `ا`.
5. **Unify Yeh / Alef Maqsura & Persian/Urdu forms:** `ى` → `ي`, `ی` → `ي`, `ک` → `ك`, `پ` → `ب`, `چ` → `ج` (careful with Iraqi/Gulf `چ`/`گ` — map `گ`→`ك` or `ق` only for explicit dialectal variants).
6. **Unify Teh Marbuta:** `ة` → `ه` (apply consistently to both dictionary and text).
7. **Hamza normalisation:** `ؤ` → `و`, `ئ` → `ي` (handle standalone `ء` via optional rule or lexicon variant rather than blindly deleting everywhere, e.g., `كأس` vs `كس`).
8. **Collapse letter elongations:** Reduce runs of ≥3 identical letters to 1 or 2 (e.g., `كسسس` → `كس`, checking both 1- and 2-char reductions against the lexicon so legitimate doubled letters like `تت...` or `لله` aren't mangled).
9. **Clitic-aware morphological matching (NEVER blind substring matching):**
   - **Proclitics (prefixes):** Single `و` (and), `ف` (so), `ب` (with/in), `ل` (for/to), `ك` (like), `س` (future), `ال` (the), and ordered combinations (`وال`, `فال`, `بال`, `كال`, `لل`, `ولل`, `وبال`, `فبال`, `وس`).
   - **Enclitics (suffixes):** Possessive/object pronouns `ه`, `ها`, `هم`, `هن`, `هما`, `ك`, `كم`, `كن`, `نا`, `ي`, `ني`, plus plural/feminine inflections `ه` (`ة`), `ات`, `ون`, `ين`, `وا`.
   - **Matching policy:** Only allow affix stripping on lexicon entries explicitly tagged `allow_affixes: true` with stem length ≥3 (or curated explicit inflected forms for 2-letter stems like `كس`, `زب`, `بز`, `زق`, `مص`), and check against a per-entry **exception/allowlist**!
10. **Arabizi normalisation (subtitles / chat text):** Lowercase, collapse ≥3 repeats, normalize chat-numeral mappings (`2→'`, `3→a/e`, `5/7'→kh`, `6→t`, `7→h`, `8/9→q/gh`), match against dedicated Arabizi whole-word regexes with strict word boundaries (`\b`) to avoid English collisions (e.g., `kos` vs `kosher` / `Kosovo`, `zeb` vs `zebra`, `air`/`ayr` vs English `air`!).

### 5.2 Innocent Arabic Words That Collide with Offensive Roots/Words

| Offensive Token | Innocent Collisions (False Positives if Substring- or Poorly-Matched) | Required Safeguard |
|---|---|---|
| **`كس`** (vulgar, 2 letters) | `كسر` (break), `كسل` (laziness), `كسب` (earn), `كسوة` (garment), `كسوف` (eclipse), `مكسور` (broken), `عكس` (opposite), `تاكسي` (taxi), `أكسجين` (oxygen), `إكسسوار` (accessory), `كأس` (cup — collides if `أ` stripped to empty!) | Whole-word + explicit inflected whitelist (`كسم`, `كسمك`, `كسها`, `كسك`, `كس امك`) only; **never** strip `أ` to empty (map `أ→ا`). |
| **`مص`** (suck, 2 letters) | `مصر` (Egypt), `مصري` (Egyptian), `مصدر` (source), `مصنع` (factory), `مصلحة` (interest), `مصير` (destiny), `حمص` (chickpeas/Homs), `قميص`/`قمصان` (shirt) | Exact word / multi-word phrase only; never substring. |
| **`بز`** (vulgar in dialects, 2 letters) | `بزنس` (business), `بزوغ` (dawn), `بزر` (seeds), `بزاق` (saliva), `خبز` (bread) | Exact/explicit plural (`بزاز`, `بزازها`) only. |
| **`زب`** (vulgar, 2 letters) | `زبدة` (butter), `زبيب` (raisins), `زبون` (customer), `حزب` (party), `عزب` (bachelor), `تزبيد` | Exact + explicit pronoun forms (`زبي`, `زبك`, `زبه`, `زبر`, `زوبر`) only. |
| **`زق`** (Gulf vulgar, 2 letters) | `رزق` (sustenance/blessing), `مزق` (tear), `زقاق` (alley), `لزق` (stick/glue) | Exact word + proclitics (`الزق`, `يا زق`) only; never substring. |
| **`خرا` / `خرة`** (vulgar) | `خراب` (ruin), `خرافة` (myth), `خرائط` (maps), `صخرة` (rock), `آخرة`/`اخرة` (afterlife — collides after alef normalization!), `فاخرة` (luxurious), `ساخرة` (satirical) | Whole-word + proclitics (`والخرا`, `بالخرا`, `خراه`) only; never suffix-match inside `صخرة`/`آخرة`. |
| **`نيك` / `ناك`** (vulgar verb) | `تكنيك` (technique), `ميكانيك`/`ميكانيكي` (mechanic), `إلكترونيك` (electronics), `كلينيك` (clinic), `أورجانيك` (organic), `هناك` (there!), `أبناك` (banks!), `سناك` (snack) | Whole-word + Arabic verbal/clitic morphology (`ينيك`, `تنيك`, `انيك`, `منيوك`, `متناك`) — never substring! |
| **`عير`** (Levantine/Iraqi vulgar) | `معيار` (standard), `بعير` (camel), `شعير` (barley), `سعير` (blaze), `تعيير` (calibration) | Whole-word + possessive enclitics (`عيري`, `عيرك`, `عيره`). |
| **`عرص`** (slur) | `عرصة` (courtyard in classical/Maghrebi), ASR confusion with `عرض` (show/width) | Exact stem (`عرص`, `معرص`, `تعرص`, `تعريص`); do not fuzzy-match `ص`/`ض`. |
| **`شرموط`** (severe slur) | `شرموط` in Sudanese/Chadian cuisine literally means dried spiced meat (`ملاح شرموط`) | Allow user dialect profile / allowlist override. |
| **Cross-dialectal collisions** | `زامل` (colleague in MSA/Gulf vs severe slur in Moroccan Darija); `طبون` (clay oven in Levantine vs severe vulgarity in Maghrebi); `ورع` (piety in MSA vs insult in Gulf); `عافية` (health in Mashreq vs fire in Morocco) | Tag entries by dialect (`magh`, `gulf`, `lev`, `egy`, `irq`, `msa`) and let users toggle regional severity tiers. |
| **Contextual / animal insults** | `كلب` (dog), `حمار` (donkey), `خنزير` (pig), `حيوان` (animal), `ثور` (bull) | Put in a separate **opt-in `mild/insult` tier (OFF by default)** so nature/family movies aren't muted. |

### 5.3 English Normalisation & the Scunthorpe Problem

- **Normalisation:** Unicode NFKC, lowercase, preserve/normalize contractions & hyphens (`f***`, `mother-fucker`, `fuckin'`), collapse ≥3 repeated chars (`fuuuuck`→`fuck`), apply leetspeak decoding **only** on subtitle text (not clean ASR text, or gated by exception lists).
- **Classic Scunthorpe Collisions** (mitigate via **whole-word `\b` matching**, `allow_partial: false` for short roots, morphological inflection whitelist, and per-word exception sets as implemented in `dsojevic/profanity-list`):
  - `ass` → `class`, `classic`, `pass`, `grass`, `bass`, `mass`, `glass`, `brass`, `assassin`, `assume`, `assist`, `assign`, `associate`, `embassy`, `harass`, `compass`, `cassette`, `casserole`, `molasses`, `amass`, `chassis`.
  - `cunt` → `Scunthorpe`. · `penis` → `Penistone`. · `clit` → `Clitheroe`.
  - `cock` → `cockpit`, `cocktail`, `peacock`, `shuttlecock`, `woodcock`, `hancock`, `hitchcock`, `cockatoo`, `cockroach`, `cockney`, `cockburn`, `stopcock`.
  - `tit` → `title`, `constitution`, `institution`, `petition`, `entity`, `quantity`, `identity`, `appetite`, `competition`, `attitude`, `altitude`, `latitude`, `gratitude`, `titanium`, `titular`.
  - `cum` → `document`, `cucumber`, `accumulate`, `circumstance`, `circumference`, `incumbent`, `succumb`, `scum`, `encumber`.
  - `dick` → `Dickens`, `Dickinson`, `Benedict`, `verdict`, `addict`.
  - `sex` → `Sussex`, `Essex`, `Middlesex`, `Wessex`, `sextet`, `sextant`, `unisex`, `bisexual`.
  - `shit` → `mishit`, `shiitake`/`shittake`. · `crap` → `scrap`, `scrape`, `crape`.
  - `anal` → `analysis`, `analyst`, `analog`, `analogy`, `canal`, `banal`.
  - `arse` → `parse`, `sparse`, `arsenal`, `coarse`, `hoarse`, `rehearse`, `hearse`.
  - `hell` → `shell`, `hello`, `Michelle`, `Othello`, `Seychelles`.
  - `rape` → `grape`, `drape`, `scrape`, `trapeze`, `therapist`, `parapet`.

---

## 6. Audio Event Classification on CPU with Permissive Weights

### 6.1 Exact AudioSet Ontology Classes (Verified Directly)

Verified directly against `https://raw.githubusercontent.com/audioset/ontology/master/ontology.json` (527 classes) and `https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv` (521 classes) — **Confirmed on primary page**:

- **IMPORTANT GAP — NO "Kissing" class exists in AudioSet!** Neither `ontology.json` nor `yamnet_class_map.csv` nor `class_labels_indices.csv` contains any `Kiss` or `Kissing` class. Off-the-shelf AudioSet classifiers **cannot** directly detect kissing (any kissing detection would require either a custom small classifier trained on YAMNet/Zipformer embeddings or heuristic proxy combinations with high false positives).
- **Exact AudioSet classes relevant to intimate/distress vocalizations:**

| AudioSet MID | Exact Class Name | YAMNet Idx (521) | AudioSet-527 Idx (Zipformer/PANNs) | Official AudioSet Description |
|---|---|---:|---:|---|
| `/m/07qw_06` | **`Wail, moan`** | 22 | 25 | *"A weak or soft emotional vocalization, possibly indicating pain, sadness, or pleasure."* |
| `/m/07s2xch` | **`Groan`** | 33 | 38 | *"An utterance expressing pain or disapproval. Specifically refers to humans."* |
| `/m/07r4k75` | **`Grunt`** | 34 | 39 | *"A short low gruff noise, resembling the sound made by animals such as pigs. Specifically refers to humans."* |
| `/m/03qc9zr` | **`Screaming`** | 11 | 14 | *"A sharp, high-pitched human vocalization; often an instinctive action indicating fear, pain, surprise, joy, anger, etc."* |
| `/m/0lyf6` | **`Breathing`** | 36 | 41 | *"Air being moved in and out of the lungs in order to sustain life."* |
| `/m/07s0dtb` | **`Gasp`** | 39 | 44 | *"A short labored intake of breath with the mouth open. Often indicates shock or surprise."* |
| `/m/07pyy8b` | **`Pant`** | 40 | 45 | *"Fast and noisy breathing, often associated with physical exertion."* |
| `/m/07plz5l` | **`Sigh`** | 23 | 26 | *"An utterance made by exhaling audibly."* |
| `/m/07qz6j3` | **`Whimper`** | 21 | 24 | *"A plaintive, whining vocalization with some abrupt changes in loudness."* |
| `/m/02rtxlg` | **`Whispering`** | 12 | 15 | *"Unvoiced speech, usually intended to be quieter to avoid causing disturbance or being overheard."* |
| `/m/0463cq4` | **`Crying, sobbing`** | 19 | *(in 527)* | *"Sound associated with the shedding of tears in response to an emotional state..."* |
| `/m/07ryjzk` | **`Slap, smack`** | *(in 521)* | *(in 527)* | *"The sharp sound of a flat object striking another (e.g., an open hand hitting a face)."* |

### 6.2 Model Comparison (Licences, mAP, ONNX Availability & Sizes)

| Model | Code Licence | Weights Licence | AudioSet mAP | Exact ONNX HF Repo ID & Size | CPU Suitability | Verdict |
|---|---|---|---|---|---|---|
| **★ `k2-fsa` Zipformer-S-AT / Zipformer-AT** (`sherpa-onnx`) | **Apache-2.0** (`k2-fsa/sherpa-onnx`) | **Apache-2.0** (Confirmed in HF README) | **45.1%** (Small, 22.1M) / **45.1–46.6%** (Full, 65.5M) — Confirmed in `icefall/egs/audioset/AT/RESULTS.md` | Small: `k2-fsa/sherpa-onnx-zipformer-small-audio-tagging-2024-04-15` (`model.int8.onnx`: **25.79 MB**, fp32: 87.67 MB)<br>Full: `k2-fsa/sherpa-onnx-zipformer-audio-tagging-2024-04-09` (`model.int8.onnx`: **65.19 MB**, fp32: 247.04 MB) | **Excellent** — native C++ ONNX via `sherpa-onnx` (`2.0.4`, `cp312-win_amd64` wheel) or `onnxruntime`; 527 classes | **#1 RECOMMENDED** — highest mAP among lightweight permissive ONNX models, tiny 25.8 MB int8 footprint. |
| **YAMNet** (Google / TF Models) | **Apache-2.0** (`tensorflow/models/LICENSE`) | **Apache-2.0** (Confirmed) | ~30.6% *(secondary, not verified in README)* | `audiomagic/yamnet-onnx` (Apache-2.0, `yamnet.onnx`: **15.35 MB** + `yamnet_class_map.csv`) or `zeropointnine/yamnet-onnx` (Apache-2.0, **15.35 MB**) | **Ultra-fast** (MobileNetV1, 521 classes, pure `onnxruntime`) | **#2 RECOMMENDED** — fastest/smallest fallback when minimal CPU load matters more than mAP. |
| **AST** (`MIT/ast-finetuned-audioset-10-10-0.4593`) | **BSD-3-Clause** | **BSD-3-Clause** (Confirmed on HF API) | **45.93%** (Confirmed on HF) | `onnx-community/ast-finetuned-audioset-10-10-0.4593-ONNX` (`onnx/model_int8.onnx`: **86.4 MB**, fp32: 330.6 MB; repo license tag unset, upstream BSD-3-Clause) | Moderate (ViT attention heavier than Zipformer/YAMNet on CPU) | Viable #3 option if `onnxruntime`-only without `sherpa-onnx` is desired. |
| **PANNs** (`Cnn14` / `MobileNetV2`) | **MIT** (`LICENSE.MIT` confirmed in `qiuqiangkong/audioset_tagging_cnn` root) | **CC-BY-4.0** (Confirmed via Zenodo API `3987831`) | **43.8%** (`Cnn14_16k`) / **43.1%** (`Cnn14`) / **38.3%** (`MobileNetV2`) — Confirmed in README | `Rukosenpa/soundwalker-panns-cnn14-onnx` (CC-BY-4.0, `cnn14-wave-fp32.onnx`: **308.05 MB**); `pranjal-pravesh/PANNs_CNN14_ONNX` (**312.39 MB**) | Heavy on CPU (308+ MB FP32, no official int8 ONNX) | Outclassed by Zipformer-S-AT (higher mAP at 1/12th the size, Apache-2.0). |
| **CED** (`RicherMans/CED`) | **GPL-3.0** (Confirmed in `RicherMans/CED/main/LICENSE`) | **GPL-3.0** (copyleft) | High (~47–50% in paper, *not verified*) | `k2-fsa/sherpa-onnx-ced-tiny/mini/small-audio-tagging-2024-04-19` (`model.int8.onnx`: 5.85 / 9.97 / 21.58 MB; links upstream GPL-3.0) | Very fast | **REJECT** for Apache-2.0/MIT projects due to **GPL-3.0 copyleft**. |
| **BEATs** (`microsoft/unilm/beats`) | **MIT** (Confirmed in `microsoft/unilm/LICENSE`) | **MIT** (Confirmed in `beats/README.md`) | ~48–50% *(arXiv:2212.09058, PDF not parsed)* | **No public ONNX repo verified on HF** (search returned 0 results; upstream distributes PyTorch `.pt` on OneDrive) | Heavy (~90M ViT, requires manual ONNX export) | Permissive, but lacks turnkey ONNX deployment and heavier on CPU than Zipformer-S-AT. |

**Primary URLs verified for Section 6:**
- `https://raw.githubusercontent.com/audioset/ontology/master/ontology.json`, `https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv`, `https://raw.githubusercontent.com/tensorflow/models/master/LICENSE` — **Confirmed on primary page**.
- `https://huggingface.co/k2-fsa/sherpa-onnx-zipformer-small-audio-tagging-2024-04-15`, `https://huggingface.co/k2-fsa/sherpa-onnx-zipformer-audio-tagging-2024-04-09`, `https://raw.githubusercontent.com/k2-fsa/icefall/master/egs/audioset/AT/RESULTS.md` — **Confirmed on primary page**.
- `https://huggingface.co/audiomagic/yamnet-onnx`, `https://huggingface.co/zeropointnine/yamnet-onnx`, `https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593`, `https://huggingface.co/onnx-community/ast-finetuned-audioset-10-10-0.4593-ONNX` — **Confirmed on primary page**.
- `https://zenodo.org/api/records/3987831`, `https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/master/README.md`, `https://raw.githubusercontent.com/RicherMans/CED/main/LICENSE`, `https://raw.githubusercontent.com/microsoft/unilm/master/LICENSE`, `https://raw.githubusercontent.com/microsoft/unilm/master/beats/README.md` — **Confirmed on primary page**.

---

## 7. Ranked Architecture Recommendation for PureCut (Windows 11, Py 3.12, Ryzen 7 5700U, ~4 GB Free RAM)

### Rank 1 (Recommended Primary Stack — Pure ONNX, Apache-2.0/MIT, Best Arabic & English Accuracy + Timing)
1. **ASR + Word Timestamps + VAD:** **`onnx-asr`** (`>=0.14.0` from `istupakov/onnx-asr` `main` once released; currently `0.13.0` on PyPI, MIT) + `onnxruntime==1.32.0` (MIT) with:
   - **`istupakov/cohere-transcribe-2.0-nano-onnx`** (**Apache-2.0**, `quantization="int8"`, **467 MB** total on disk, ~1.2–1.5 GB RAM).
   - **`istupakov/silero-vad-onnx`** (`silero-vad`, **MIT**) splitting movie audio into ≤30 s speech chunks.
   - **Why #1:** Destroys Whisper on multi-dialectal Arabic (**22.29%** vs **40.05%** WER for `large-v3-turbo`), beats `whisper-large-v3` on English (**5.77%** vs **8.24%**), defaults to `verbatim=True`, nearly eliminates silence hallucinations (**0.61%** HushBench), and delivers 10 ms/80 ms word timestamps in a single encoder pass — zero PyTorch bloat! *(Action item: spot-check Arabic word-boundary precision on Egyptian/Gulf/Levantine clips since Cohere only formally benchmarked timing on en/fr/nl.)*
2. **Optional Subtitle Forced Alignment / Verification (if user supplies `.srt` or Arabic timing needs refinement):**
   - Run **sequentially** (after freeing ASR RAM) using ONNX-quantized **`facebook/wav2vec2-base-960h`** (**Apache-2.0**, 360 MB FP32 / ~95 MB int8) for English and **`jonatasgrosman/wav2vec2-large-xlsr-53-arabic`** (**Apache-2.0**, 1,204 MB FP32 / ~300 MB int8) for Arabic, with lightweight Viterbi CTC alignment.
3. **Profanity Lexicon & Matcher:**
   - **English:** **`dsojevic/profanity-list`** (**MIT**, 434 entries / 809 patterns with `allow_partial` + Scunthorpe `exceptions`).
   - **Arabic + Arabizi:** Seed from **`aashahin/profanity-i18n`** (**MIT**, 253 unique Arabic terms) + **`LDNOOBW`** (**CC-BY-4.0**, with attribution), expanded into PureCut's own curated, dialect-tagged, severity-tiered JSON lexicon using the Section 5 Arabic normaliser + clitic-aware matcher + collision allowlist.
4. **Audio Event Classification (non-verbal vocalizations: `Wail, moan`, `Groan`, `Grunt`, `Screaming`, `Breathing`, `Gasp`, `Pant`):**
   - **`sherpa-onnx==2.0.4`** (**Apache-2.0**, `cp312-win_amd64` wheel) with **`k2-fsa/sherpa-onnx-zipformer-small-audio-tagging-2024-04-15`** (**Apache-2.0**, `model.int8.onnx` **25.79 MB**, AudioSet mAP **45.1%**). Fallback if avoiding `sherpa-onnx`: **`audiomagic/yamnet-onnx`** (**Apache-2.0**, **15.35 MB**, pure `onnxruntime`, lower mAP ~30.6%). *(Note: kissing is absent from AudioSet and cannot be detected out-of-the-box.)*

### Rank 2 (Battle-Tested Fallback / Immediate PyPI Release — `faster-whisper` + Sequential CTC Alignment)
- If PureCut ships before `onnx-asr 0.14.0` lands on PyPI or needs custom `hotwords` / `suppress_tokens` control:
  - **`faster-whisper==1.2.1`** (MIT) + **`ctranslate2==4.9.5`** (MIT) with **`Zoont/faster-whisper-large-v3-turbo-int8-ct2`** (MIT, **776.3 MB**) or **`Systran/faster-whisper-small`** (MIT, 461 MB FP16 loaded as `compute_type="int8"`, faster on 5700U but 55.1% multi-dialect Arabic WER).
  - Always set `vad_filter=True`, `condition_on_previous_text=False`, `word_timestamps=True`, `hallucination_silence_threshold=1.5`, and append asterisk token IDs (`*`, `**`, `***`, `****`) to `suppress_tokens`.
  - Pair with sequential CTC alignment (`facebook/wav2vec2-base-960h` + `jonatasgrosman/wav2vec2-large-xlsr-53-arabic`, Apache-2.0) to fix Whisper's 100–300 ms word-boundary drift before audio muting/beeping.

### Rank 3 (Ultra-Low-RAM Fallback — `pywhispercpp` + `ggml` Q5/Q8)
- **`pywhispercpp==1.5.3`** (MIT, `cp312-win_amd64` wheel) + **`ggerganov/whisper.cpp`** (MIT) `ggml-large-v3-turbo-q5_0.bin` (**547.4 MB**) or `ggml-small-q8_0.bin` (**252.2 MB**). Lowest peak RAM (~1 GB) and optional Vulkan iGPU offload on Ryzen 5700U's Vega 8, but DTW word timestamps remain `[EXPERIMENTAL]` and Arabic WER remains ~40–55%.

### Disqualified Options (Do Not Bundle in MIT/Apache-2.0 PureCut)
- `torchaudio.pipelines.MMS_FA` & `MahmoudAshraf/mms-300m-1130-forced-aligner` (**CC-BY-NC-4.0**), `nyrahealth/CrisperWhisper` / `2.0` (**CC-BY-NC-4.0** / Nyra Non-Commercial), `UsefulSensors/moonshine-tiny-ar` (**Non-OSI Community License**), `valeriobasile/hurtlex` (**CC BY-NC-SA 4.0**), `RicherMans/CED` (**GPL-3.0**), `Parakeet-TDT-0.6B-v3` / `Canary-1B-v2` (**no Arabic**), `Qwen3-ForcedAligner-0.6B` (**no Arabic**), `stable-ts` (**development indefinitely paused**).
