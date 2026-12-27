# Research Report 05: Profanity-Filtering Video Tools and CPU Forced Alignment

Date: 2026-12-27
Scope: Read-only audit of `bleeparr_CLI` (commit `ced7b37`, highest priority), `cleanaar` (commit `d901868`), `profanity-filter` (commit `80642ee`), and Bowdler (`https://bowdler.dev/` / `https://bowdler.app/`), compared against PureCut (`src/purecut/core/lexicon.py`, `src/purecut/lexicon/*.json`, `src/purecut/editors/audio.py`, `src/purecut/editors/subtitles.py`, `src/purecut/core/planner.py`). Also evaluates PyTorch-free CPU forced alignment (ONNX Runtime / CTranslate2) for English and Arabic.

Notes on conventions:
- All profanities in prose and code excerpts are masked (for example `f***`, `s***`).
- Statements not explicitly stated in a source are marked `[Inference]`. Missing details are marked `not found`.
- All URLs listed in this report were directly fetched during this research session.

---

## Executive Comparison vs PureCut

PureCut already outperforms all three open-source repositories in lexicon normalization, context-aware matching, multilingual support (English, Arabic dialects, Arabizi), audio rendering (sample-accurate PCM streaming, synthesized spectral room tone, raised-cosine fades, center-channel surround attenuation, codec preservation), subtitle handling (Windows-1256 detection, ASS/SRT tag preservation, timeline remapping), and neighbor-aware word padding.

The main areas where PureCut can still learn from these projects are:
1. **Tiered ASR + subtitle cross-check / fallback workflow** (`bleeparr_CLI`, `profanity-filter` hybrid mode): extracting short audio windows around subtitle hits, running a fast Whisper pass first, escalating missed clips to a larger Whisper model, and falling back cleanly when ASR misses a word.
2. **Dialog-enhancement pre-filtering + VAD threshold tuning + overstretched single-word span clamping** (`profanity-filter`): band-pass (`200-3500 Hz`) + `dynaudnorm` before ASR on music-heavy films, `vad_filter=True` with lower threshold (`0.30`), WPM sanity check, and clamping pathological Whisper word durations (`<= 1.0 s`) to stop clean speech from being muted.
3. **MKV audio sync awareness (`FLAC` vs `AAC` priming skew)** (`profanity-filter`) and **clean-track-as-default + preserve-original-audio option** (`cleanaar`).
4. **Hardware encoder real-frame probing and Pascal GPU `int8`/`float32` compute-type guard** (`profanity-filter`, `cleanaar`).
5. **CPU ONNX forced alignment without PyTorch**: no turnkey English+Arabic Python library exists with both clean licensing and zero PyTorch, but PureCut can combine its existing `onnxruntime` dependency with Apache-2.0 CTC ONNX models (`facebook/omniASR-CTC-300M` via `sherpa-onnx` export, or language-specific `wav2vec2` ONNX models) plus a small pure-NumPy CTC Viterbi aligner.

---

## 1. `bleeparr_CLI` (Highest Priority)

- Repository: `https://github.com/davidpeele/bleeparr_CLI`
- Local clone: `.tools/repos/bleeparr_CLI` (commit `ced7b37`, single script `bleeparr.py`, 789 lines)

### 1.1 Licence

- **LICENSE file in repo**: Not found (no `LICENSE` or `COPYING` file exists in commit `ced7b37`).
- **GitHub repository metadata** (`https://api.github.com/repos/davidpeele/bleeparr_CLI`): `"license": null`.
- **README statement** (`bleeparr_CLI/README.md:202-204`):
  ```markdown
  ## 📄 License

  MIT License. Use it, fork it, improve it.
  ```
- **Other repositories by author `davidpeele`** (`https://api.github.com/users/davidpeele/repos?per_page=100`):
  - `davidpeele/bleeparr` (newer successor web/Sonarr/Radarr project, pushed 2026-12-02): explicit `MIT` `LICENSE` file (`Copyright (c) 2026 Bleeparr contributors`).
  - `davidpeele/jw-scene-switcher`: `MIT`.
  - `davidpeele/KHVideoSwitcher`: `MIT`.
  - `davidpeele/requestrr`: `MIT`.
  - `davidpeele/sms-download-page`: `null`.
- **What is and is not permitted**:
  - `[Inference]` Under copyright law, `README.md:202-204` is an explicit statement of intent to license under MIT, reinforced by the author's MIT `LICENSE` file on the successor repo `davidpeele/bleeparr`. However, because `bleeparr_CLI` lacks the full MIT license text and copyright notice in a `LICENSE` file, verbatim copying of code from `bleeparr_CLI` carries minor legal ambiguity for strict compliance checks (you have no canonical copyright notice to reproduce).
  - **Permitted safely without ambiguity**: Reading the code and re-implementing ideas/algorithms independently in PureCut (algorithms and workflows are not copyrightable).
  - **Copying code directly**: Should be avoided unless a clear copyright/MIT confirmation is obtained, or the author adds a `LICENSE` file. (Given `bleeparr.py`'s severe bugs, PureCut should not copy its code anyway.)

### 1.2 Architecture and Dependencies

Single monolithic Python CLI script (`bleeparr.py`, 789 lines) plus a sample shell watcher (`bleeparr_monitor.sh`, 39 lines), `install.sh`, `requirements.txt`, `swears.txt`, and an uninspected `bleeparr.zip`.

- **Dependencies** (`bleeparr_CLI/requirements.txt:1-6`):
  - `faster-whisper` (ASR)
  - `srt` (SRT parsing)
  - `subliminal` and `babelfish` (online subtitle download fallback)
  - `ffmpeg-python` (listed, unused in `bleeparr.py`)
  - `python-dotenv` (listed, unused in `bleeparr.py`)
  - System binary: `ffmpeg` / `ffprobe` (`install.sh:10`).
- **Pipeline flow** (`bleeparr.py:631-789`):
  1. Load `swears.txt` relative to script directory (`bleeparr.py:233-237`).
  2. Resolve subtitle file: explicit `--subtitle` -> sidecar `.srt`/`.hi.srt` -> embedded text subtitle extracted via `ffprobe`/`ffmpeg` -> online download via `subliminal` (`bleeparr.py:254-322`). Exits with code 1 if no subtitle exists (`bleeparr.py:645-647`).
  3. Scan SRT cues for exact word hits (`bleeparr.py:325-341`).
  4. Split video audio at every bad subtitle's start/end into 16 kHz mono WAV clips using FFmpeg's segment muxer, optionally boost volume by `+6 dB` (`bleeparr.py:343-414`).
  5. Run tiered Whisper (`small.en` on all clips, then `medium.en` on missed clips) (`bleeparr.py:416-477`, `695-715`).
  6. Merge Whisper word hits with full-subtitle fallback (`FSM`) if any expected word in a clip was missed (`bleeparr.py:479-535`).
  7. Convert clip-relative Whisper timestamps to absolute video timestamps (`bleeparr.py:724-728`) and invoke FFmpeg to mute or beep (`bleeparr.py:537-620`).

### 1.3 Profanity Detection

- **Word list**: `swears.txt` (9 lines) is only a placeholder stub with prose instructions and 4 mild example words (`darn`, `poop`, `shoot`, `phooy`), pointing users to `mmguero/cleanvid`'s `swears.txt` (`swears.txt:1-9`). `load_swears()` (`bleeparr.py:233-237`) loads every non-empty line literally into a `set` without lowercasing or skipping comments.
- **Matching method**:
  - Subtitles (`bleeparr.py:332-333`): `words = re.findall(r'\w+', sub.content.lower())`; `bad_words = set(words) & swears`. Exact single-word token intersection only.
  - Whisper output (`bleeparr.py:430-431`, `463-464`): `w = wi.word.strip().lower()`; `if w in swears:`. Does not strip punctuation.
  - Fuzzy matching (`bleeparr.py:239-243`, `494-498`): `difflib.SequenceMatcher(None, a, b).ratio() >= 0.8`, used only when comparing expected subtitle words against already-accepted Whisper hits during merge.
- **False-positive handling**: None (no allowlist, no context rules).
- **Multi-word phrases**: Not supported (`\w+` splits phrases into single words; Whisper checks one token at a time).
- **Languages**: Subtitle selection supports `--subtitle-lang` (default `eng`, `bleeparr.py:76-80`), but Whisper models are hardcoded to English-only `small.en` and `medium.en` (`bleeparr.py:421`, `452`).
- **Speech recognition options**: `WhisperModel("small.en", device="cpu", compute_type="int8")` and `WhisperModel("medium.en", device="cpu", compute_type="int8")`, `model.transcribe(path, beam_size=5, word_timestamps=True)` (`bleeparr.py:421-427`, `452-460`). No VAD filter, no `condition_on_previous_text=False`.
- **Forced alignment**: None (uses `faster-whisper` word timestamps directly).
- **Word timing, padding, merging**:
  - Default pre/post padding: `--pre-buffer 100` ms, `--post-buffer 100` ms (`bleeparr.py:67-68`).
  - No interval merging: overlapping or adjacent hits stay separate and generate stacked FFmpeg filters (`bleeparr.py:552-586`, `598-602`).

Short excerpt (`bleeparr.py:487-524`, profanities masked):
```python
    detected_map = defaultdict(list)
    for b in whisper_bad_words:
        detected_map[b["clip_number"]].append(b)

    for idx, sec in enumerate(subtitle_bad_sections):
        expected = set(sec["words"])
        heard    = [b["word"] for b in detected_map.get(idx, [])]
        matched = set()
        for exp in expected:
            for h in heard:
                if h == exp or fuzzy_match(exp, h):
                    matched.add(exp)
                    break
        if matched == expected and expected:
            for b in detected_map[idx]:
                mute_segments.append({"start": b["start"], "end": b["end"], ...})
        else:
            if fallback_enabled:
                mute_segments.append({"start": sec["start"], "end": sec["end"], ..., "fallback": True})
```

### 1.4 Subtitle Use

- **Subtitle-first strategy**: Strictly subtitle-driven. If no external, embedded, or downloaded SRT is available, the tool aborts (`bleeparr.py:645-647`). If the subtitle has zero bad words, Whisper and FFmpeg are skipped completely (`bleeparr.py:652-669`).
- **Embedded subtitle extraction** (`bleeparr.py:153-209`): Probes subtitle streams via `ffprobe`, filters text codecs (`subrip`, `ass`, `ssa`, `mov_text`, `webvtt`), prefers `--subtitle-lang`, converts selected stream to SRT in a temp directory.
- **Subtitle/audio cross-check and fallback**: For each bad subtitle cue, runs `small.en` (`S`), escalates misses to `medium.en` (`M`), and if *any* expected bad word in that cue is still unmatched, replaces word-level hits with the entire subtitle cue span (`FSM`, `bleeparr.py:500-531`). Configurable via `--bleeptool` (`S`, `S-M`, `S-M-FSM`, `FSM`, `bleeparr.py:58-66`).
- **Subtitle masking and re-timing**: None. Bleeparr never masks or writes cleaned subtitles.

### 1.5 Audio Editing

- **FFmpeg filters** (`bleeparr.py:546-604`):
  - Mute mode: chained `-af "volume=enable='between(t,start,end)':volume=0,..."` with `-c:v copy` (`bleeparr.py:598-604`).
  - Beep mode: chained `[a0]volume=enable='between(...)':volume=0[muted0]` plus one `aevalsrc=sin(2*PI*1000*t):d={duration}:s=44100` and `adelay={delay_ms}|{delay_ms}` per hit, combined via `amix=inputs={N+1}:duration=longest[outa]` (`bleeparr.py:547-595`).
- **Multichannel / center-channel handling**: None. `adelay={delay_ms}|{delay_ms}` assumes 2-channel stereo (`bleeparr.py:582`).
- **Codec, metadata, track preservation**:
  - Always writes `.mkv` (`bleeparr.py:544`).
  - Beep mode maps only `-map 0:v -map "[outa]"` with `-c:v copy -c:a aac` (drops secondary audio tracks, all subtitles, chapters, attachments; default AAC bitrate).
  - Mute mode omits `-map 0`, keeping only FFmpeg's default single stream per type and re-encoding audio with FFmpeg's default MKV codec.

Short excerpt (`bleeparr.py:572-595`):
```python
        for i, m in enumerate(mute_points):
            start = max(0, m["start"] - (pre_buffer_ms / 1000.0))
            end = m["end"] + (post_buffer_ms / 1000.0)
            duration = end - start
            delay_ms = int(start * 1000)
            filter_parts.append(f"aevalsrc=sin(2*PI*1000*t):d={duration}:s=44100[beep{i}]")
            filter_parts.append(f"[beep{i}]adelay={delay_ms}|{delay_ms}[dbeep{i}]")
            beep_labels.append(f"[dbeep{i}]")
        all_inputs = f"[{current_label}]" + "".join(beep_labels)
        filter_parts.append(f"{all_inputs}amix=inputs={len(beep_labels)+1}:duration=longest[outa]")
```

### 1.6 Tests and Benchmarks

- **Tests**: None found.
- **Benchmarks**: None found.

### 1.7 Performance and Hardware

- CPU-only (`device="cpu"`, `compute_type="int8"` hardcoded at `bleeparr.py:421`, `452`). No GPU, CUDA, OpenVINO, or thread-count options.
- Performance optimization relies solely on subtitle-first clip extraction so Whisper only transcribes seconds of audio instead of a full movie (`bleeparr.py:343-414`).

### 1.8 Bugs and Weaknesses PureCut Should Avoid

1. **README contradicts code on `shell=True` (command injection)**: `README.md:9-10` claims all `shell=True` calls were removed, yet `bleeparr.py:372`, `413`, and `607` still invoke `subprocess.run(..., shell=True)` with unescaped filename interpolation.
2. **Broken segment-muxer indexing causes silent timestamp corruption (`bleeparr.py:356-393`)**: Deduplicating all `start`/`end` times with `set(times)` and taking even segments `2 * (i + 1)` breaks whenever a cue starts at `0.0`, two bad cues touch (`end1 == start2`), or cues overlap. Worse, `%02d` clips sort lexicographically (`clip_100.wav` before `clip_11.wav`), shifting every subsequent clip onto the wrong subtitle's base offset (`bleeparr.py:725-728`).
3. **Default `--beep` silently drops all fallback mutes (`bleeparr.py:96, 741-756`)**: `--beep` sets `beep_mode = 'words'`, which filters `selected_mutes = whisper_mutes`, completely discarding `subtitle_mutes` so missed profanities go uncensored. Similarly, `--beep-mode segments` discards all Whisper word hits.
4. **`amix` without `normalize=0` destroys soundtrack volume (`bleeparr.py:587`)**: With `N` beeps, `amix=inputs=N+1` scales the movie soundtrack by `1/(N+1)` (quiet movie becomes almost silent after 20+ hits).
5. **Sorting before offset conversion (`bleeparr.py:534` vs `725-728`)**: `mute_segments.sort()` runs while Whisper hits are clip-relative (`0.5s`) and fallbacks are absolute (`1200.0s`), scrambling chronological order.
6. **Punctuation breaks Whisper word matching (`bleeparr.py:430, 463`)**: `wi.word.strip().lower()` leaves commas/periods/exclamation marks attached, causing misses on `f***!` or `s***,`.
7. **Fuzzy matching is mostly dead code (`bleeparr.py:431, 495-498`)**: Whisper hits are pre-filtered by exact membership in `swears`, so fuzzy match only fires when two distinct variants are both in `swears.txt`.
8. **Destructive side effects**: Renames the original input video in place when no swears are found even without `--delete-original` (`bleeparr.py:660-662`); `--no-keep-subs` deletes user-supplied `--subtitle` files (`bleeparr.py:765-767`); leaked `bleeparr_embeds_*` temp directories (`bleeparr.py:194`); CLI flag mismatch (`README.md:38` says `--keep-clips`, code uses `--retain-clips` at `bleeparr.py:48`).

---

## 2. `cleanaar` (Cleanarr)

- Repository: `https://github.com/chadpriddle/cleanaar` (README title: `Cleanarr`)
- Local clone: `.tools/repos/cleanaar` (commit `d901868`, single script `cleanarr.py`, 316 lines)

### 2.1 Licence

- **MIT License** (`cleanaar/LICENSE:1-21`, `Copyright (c) 2026 Cleanarr contributors`), confirmed in `cleanaar/README.md:187-189`.
- Permits commercial/non-commercial use, modification, and redistribution with copyright and license notice preserved.

### 2.2 Architecture and Dependencies

Dockerized folder-watching daemon (`cleanarr.py`, 316 lines) that polls `/watch` for stable `.mkv` files, transcribes full audio with `faster-whisper`, writes a muted AAC audio track as track 0 alongside original streams, archives the original MKV, and saves a `.cleanarr.json` report.

- **Dependencies** (`cleanaar/requirements.txt:1-3`, `Dockerfile:1-21`):
  - `faster-whisper==1.1.1`
  - `ctranslate2==4.4.0`
  - `requests>=2.31,<3` (unused in `cleanarr.py`)
  - System: `ffmpeg`, Python 3.12 (`python:3.12-slim` for CPU, `nvidia/cuda:12.2.2-cudnn8-runtime-ubuntu22.04` for GPU in `compose.gpu.yaml:4`).

### 2.3 Profanity Detection

- **Word list**: `config/profanity.txt` contains 88 single English words (exact, case-insensitive, `#` comments supported, `cleanarr.py:44-52`).
- **Matching method** (`cleanarr.py:66-67`, `146-147`):
  ```python
  def normalize(word):
      return re.sub(r"[^a-z0-9']", "", word.lower()).strip("'")
  ```
  Exact membership check (`cleaned in BAD_WORDS`).
- **False-positive handling**: Exact-word matching avoids substring hits (`a**` vs `class`, `README.md:114`), but no context or allowlist rules exist for ambiguous words in its default list (`sex`, `sexy`, `h***`, `suck`, `sucks`, `t**`, `c***`, `d***`, `a**`, `p****`, `p****`).
- **Multi-word phrases**: Not supported (listed on roadmap, `README.md:174`).
- **Languages**: `CLEANARR_LANGUAGE` env var (default `en`, `cleanarr.py:22`), but `normalize()` strips all non-ASCII letters (`[^a-z0-9']`), making Arabic and other non-Latin scripts completely unusable.
- **Speech recognition options** (`cleanarr.py:118-125`):
  ```python
  segments, info = model.transcribe(
      str(source),
      language=LANGUAGE,
      beam_size=5,
      vad_filter=True,
      word_timestamps=True,
      condition_on_previous_text=False,
  )
  ```
  Default model: `medium.en` (`cleanarr.py:19`), `int8` on CPU (`cleanarr.py:21`), `int8_float32` on CUDA (`compose.gpu.yaml:8`).
- **Forced alignment**: None.
- **Word timing, padding, merging**:
  - Asymmetric padding defaults: `PAD_BEFORE = 0.10` s, `PAD_AFTER = 0.18` s (`cleanarr.py:26-27`).
  - Merging (`cleanarr.py:103-113`): Merges intervals separated by `<= 0.08` s.

### 2.4 Subtitle Use

- **Subtitle-first / cross-check / fallback**: None (listed on roadmap, `README.md:176`).
- **Subtitle masking and re-timing**: None. Embedded subtitles are blindly stream-copied uncensored (`-map 0:s? -c copy`, `cleanarr.py:185-187`).

### 2.5 Audio Editing

- **FFmpeg filter** (`cleanarr.py:165-177`):
  ```python
  def mute_expression(intervals):
      return "+".join(f"between(t\\,{a:.3f}\\,{b:.3f})" for a, b in intervals)
  ...
  filter_graph = f"[0:a:0]volume='if(gt({expr}\\,0)\\,0\\,1)':eval=frame[clean]"
  ```
- **Bleep vs mute**: Mute only (hard zero-gain step, no fades, no room tone, no beep).
- **Multichannel / center-channel handling**: None (mutes all channels of `0:a:0` equally).
- **Codec, metadata, track preservation** (`cleanarr.py:178-203`):
  - Creates a new clean track from `0:a:0` encoded as `aac` at hardcoded `384k`, titled `"English - Clean (AI, Muted)"`, tagged `language=eng`, set as `disposition:a:0 default`.
  - Optionally preserves all original audio tracks (`-map 0:a?`), copies video (`-map 0:v?`), subtitles (`-map 0:s?`), attachments (`-map 0:t?`), metadata (`-map_metadata 0`), and chapters (`-map_chapters 0`).
  - Writes to `.partial.mkv` and atomically renames on success (`cleanarr.py:170, 224`), parsing `-progress pipe:1` for percentage logs (`cleanarr.py:201-218`).

### 2.6 Tests and Benchmarks

- **Tests**: None found (listed on roadmap, `README.md:182`).
- **Benchmarks**: No formal benchmark. `README.md:149` shows one illustrative log line (`media 00:35:42/01:29:15 | elapsed 00:05:15 | 6.8x realtime`) without specifying hardware or model.

### 2.7 Performance and Hardware

- CPU (`int8`, `compose.yaml:16`) and NVIDIA CUDA (`int8_float32` default in `compose.gpu.yaml:8`, chosen for older GPUs without fast `int8_float16`, `README.md:77`).
- No OpenVINO or hardware video encoder (video is stream-copied).

### 2.8 Bugs and Weaknesses PureCut Should Avoid

1. **Unbounded FFmpeg expression**: Putting all intervals into one `between(...) + between(...)` string hits FFmpeg's filter expression limit on profanity-heavy films (`cleanarr.py:165-177`).
2. **Duplicate `default` audio disposition**: When `PRESERVE_ORIGINAL_AUDIO=true`, `cleanarr.py:182-192` sets `-disposition:a:0 default` on the clean track without clearing `default` on the copied original track (`a:1`), leaving two default audio tracks.
3. **Uncensored subtitles and secondary audio tracks**: Leaves embedded subtitles and non-primary audio tracks uncensored.
4. **ASCII-only normalization**: `re.sub(r"[^a-z0-9']", "", ...)` breaks Arabic and all non-Latin scripts (`cleanarr.py:67`).
5. **Hardcoded `384k` AAC and `language=eng`**: Degrades lossless/7.1 surround tracks and mislabels non-English tracks (`cleanarr.py:188-190`).
6. **Hard clicks at mute boundaries**: `eval=frame` zero-gain toggle has no fade ramp and quantizes edges to audio frame boundaries.

---

## 3. `profanity-filter`

- Repository: `https://github.com/adeel-raza/profanity-filter`
- Local clone: `.tools/repos/profanity-filter` (commit `80642ee`, release `1.2.0` per `CHANGELOG.md:21`)

### 3.1 Licence

- **MIT License** (`profanity-filter/LICENSE:1-23`, `Copyright (c) 2026 Adeel Raza`), also declared in `README.md:21`.
- Permits commercial/non-commercial use, modification, and redistribution with copyright and license notice preserved.

### 3.2 Architecture and Dependencies

Modular Python CLI (`clean.py`, 477 lines) + Gradio web UI (`app.py`, `gradio_app.py`) + Flask web UI (`web_app.py`), with separate modules for word lists (`profanity_words.py`, `profanity_words.csv`), faster-whisper detection (`audio_profanity_detector_fast.py`, 691 lines), optional OpenVINO Intel GPU backend (`openvino_whisper_backend.py`, 272 lines; `intel_gpu_probe.py`, 150 lines), hybrid subtitle+audio detection (`hybrid_profanity_detector.py`, 137 lines), timestamp merging (`timestamp_merger.py`, 79 lines), FFmpeg cutting/muting (`video_cutter.py`, 887 lines), subtitle cleaning/re-timing (`subtitle_processor.py`, 710 lines), and subtitle generation (`generate_subtitles.py`, 266 lines). Legacy PyTorch `openai-whisper` module (`audio_profanity_detector.py`) remains in the repo but is unused by `clean.py`.

- **Core dependencies** (`profanity-filter/requirements.txt:1-6`):
  - `faster-whisper>=1.2.1`
  - `av>=11,<19` (pinned `<19` because PyAV 19 removed `metadata_errors=` passed by `faster-whisper 1.2.1`)
  - `numpy>=1.24.0`
  - `yt-dlp>=2024.0.0`
  - System: `ffmpeg`, `ffprobe`.
- **Optional Intel GPU dependencies** (`requirements-intel.txt:16-20`): `openvino>=2025.2.0`, `openvino-genai>=2025.2.0`, `openvino-tokenizers>=2025.2.0`, `huggingface_hub>=0.20.0`.

### 3.3 Profanity Detection

- **Word lists**:
  - `profanity_words.csv`: 1,061 unique comma-separated entries (hardcoded fallback in `profanity_words.py:14-213`).
  - `profanity_words_optional_soft.csv`: 153 optional soft/romance terms (not loaded by default).
  - `RELIGIOUS_PROFANITY_WORDS`: 19 optional terms gated by `--include-religious` (`profanity_words.py:271-277`).
- **Matching method**:
  - Audio (`audio_profanity_detector_fast.py:322-386`): Three passes over Whisper words after `word.strip().lower().rstrip('.,!?;:')`: (1) single-word exact set lookup + `should_filter_word()`, (2) adjacent 2-word exact phrase lookup, (3) hardcoded `phrase_completions` dictionary looking up to 2 words ahead within `0.5 s` (`lines 354-385`).
  - Subtitles (`subtitle_processor.py:203-227`): Regex `\b...\b` search for 5 hardcoded multi-word phrases followed by every word in `PROFANITY_WORDS`.
- **False-positive handling**: Minimal. Only 2 word groups (`swallow`/`swallower`/`swalow` and `dirty`) have context rules checking a `+/- 5` word window (`profanity_words.py:217-244`; `audio_profanity_detector_fast.py:466-474`). Many innocent English words in the 1,061-word CSV have no context guard (`breast`, `butt`, `screw`, `suck`, `jerk`, `dumb`, `moron`, `cumquat`, `fingerfood`, `c***fight`, `p****cat`, `trojan`, `tampon`, `snot`, `puke`, etc.).
- **Multi-word phrases**: Supported via 2-word combinations in CSV and hardcoded `phrase_completions` (`audio_profanity_detector_fast.py:337-385`).
- **Languages**: Hardcoded English (`language='en'` in `audio_profanity_detector_fast.py:451`, `language='<|en|>'` in `openvino_whisper_backend.py:52`). No Arabic or Arabizi support.
- **Speech recognition options** (`audio_profanity_detector_fast.py:249-256`, `436-464`):
  - Dialog enhancement pre-filter (default ON): `highpass=f=200,lowpass=f=3500,dynaudnorm=f=75,volume=1.3` (`line 250`).
  - Default model: `base`, auto-upgrades one step (`tiny -> base -> small -> medium -> large`) if transcript WPM `< 50.0` (`clean.py:98-102`, `audio_profanity_detector_fast.py:293-309`).
  - Whisper kwargs: `beam_size=5`, `word_timestamps=True`, `language='en'`, `vad_filter=True`, `vad_parameters={'threshold': 0.30}` (`audio_profanity_detector_fast.py:448-456`).
- **Forced alignment**: None.
- **Word timing, padding, merging**:
  - **Single-word duration clamp** (`audio_profanity_detector_fast.py:42`, `458-464`): Caps any single word span at `1.0 s` by keeping `end` and pulling `start = end - 1.0`, preventing Whisper from muting long silences before a word.
  - Padding: Fixed `0.15 s` before and after each audio hit (`audio_profanity_detector_fast.py:329-334`), plus optional `--expand-pad` (default `0.0`, `clean.py:78-79`).
  - Merging: First merges nearby audio hits within `--phrase-gap` (default `1.5 s`, `audio_profanity_detector_fast.py:667-691`), then merges again via `TimestampMerger` with `--merge-gap` (default `0.06 s`, `clean.py:76-77, 250-260`).

Short excerpt (`audio_profanity_detector_fast.py:448-464`):
```python
        return {
            'beam_size': 5,
            'word_timestamps': word_timestamps,
            'language': 'en',
            'vad_filter': True,
            'vad_parameters': {
                'threshold': 0.30,
            },
        }

    @classmethod
    def _clamp_word_span(cls, start: float, end: float) -> Tuple[float, float]:
        """Keep the word end and pull an overstretched start forward."""
        if end <= start:
            return start, end
        max_dur = cls._MAX_SINGLE_WORD_DURATION
        if (end - start) > max_dur:
            start = end - max_dur
        return max(0.0, start), end
```

### 3.4 Subtitle Use

- **Modes** (`clean.py:67-105`):
  - Default: full audio transcription; sidecar `.srt`/`.vtt` is used only for output subtitle cleaning.
  - `--use-subs-detection`: cue-level removal from SRT/VTT (optional `--srt-window` around cue center, `subtitle_processor.py:231-244`).
  - `--hybrid` (`hybrid_profanity_detector.py:46-137`): scans SRT for candidate cues, extracts `[start - 1.0s, end + 1.0s]` audio windows with FFmpeg `-ss ... -t ...`, transcribes each window with `faster-whisper` for word-level timestamps, and keeps the full subtitle cue if window ASR finds nothing; falls back to full-audio ASR only if the subtitle file yields zero candidates.
- **Generated subtitles without `--subs`** (`clean.py:21-57`, `generate_subtitles.py:22-66`): Builds SRT cues directly from Step 1's original-timeline Whisper word timestamps (`write_srt_from_words`, breaking on `gap > 0.75 s`, `span > 6.0 s`, `>= 14` words, or sentence punctuation), then cleans profanity and shifts timestamps only in cut mode. Explicitly avoids re-transcribing the edited video (`clean.py:32-33`, `CHANGELOG.md:30-33`).
- **Subtitle cleaning and re-timing** (`subtitle_processor.py:69-119`, `281-565`):
  - Encoding reader (`read_subtitle_text`, `lines 21-51`) handles UTF-16 BOM, BOM-less UTF-16 (NUL-byte heuristic), UTF-8-sig, UTF-8, cp1252, latin-1 (no Windows-1256 Arabic).
  - Deletes profanity words instead of masking (`re.sub(pattern, '', ...)` at `line 321`).
  - Strips HTML/VTT tags (`lines 163-176`).
  - Clips overlapping cues (keeps whole cue if `<40%` overlaps a cut, else splits keeping parts `>= 0.2 s`, `lines 345-417`) and maps timestamps past cuts (`lines 464-530`).
  - Optionally muxes cleaned SRT back into MP4 (`mov_text`) or MKV (`copy`, `clean.py:451-472`).

### 3.5 Audio Editing

- **Default mode (video cut)**: Re-encodes video and audio in a single `filter_complex` pass using `trim`/`atrim` + `setpts`/`asetpts` + `concat` (`video_cutter.py:806-845`).
- **Mute-only mode (`--mute-only`)**:
  - Copies video (`-c:v copy`), preserves primary audio channels/sample rate, uses `volume=0:enable='between(t,a,b)+...'` (`video_cutter.py:137-166`).
  - **Chunked mute for `> 99` intervals** (`video_cutter.py:106-110`, `209-275`): Extracts `0:a:0` to temp PCM WAV, runs sequential audio-only mute passes in chunks of 99 `between()` terms, then muxes back with stream-copied video.
  - **MKV/WebM A/V sync fix** (`video_cutter.py:362-383`, `CHANGELOG.md:26-29`): Encodes muted audio as **FLAC** in `.mkv`/`.webm` (avoiding ~20 ms AAC priming drift against stream-copied video) and **AAC** in `.mp4`/`.mov` (where edit lists preserve sync).
- **Bleep vs mute**: Mute (or video cut) only; no beep mode, no fades, no room tone.
- **Multichannel / center-channel handling**: Preserves channel count (`-ac`), sample rate (`-ar`), and bitrate (`160k-640k`) on `0:a:0` (`video_cutter.py:424-445`), but mutes all channels equally (no center-channel targeting).
- **Metadata / track preservation**: Mute-only maps only `0:v:0?`, `0:a:0?`, `0:s?` (retrying without `0:s?` on failure, `video_cutter.py:173-199`); drops secondary audio tracks, chapters, and attachments. Cut mode drops all subtitles, secondary audio, chapters, and metadata (`video_cutter.py:825-835`).

Short excerpt (`video_cutter.py:362-383`):
```python
    def _build_mute_audio_encode_args(
        self, audio_info: Dict[str, Optional[object]], container_suffix: str,
    ) -> List[str]:
        """MP4: AAC (edit lists keep sync). MKV/WebM: FLAC (no AAC priming skew)."""
        suffix = (container_suffix or '').lower()
        channels = audio_info.get('channels')
        sample_rate = audio_info.get('sample_rate')
        if suffix in {'.mkv', '.webm'}:
            args = ['-c:a', 'flac']
            if isinstance(channels, int) and channels > 0:
                args.extend(['-ac', str(channels)])
            if isinstance(sample_rate, int) and sample_rate > 0:
                args.extend(['-ar', str(sample_rate)])
            return args
        return self._build_audio_encode_args(audio_info)
```

### 3.6 Tests and Benchmarks

- **Automated tests**: None found (no test directory or test scripts in commit `80642ee`).
- **Documented benchmarks** (reported in prose/tables in `README.md`, `CHANGELOG.md`, `CHANGELOG_OPTIMIZED.md`):
  1. **CPU laptop vs Quadro P2000 GPU on identical 12.012 s clip** (1918x802, SHA-256 `e0848fc3...`, `README.md:346-363`):
     - Full `clean.py` wall clock: `16.14 s` (CPU `int8` + `libx264`) vs `10.30 s` (CUDA `int8` + `h264_nvenc`).
     - Transcription: `1.0 s` (`12.6x` realtime) vs `0.5 s` (`22.6x` realtime).
     - Identical cut encode (`2.15-5.37 s` removed): `8.97 s` vs `2.46 s`.
     - SSIM / PSNR on first 2 s kept: `0.9948` / `52.1 dB` (CPU, `3.7 MB`) vs `0.9967` / `54.4 dB` (NVENC, `6.3 MB`).
     - Pre-VAD-fix single-word bug on CPU: `2.15-5.37 s` (`3.22 s` over-cut) vs GPU `4.83-5.37 s` (`0.54 s`).
  2. **Three-clip VAD + six-clip context validation** (`README.md:378-395`): Mean full cut job on three 12 s clips: `~20.5 s` (CPU) vs `~8.5 s` (Quadro P2000); both passed all known hard targets and left ambiguous phrases untouched after VAD tuning + `1.0 s` clamp.
  3. **Mute vs cut speed on ~53-minute GPU run** (`README.md:771-775`): `~167 s` (`--mute-only`) vs `~347 s` (cut).
  4. **Argo (129 min) anecdotal comparison** (`README.md:567-570`): Old `tiny` model without dialog enhancement caught `0` segments; `base` + dialog enhancement caught `38` segments (`0.46 min` removed).
  5. **3.1-minute sample optimization test** (`CHANGELOG_OPTIMIZED.md:83-90`): `187.8 s` -> `108.2 s` total (transcription `28.0 s` -> `23.3 s`, video cutting `146.7 s` -> `80.2 s`, `16` segments in both).
  6. **v1.2.0 sync verification** (`CHANGELOG.md:45-47`): Stated as validated on "10 lengthy synthetic samples (~4 minutes each, plus one ~8 minute cut run)"; raw scripts and metrics not found in repo.

### 3.7 Performance and Hardware

- **ASR device selection** (`audio_profanity_detector_fast.py:66-195`): Auto order `CUDA (CTranslate2)` -> `Intel OpenVINO GPU (beta)` -> `CPU (CTranslate2)`.
  - Avoids FP16 on CUDA (`_CUDA_COMPUTE_TYPES = ('int8', 'float32')`, `line 37`) to stay compatible with Pascal GPUs (e.g., Quadro P2000, CC 6.1).
  - Lazy Intel GPU probe (`intel_gpu_probe.py:21-150`): checks `/sys/class/drm`, `lspci -nn`, or Windows `Get-CimInstance Win32_VideoController` for vendor `0x8086` / Intel Arc/UHD/Iris before importing `openvino` or `openvino_genai`.
  - OpenVINO GenAI backend (`openvino_whisper_backend.py:19-27`, `155-189`): pulls `OpenVINO/whisper-{tiny,base,small,medium,large-v3}-int8-ov` from Hugging Face and tries `ASRPipeline` then `WhisperPipeline` with `word_timestamps=True`. Explicitly flagged as **beta and untested on real Intel Arc hardware** (`README.md:277-283`, `openvino_whisper_backend.py:130-133`).
- **Video encoder selection** (`video_cutter.py:617-758`): Probes `h264_nvenc`, `h264_qsv`, `h264_amf`, `h264_videotoolbox` with a real 1-frame `128x128` FFmpeg encode (`_encoder_probe_succeeds`, `lines 692-718`) before using them, falling back to `libx264` on probe or runtime failure.

### 3.8 Bugs and Weaknesses PureCut Should Avoid

1. **Hybrid mode bugs (`hybrid_profanity_detector.py:46-130`)**: (a) If subtitles have >= 1 hit, never scans the rest of the video (misses any profanity omitted from subtitles); (b) `_refine_window()` ignores `self.dialog_enhance`; (c) calls `self.audio_detector.whisper_model.transcribe()` directly (`line 106`), crashing if the OpenVINO backend is active; (d) omits 2-word phrase matching.
2. **Span clamp omitted on passes 2 and 3 (`audio_profanity_detector_fast.py:344-345, 379-380`)**: `_clamp_word_span()` is only applied to single-word hits, not 2-word phrases.
3. **Aggressive `1.5 s` phrase merging (`audio_profanity_detector_fast.py:667-691`)**: Merges any two profanity hits within `1.5 s` into one continuous mute/cut, wiping out clean words between them.
4. **Heavy multi-pass WAV temp disk usage (`video_cutter.py:224-275`)**: Chunked mute writes a full-length uncompressed 16-bit WAV per 99 hits and keeps all intermediate WAVs until completion.
5. **OpenVINO memory blowup (`openvino_whisper_backend.py:57`)**: `audio.tolist()` converts a full-movie float32 NumPy array to a Python list of floats (several GB RAM for a 2-hour movie).
6. **Hardcoded English and over-broad unguarded CSV**: `profanity_words.csv` causes high false positives on normal English speech and cannot handle Arabic/Arabizi; deleting words from subtitles (`re.sub(..., '')`) degrades readability.
7. **Duplicated detection code and stale flags/comments**: `detect()` and `_retry_transcribe()` duplicate 75 lines of matching logic; `clean.py:81` help text contradicts `default='base'`; `audio_profanity_detector_fast.py:374` hardcodes `0.5` instead of `self.phrase_gap`.

---

## 4. Bowdler (`https://bowdler.dev/` -> `https://bowdler.app/`)

### 4.1 URL Check and Public Source Status

- **`https://bowdler.dev/`**: **Does not resolve in DNS** (`The remote name could not be resolved: 'bowdler.dev'`; `Resolve-DnsName` returned no records).
- **Live website**: `https://bowdler.app/` (HTTP 200), linked to GitHub repository `https://github.com/whyaang/Bowdler` (author: Vladislav Korobkin, Thessaloniki, Greece).
- **Whether any source is public**: **No.** `https://github.com/whyaang/Bowdler` (`README.md`) explicitly states: `"Bowdler is not an open-source application."` Its public GitHub repo contains only documentation, images, legal notices, and benchmarks (`README.md`, `BENCHMARK.md`, `FAQ.md`, `LICENSE.txt`, `PRIVACY.txt`, `THIRD-PARTY-NOTICES.txt`, `images/`), plus compiled macOS `.dmg` releases under GitHub Releases.

### 4.2 Product, Pricing, and Licence

- **Product** (`https://bowdler.app/`, `https://bowdler.app/docs/`): Local-only macOS desktop video-editing suite (requires macOS 14+ and Apple Silicon M1-M4; Intel Macs unsupported; ~379 MB download, ~1.2 GB installed app plus 50 MB - 2,951 MB models). Five modes: Transcript Edit, Profanity Censorship, Silence Removal, Subtitles, and Multicam Sync. Exports flattened MP4/MOV or NLE timelines (FCPXML 1.10, Premiere XMEML, DaVinci Resolve timeline, SRT/VTT).
- **Pricing** (`https://bowdler.app/`, `https://bowdler.app/docs/`):
  - Free trial: 8 real exports, no watermark, no account, basic Whisper models only (Parakeet excluded).
  - Paid: **$59 one-time purchase** via Gumroad (`https://whyaang.gumroad.com/l/bowdler`), lifetime free updates, personal and commercial use, tied to 1 active Mac at a time (30-day cooldown between machine transfers), 14-day refund policy.
- **Licence** (`https://raw.githubusercontent.com/whyaang/Bowdler/main/LICENSE.txt`): Proprietary End-User License Agreement (EULA), `Copyright (c) 2025-2026 Vladislav Korobkin. All rights reserved.` Explicitly prohibits copying, modifying, creating derivative works, reverse engineering, redistributing, or using outputs to train AI models. Governed by the laws of England and Wales.
- **Reuse status**: **Zero code reuse permitted.** Only high-level product/UX observations and public benchmark numbers are usable as reference.

### 4.3 Technology Stack (from `https://bowdler.app/docs/` and `THIRD-PARTY-NOTICES.txt`)

- **App shell**: Tauri (MIT/Apache-2.0) + Python runtime + `imageio-ffmpeg` (FFmpeg binaries), `pydub`, `numpy`, `scipy`, `python-soundfile`.
- **ASR engines**:
  - **Whisper via Apple MLX** (`mlx` v0.31.2, `mlx-whisper`, MIT) + **`stable-ts`** (MIT) for timestamp refinement; 99+ languages; sizes `tiny`, `base`, `small`, `medium` (and `large-v3` in benchmarks).
  - **NVIDIA Parakeet TDT** via **`parakeet.cpp`** (MIT, GGUF quantized `tdt-0.6b-v3-q4_k`/`q8_0` at 644/897 MB for 25 languages, `tdt-1.1b-q4_k`/`q8_0` at 1.0/1.5 GB English-only; paid users only).
  - **Vosk** (Apache-2.0, Kaldi) in Censorship mode only (50-150 MB small models, manual 400 MB-2 GB large models).
- **VAD / Diarization / Semantic**:
  - **Silero VAD v4.0** ONNX (MIT) via **ONNX Runtime** v1.26.0 (MIT) for silence cropping and speech padding.
  - **`sherpa-onnx`** v1.13.2 (Apache-2.0) for speaker diarization.
  - **`sentence-transformers`** (`paraphrase-multilingual-MiniLM-L12-v2`, Apache-2.0) for bad-take detection.
  - `libltc` (LGPL-3.0+) / `ltc-tools` (GPL-2.0+) for multicam LTC timecode sync.
- **Profanity censorship features** (`https://bowdler.app/docs/`): Built-in word lists for 32 languages + custom dictionaries; Silence, Beep, or Custom audio file replacement; Confidence slider, Fuzzy slider (catches misspellings/transliterations), Global Mute % and per-segment Censor Intensity (0%-150%), mandatory human review screen with inline play-segment preview, and NLE automute/marker XML export. Subtitle-first workflow: not found.

### 4.4 Public Benchmarks (`https://raw.githubusercontent.com/whyaang/Bowdler/main/BENCHMARK.md`)

Measured 2026-07-24 on macOS 15.7.5, MacBook Air M4 (16 GB), pipeline `extract audio -> Silero VAD -> crop -> transcribe -> merge segments`, WER/CER measured against Whisper Large v3 (chunked) as pseudo-reference on 3 YouTube videos (`vid1` 13m47s, `vid2` 24m52s, `vid3` 45m53s):
- `vid2` (24m52s, 4,197 ref words): Whisper Small `3.89%` WER in `113.4 s` (`RTF 0.076`); Whisper Medium `3.43%` WER in `303.5 s` (`RTF 0.203`); Whisper Large v3 `565.6 s` (`RTF 0.379`); Parakeet TDT 1.1B Q4_K `5.32%` WER in `98.3 s` (`RTF 0.066`); Parakeet TDT 0.6B Q4_K `10.29%` WER in `61.2 s` (`RTF 0.041`).
- Unchunked `vid3` (45m53s): Whisper Large v3 timed out; Parakeet TDT unchunked crashed on Metal, confirming VAD chunking is essential for long-form stability.
- Note: These measure ASR WER/speed vs Whisper Large v3, not profanity recall or word-edge timing error.

---

## 5. Ranked Reuse List (Compared Against Current PureCut)

PureCut already implements:
- `src/purecut/core/lexicon.py` + `src/purecut/lexicon/{en,ar,ar-latn}.json`: whole-sentence scanning, Arabic/Arabizi/English normalization, leet/elongation/spelled-out/half-masked matching, Arabic affix expansion with ta-marbuta opening, phrase and compound matching, and cue/deny context rules.
- `src/purecut/editors/audio.py`: sample-accurate `f32le` streaming PCM pipeline, spectral room-tone synthesis, speech-level-relative beeps, raised-cosine fades, surround center-channel + front-pair bleed attenuation, and source-codec-preserving encoding.
- `src/purecut/editors/subtitles.py`: `pysubs2`, Windows-1256 auto-detection, ASS/SRT tag-preserving masking, drawing skip, speaker-name masking, and timeline-mapped re-timing.
- `src/purecut/core/planner.py`: neighbor-clamped word padding (`prev_end - 0.02`, `next_start + 0.02`), automatic beep-vs-mute mode selection (`_censor_mode`), and `timing: "estimated"` review flagging.
- `src/purecut/core/models.py` + `src/purecut/analyzers/onnx.py`: `faster-whisper` model registry and `onnxruntime` session plumbing.

### Tier A: Meaningful Improvements Over What PureCut Has (Ranked)

| Rank | Source (`path:lines`) | What It Does | Licence Obligation | PureCut Target Module | Expected Benefit | Risk |
|---|---|---|---|---|---|---|
| 1 | `profanity-filter/audio_profanity_detector_fast.py:42, 436-464` | Enables `vad_filter=True` with tuned low threshold (`0.30`) and clamps single-word Whisper spans to `<= 1.0 s` (pulling `start` forward to `end - 1.0`). | MIT: retain copyright notice if code copied; none if re-implemented as idea. | Future ASR analyzer module (speech scanner feeding `core/planner.py`) | Prevents `faster-whisper` CPU runs from stretching a swear word across preceding silence and muting 2-3 s of clean dialogue (`README.md:358`). Low threshold `0.30` avoids dropping quiet/short swears. | Low. Must not clamp multi-word phrases; threshold `0.30` should be validated on noisy Arabic/English film clips. |
| 2 | `profanity-filter/audio_profanity_detector_fast.py:249-256, 293-309` | Optional ASR-only speech pre-filter (`highpass=f=200,lowpass=f=3500,dynaudnorm=f=75`) plus low-WPM sanity check (`< 50 WPM`) triggering a larger-model retry. | MIT (re-implement cleanly). | Future ASR analyzer module | Recovers whispered or music-masked dialogue that raw Whisper misses on movies with orchestral scores, while keeping original untouched audio for final rendering. | Medium. Aggressive band-pass can hurt some high-frequency fricatives (Arabic `s`/`sh`/`th`); should be an optional retry or fallback pass, not unconditional on clean speech. |
| 3 | `bleeparr_CLI/bleeparr.py:416-535, 695-720` and `profanity-filter/hybrid_profanity_detector.py:46-130` | Subtitle-assisted tiered verification: cross-check subtitle profanity hits against ASR; escalate missed subtitle cues to a larger Whisper model (`small -> medium`) on a padded clip (`[start - 1.0s, end + 1.0s]`) before falling back to subtitle-estimated timing (`timing: "estimated"`). | `bleeparr_CLI`: README MIT / missing LICENSE file (re-implement concept only, do not copy code). `profanity-filter`: MIT. | Future ASR analyzer + `core/planner.py` (which already handles `timing == "estimated"` at `planner.py:352-353`) | Greatly reduces missed profanity and cuts down false "estimated" review flags without running `medium`/`large` over an entire 2-hour movie. Unlike `bleeparr_CLI`, PureCut must still run full-film ASR (not skip non-subtitle regions) because subtitles often censor or omit spoken swears. | Low if implemented with clean per-window `-ss`/`-t` extraction (never `bleeparr`'s broken `-f segment` muxer) and full-film primary ASR. |
| 4 | `profanity-filter/video_cutter.py:362-383` (`CHANGELOG.md:26-29`) | Uses `FLAC` instead of `AAC` when muxing re-encoded muted audio into `.mkv`/`.webm` with stream-copied video to prevent ~20 ms AAC priming-delay drift. | MIT (re-implement idea). | `editors/audio.py:182-197` (`encoder_args`) + `adapters/ffmpeg/render.py` | Prevents subtle lip-sync skew on MKV outputs when source audio is AAC or lossy and video is stream-copied. PureCut currently only switches to FLAC for lossless sources (`audio.py:187-189`). | Low. FLAC increases MKV file size compared to AAC; check whether FFmpeg MKV muxer + PureCut's `aresample=first_pts=0` already exhibits priming offset before switching default, or offer as a sync-safe option. |
| 5 | `cleanaar/cleanarr.py:182-192` | Preserves original audio track(s) as secondary streams while making the cleaned track track 0 (`default`) with explicit language/title metadata. | MIT (re-implement idea). | `adapters/ffmpeg/render.py` / CLI output options | Useful opt-in feature for media-server users (Plex/Jellyfin) who want a non-destructive single-file MKV with both clean and original audio. | Low, provided PureCut explicitly clears `-disposition:a:1 0` on original tracks (fixing Cleanarr's dual-default bug) and keeps it opt-in so mandatory-filtering mode does not accidentally ship uncensored audio when the user wants a strictly clean file. |
| 6 | `profanity-filter/video_cutter.py:617-758` and `audio_profanity_detector_fast.py:35-38, 127-146` | Hardware encoder validation via a real 1-frame `128x128` FFmpeg null encode (`_encoder_probe_succeeds`), plus CUDA compute-type fallback ladder (`int8`, `float32`) avoiding broken `float16` on Pascal GPUs (`CC 6.1`). | MIT (re-implement cleanly). | `adapters/ffmpeg/render.py` (video re-encodes on cuts/blurs) and future ASR loader | Prevents runtime crashes when FFmpeg lists `h264_nvenc`/`h264_qsv` without working drivers, and avoids silent failures on older NVIDIA GPUs. | Low. Adds ~0.2-0.5 s one-time startup probe cost; cache result per run. |
| 7 | `profanity-filter/requirements.txt:4` | Pin `av>=11,<19` when using `faster-whisper 1.2.1` (PyAV 19 removed `metadata_errors=`). | MIT (dependency note). | `pyproject.toml` (`[project.optional-dependencies].speech`) | Prevents broken fresh installs if `faster-whisper` has not yet updated for PyAV 19. | Low; verify against current `faster-whisper` release before pinning. |

### Tier B: Not Worth Reusing (With Reasons)

| Source (`path:lines`) | What It Does | Why Not Worth It for PureCut |
|---|---|---|
| `bleeparr_CLI/bleeparr.py:343-414` | One-shot `-f segment -segment_times` clip splitting | Fundamentally broken on touching/overlapping/t=0 cues and >99 clips; causes silent timestamp misalignment. |
| `bleeparr_CLI/bleeparr.py:537-620`, `cleanaar/cleanarr.py:165-192`, `profanity-filter/video_cutter.py:137-275` | FFmpeg `volume=enable='between(...)'` / `aevalsrc` + `amix` audio muting/beeping | Massively inferior to PureCut's `editors/audio.py` (which already does constant-memory sample-accurate PCM streaming, spectral room tone, raised-cosine fades, speech-level-matched beeps, and surround center-channel bleed attenuation with zero filter-graph limits). |
| `bleeparr_CLI/swears.txt`, `cleanaar/config/profanity.txt`, `profanity-filter/profanity_words.py` + `profanity_words.csv` | Static flat English word lists (4 / 88 / 1,061 entries) | Strictly inferior to PureCut's `core/lexicon.py` + `lexicon/{en,ar,ar-latn}.json` (context cues/denies, Arabic dialects + proclitics/suffixes, Arabizi, phrases, leet/masked/spelled-out detection). `profanity_words.csv` would inject hundreds of false positives. |
| `profanity-filter/subtitle_processor.py:1-710` | Regex SRT/VTT parser that deletes profanity words and strips tags | PureCut's `editors/subtitles.py` (`pysubs2`, Windows-1256 Arabic, ASS/SRT tag-preserving `***` masking, drawing skip, timeline mapping) is far cleaner and more capable. |
| `bleeparr_CLI/bleeparr.py:277-322` | Online subtitle downloading via `subliminal` / `babelfish` | Adds network dependency, unreliable scraper breakage, and wrong-release sync drift; violates PureCut's local-first offline reliability. |
| `profanity-filter/openvino_whisper_backend.py` + `intel_gpu_probe.py` | OpenVINO GenAI Whisper backend for Intel Arc/iGPU | Author explicitly marks it untested beta on real Arc hardware; adds heavy OpenVINO stack and loads full audio via `audio.tolist()`. Wait until upstream `ctranslate2` or verified ONNX ASR matures. |
| `profanity-filter/video_cutter.py:806-845` | Default timeline cutting of swear words via huge `trim`/`concat` graph | PureCut intentionally mutes/beeps profanity (`R6`) rather than jump-cutting video frames on every swear word, and already has its own render pipeline for `remove_segment` (`R1`). |
| `cleanaar/cleanarr.py:240-312` and `bleeparr_CLI/bleeparr_monitor.sh` | Folder-watching sleep daemon / cron email script | Out of scope for PureCut's core provider-agnostic engine and CLI. |
| `bowdler.app` (all features) | Proprietary macOS app | Closed source, EULA forbids reuse/reverse engineering, macOS Apple Silicon only. |

---

## 6. PyTorch-Free CPU Forced Alignment for English and Arabic (ONNX Runtime / CTranslate2)

**Question:** Is there a well-licensed forced-alignment method that runs on CPU through ONNX Runtime or CTranslate2 WITHOUT PyTorch and gives better word edges than `faster-whisper`'s cross-attention timestamps for English and Arabic?

### Short Answer

- **Via CTranslate2**: **No.** CTranslate2 (`https://github.com/SYSTRAN/faster-whisper`, MIT) supports encoder-decoder and LM architectures (such as Whisper), not CTC acoustic models (Wav2Vec2 / OmniASR / HuBERT). It cannot run acoustic forced alignment.
- **Via ONNX Runtime (CPU, zero PyTorch)**: **Yes, as an architecture, but NOT as a ready-made well-licensed pip package.** No existing PyTorch-free Python package combines permissive licensing with both English and Arabic support. However, PureCut already ships `onnxruntime>=1.18` (`pyproject.toml:20`, `src/purecut/analyzers/onnx.py`, MIT) and `numpy`, and **well-licensed Apache-2.0 CTC ONNX models for both English and Arabic already exist today** (20 ms frame stride, acoustic CTC emissions instead of Whisper's drifting cross-attention). Pairing those ONNX models with a ~60-line pure-NumPy (or Cython) CTC Viterbi forced-alignment trellis gives crisp acoustic word edges on CPU with zero PyTorch.

### Verified Candidates: Models, Licences, Sizes, and Opened URLs

| Candidate | Runtime (CPU, no PyTorch?) | English + Arabic? | Code Licence | Weights Licence | Model Size (Disk) | Verdict & Opened URLs |
|---|---|---|---|---|---|---|
| **1. Meta `omniASR-CTC-300M` (via `sherpa-onnx` ONNX export) + NumPy CTC Viterbi** | **Yes** (`onnxruntime` or `sherpa-onnx`) | **Yes**: English (`eng_Latn`) + **11 Arabic dialects** (`arb_Arab` MSA, `arz_Arab` Egyptian, `apc_Arab` Levantine, `afb_Arab` Gulf, `acm_Arab` Iraqi, `ary_Arab` Moroccan, `ars_Arab` Najdi, `acw_Arab` Hijazi, `aeb_Arab` Tunisian, `apd_Arab` Sudanese, `ayl_Arab` Libyan) | `facebookresearch/omnilingual-asr`: **Apache-2.0**; `sherpa-onnx`: **Apache-2.0**; `onnxruntime`: **MIT** | **Apache-2.0** (both code and weights) | `300M-ctc-v2-int8`: **278.8 MB** (`.tar.bz2`); `300M-ctc-v2` fp32: **1,180.7 MB**; `1B-ctc-v2-int8`: **750.8 MB** | **Best single-model Apache-2.0 option.** Single multilingual CTC model covering English + all major Arabic dialects; needs a small PureCut CTC Viterbi aligner on its frame logits (or `sherpa-onnx` token timestamps). URLs opened: `https://huggingface.co/facebook/omniASR-CTC-300M`, `https://github.com/facebookresearch/omnilingual-asr`, `https://raw.githubusercontent.com/facebookresearch/omnilingual-asr/main/LICENSE`, `https://raw.githubusercontent.com/facebookresearch/omnilingual-asr/main/src/omnilingual_asr/models/wav2vec2_llama/lang_ids.py`, `https://k2-fsa.github.io/sherpa/onnx/omnilingual-asr/index.html`, `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-v2-int8-2026-02-05.tar.bz2` |
| **2. Per-language Wav2Vec2 CTC ONNX + NumPy CTC Viterbi** (WhisperX's exact alignment approach, ported to ONNX Runtime) | **Yes** (`onnxruntime`, zero PyTorch) | **Yes** (2 models: 1 English + 1-2 Arabic) | PureCut / `onnxruntime`: **Apache-2.0 / MIT** | **Apache-2.0** (all listed models) | English `wav2vec2-base-960h-ONNX`: **90.8 MB** (`int8`) / **360.4 MB** (`fp32`). Arabic MSA `wav2vec2-arabic-align-onnx`: **602.3 MB** (`fp16`). Egyptian Arabic `egyptian-arabic-wav2vec2-xlsr-53-onnx`: **302.6 MB** (`int8`). Arabic base `wav2vec2-base-arabic-without-reused-en-token-ids-v1-ONNX`: **85.6 MB** (`q4`) / **180.3 MB** (`fp16`) / **360.3 MB** (`fp32`). | **Most battle-tested alignment approach.** `wav2vec2-base-960h` and `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` are the exact CTC models WhisperX uses for English and Arabic forced alignment (20 ms frame resolution, `16 kHz` zero-mean unit-variance float32 input -> `[1, T, V]` logits). Note: `onnx-community/wav2vec2-base-960h-ONNX` omits the `license` YAML header, but its `base_model` `facebook/wav2vec2-base-960h` is explicitly **Apache-2.0**; PureCut can also export directly from upstream `facebook/wav2vec2-base-960h` and `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` offline. URLs opened: `https://huggingface.co/facebook/wav2vec2-base-960h`, `https://huggingface.co/onnx-community/wav2vec2-base-960h-ONNX`, `https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-arabic`, `https://huggingface.co/YHZDigital/wav2vec2-arabic-align-onnx`, `https://huggingface.co/IbrahimAmin/egyptian-arabic-wav2vec2-xlsr-53`, `https://huggingface.co/agharib/egyptian-arabic-wav2vec2-xlsr-53-onnx`, `https://huggingface.co/onnx-community/wav2vec2-base-arabic-without-reused-en-token-ids-v1-ONNX` |
| **3. `sherpa-onnx` native `ForcedAligner` (Kaldi/MFA GMM)** | **Yes** (`sherpa-onnx >= 2.0.2`, C++/Python, zero PyTorch) | **English only** (plus Chinese). **No Arabic** model in `fa-models` release or `mfa-models` `arabic_mfa` tag. | **Apache-2.0** (`k2-fsa/sherpa-onnx`) | **CC-BY-4.0** (upstream `MontrealCorpusTools/mfa-models`) | `english-mfa-v3.1.0.tar.bz2`: **45.4 MB** (`v3.0.0`: **46.3 MB**) | Very fast and tiny for English (~45 MB, phone + word tiers), but **does not solve Arabic** and requires pronunciation-lexicon entries (OOV slang/profanity not in `lexicon.txt` is reported OOV unless added). URLs opened: `https://k2-fsa.github.io/sherpa/onnx/forced-alignment/index.html`, `https://k2-fsa.github.io/sherpa/onnx/forced-alignment/models.html`, `https://github.com/k2-fsa/sherpa-onnx/releases/tag/fa-models`, `https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/scripts/mfa/README.md`, `https://github.com/MontrealCorpusTools/mfa-models` |
| **4. `onnx-community/mms-300m-1130-forced-aligner-ONNX`** | **Yes** (`onnxruntime`) | **Yes** (1,130 languages incl. English + Arabic via romanization) | N/A (weights repo) | **CC-BY-NC-4.0 (Non-Commercial)** | **302.6 MB** (`int8`) / **1,204.0 MB** (`fp32`) | **Rejected on licence.** Meta MMS weights are non-commercial (`CC-BY-NC-4.0`), incompatible with PureCut's Apache-2.0 commercial usability. URL opened: `https://huggingface.co/onnx-community/mms-300m-1130-forced-aligner-ONNX` |
| **5. `MahmoudAshraf97/ctc-forced-aligner`** | **No** (requires `torch`, `torchcodec`, `transformers>=4.34`) | Yes (via MMS/Wav2Vec2) | **BSD-2-Clause** | Depends on model (default MMS is **CC-BY-NC-4.0**) | N/A (code repo) | **Rejected on PyTorch requirement** (and default MMS weights licence). Its BSD-2-Clause C++ Viterbi trellis logic could be studied as reference, but the package itself requires PyTorch. URLs opened: `https://github.com/MahmoudAshraf97/ctc-forced-aligner`, `https://raw.githubusercontent.com/MahmoudAshraf97/ctc-forced-aligner/main/pyproject.toml`, `https://raw.githubusercontent.com/MahmoudAshraf97/ctc-forced-aligner/main/requirements.txt` |
| **6. PyPI `ctc-forced-aligner` (`deskpai/ctc_forced_aligner`)** | **Yes** (`onnxruntime`, `librosa`, `numpy`) | Unclear / mostly European per README (`German, English, Spanish, French, Italian`) | **Custom non-OSI "Deskpai Open Source License (DOSL) v1.0"** with mandatory README attribution clause | Not verified per model | N/A | **Rejected on licence.** DOSL v1.0 requires every distribution's README to prominently display `"This software is distributed with permission from https://www.deskpai.com."` and include `DOSL_LICENSE` in root; incompatible with clean Apache-2.0 distribution. URLs opened: `https://pypi.org/pypi/ctc-forced-aligner/json`, `https://github.com/deskpai/ctc_forced_aligner`, `https://raw.githubusercontent.com/deskpai/ctc_forced_aligner/master/src/LICENSE`, `https://raw.githubusercontent.com/deskpai/ctc_forced_aligner/master/src/README.md` |
| **7. `Qwen/Qwen3-ForcedAligner-0.6B`** | **No official ONNX** (`401` on `onnx-community/Qwen3-ForcedAligner-0.6B-ONNX`; only safetensors/GGUF/MLX found) | **No Arabic** (supports 11 languages: zh, en, yue, fr, de, it, ja, ko, pt, ru, es; Arabic is only in Qwen3-ASR, not the ForcedAligner) | **Apache-2.0** | **Apache-2.0** | **1,750.5 MB** (`model.safetensors`) | **Rejected on Arabic gap and lack of ONNX export.** URLs opened: `https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B`, `https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/raw/main/README.md` |
| **8. `istupakov/onnx-asr`** | **Yes** (`onnxruntime`, `numpy`, zero PyTorch) | Parakeet v2/v3 (no Arabic in v3), NeMo CTC/RNNT models | **MIT** | Varies by model (NeMo Arabic FastConformer `nvidia/stt_ar_fastconformer_hybrid_large_pcd_v1.0` is **CC-BY-4.0**) | `parakeet-ctc-0.6b`: **2,322.7 MB** safetensors; Arabic FastConformer `.nemo` size not listed in API | ASR toolkit returning token timestamps from greedy/beam decoding, not true transcript-conditioned forced alignment. Useful reference for clean `onnxruntime` audio frontend code. URLs opened: `https://github.com/istupakov/onnx-asr`, `https://raw.githubusercontent.com/istupakov/onnx-asr/main/README.md`, `https://huggingface.co/nvidia/stt_ar_fastconformer_hybrid_large_pcd_v1.0`, `https://huggingface.co/nvidia/parakeet-ctc-0.6b` |

### Recommended Architecture for PureCut

For profanity word edges, PureCut does **not** need to run forced alignment over an entire 2-hour movie. `[Inference]` It only needs to align short `3-6 s` audio windows around detected profanity cues (from `faster-whisper` and/or subtitles):

1. **Primary option (smallest footprint + proven WhisperX accuracy)**:
   - Use PureCut's existing `onnxruntime` (`analyzers/onnx.py`, MIT) with **Apache-2.0** `wav2vec2` CTC ONNX models:
     - English: `onnx-community/wav2vec2-base-960h-ONNX` (`onnx/model_int8.onnx`, **90.8 MB**).
     - Arabic: `agharib/egyptian-arabic-wav2vec2-xlsr-53-onnx` (`onnx/model_int8.onnx`, **302.6 MB**, 20 ms frames, built specifically for CPU ONNX forced alignment) or `YHZDigital/wav2vec2-arabic-align-onnx` (`onnx/model_fp16.onnx`, **602.3 MB**, MSA/general Arabic, same weights WhisperX uses).
   - Run a ~60-line pure-NumPy CTC Viterbi trellis on the `[T, V]` log-softmax emissions for each `3-6 s` window (`T = 150-300` frames -> takes `< 5 ms` in NumPy, `< 100 ms` total per window on CPU).
   - **Arabizi note**: For Arabizi subtitles/hits, either rely on the Arabic-script ASR transcript of the spoken audio for alignment, or map Arabizi back to Arabic letters before CTC alignment `[Inference]`.
2. **Alternative single-model option (English + 11 Arabic dialects in one file)**:
   - Use Meta's **Apache-2.0** `omniASR-CTC-300M` int8 ONNX export from `sherpa-onnx` (`sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-v2-int8-2026-02-05.tar.bz2`, **278.8 MB**), running the same ~60-line CTC Viterbi trellis over its SentencePiece/character token emissions. This covers English plus Egyptian, Levantine, Gulf, Iraqi, Moroccan, and MSA Arabic in a single Apache-2.0 model, avoiding separate dialect checkpoints.
3. **Why this beats `faster-whisper` cross-attention timestamps**: Whisper estimates word edges indirectly via DTW over noisy cross-attention heads (which frequently smear a word's start across preceding silence or lag at word end, especially on CPU). CTC acoustic models emit frame-synchronous character/subword posteriors every 20 ms directly from acoustic features, giving tight, repeatable phoneme-locked word edges without adding PyTorch.
