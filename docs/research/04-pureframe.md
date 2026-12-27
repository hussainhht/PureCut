# PureFrame Source-Code Research Report

- **Repository studied (read-only):** `https://github.com/xenoaitham/PureFrame`, commit `edb0a7d` (`pyproject.toml` version `0.2.5`, local clone at `.tools/repos/PureFrame`).
- **Comparison target (read-only):** PureCut (`src/purecut/core/`, `src/purecut/editors/`, `src/purecut/adapters/ffmpeg/`, `src/purecut/analyzers/`).
- **Upstream licence verification date:** 2026-12-27 (verified directly against GitHub, Hugging Face API, and Zenodo API).
- **Conventions:** All claims cite `path:lines`. Items absent from the source are marked `not found`. Inferred conclusions are explicitly marked `(inferred)`.

---

## 1. Architecture

### 1.1 Pipeline stages

PureFrame splits processing into two main stages (`pureframe plan` -> `CensorPlan` JSON -> `pureframe apply`, or combined via `pureframe process`):

1. **VFR guard (`_ensure_cfr`):** Probes the input (`pureframe/cli.py:381-417`). If `is_vfr()` triggers (`pureframe/pipeline/probe.py:71-83`), transcodes the whole input to a constant-frame-rate `.cfr.mkv` in a temp directory (`pureframe/pipeline/probe.py:86-159`) and sets `config.cfr_input_path`. Subsequent media reads use `config.analysis_source` (`pureframe/config.py:217-220`), except for a VFR bug in plugin densification (`pureframe/cli.py:183`).
2. **Video probe (`probe_video`):** Runs `ffprobe` via `ffmpeg-python` (`pureframe/utils/ffmpeg.py:105-182`). For AVI containers, runs a demux-only packet recount (`-count_packets`) to avoid off-by-one `nb_frames` overcounts (`pureframe/pipeline/probe.py:37-68, 162-171`). For HDR streams lacking stream-level `master_display`, runs a second 1-frame `ffprobe -show_frames` pass to read SEI-derived HDR10 metadata (`pureframe/pipeline/probe.py:173-216`).
3. **Shot detection (`detect_shots`):** Uses PySceneDetect `ContentDetector(threshold=27.0)` with profile-dependent `frame_skip` (`0/1/2/2`) (`pureframe/pipeline/shots.py:72-153`, `pureframe/hardware.py:109-166`). Shots shorter than 4 frames are merged into the next shot (`pureframe/pipeline/shots.py:111-120`), and end frames are clamped to `total_frames` (`pureframe/pipeline/shots.py:125-131`).
4. **Parental-guide marks (optional `--guide`):** Loads local JSON `{"ranges": [{start, end, category?}]}` (`pureframe/eval/real_footage.py:75-92`) and maps any overlapping shot to `config.guide_threshold_factor` (default `0.7`) (`pureframe/cli.py:471-493`).
5. **Pipelined keyframe prefetch (`_extraction_worker`):** A daemon thread prefetches sampled keyframes (`sample_keyframes`, evenly spaced via `np.linspace`, `pureframe/pipeline/sample.py:11-20`) through seek-based `ffmpeg` rawvideo pipes (`pureframe/pipeline/sample.py:73-165`) into a `Queue(maxsize=2)` (`pureframe/cli.py:331-378, 545-566`).
6. **Per-shot multi-detector inference (`generate_plan`):**
   - `NudityDetector.detect_batch(frames_list)` on keyframes (`pureframe/cli.py:596-597`).
   - Enabled plugin detectors on the same `frames_list` (`pureframe/cli.py:602-611`).
   - `SceneClassifier.classify_shot(mid_frame)` on the single middle keyframe (`pureframe/cli.py:613-616`).
   - Lazy `AudioClassifier.classify_segment(...)` only when `context_audio_needed(scene_ctx, config, config.strict)` is True (`pureframe/cli.py:625-657`), followed by `segment_audio_profile` (RMS dBFS + spectral flatness) if those fields are unset.
7. **Fusion + optional second pass + guide window fallback:**
   - `fuse()` emits a `ShotVerdict` (`pureframe/cli.py:659-672`).
   - If `config.second_pass` is True and `verdict.action == Action.NONE`: runs `rescan_shot()` (densify stride + 2x2 tiled zoom) when `shot_has_weak_signal()` (`score >= 0.25`) or guide-marked, else runs `closeup_scan()` (2x2 zero-overlap quadrants on keyframes) when `scene_is_sexual()` is True (`pureframe/cli.py:688-747`). Re-runs `fuse()` on merged detections.
   - If `guide_mode == "window"` and shot is still `Action.NONE`, overrides to `Category.GUIDE_BOX` + `Action.FULL_FRAME_BLUR` (`pureframe/cli.py:752-768`).
8. **Per-flagged-shot densification and tracking:**
   - `KISS_INTENSE` / `KISS_LIGHT` with `BLACK_BOX`: extracts frames at `densify_every_n_frames`, runs `FaceDetector.detect_mouths()`, smooths with `smooth_detections()` (`pureframe/cli.py:771-853`).
   - `PLUGIN_BOX`: runs `_densify_plugin_shot()` + `smooth_detections()` (`pureframe/cli.py:884-903`).
   - All other flagged verdicts (including `NUDITY_EXPLICIT` and `FULL_FRAME_BLUR`): runs `densify_shot()`, merges `second_dets`, runs `smooth_detections()`, attaches `verdict.boxes` (`pureframe/cli.py:904-937`).
9. **Plan assembly and rendering:** Serializes `CensorPlan` (`pureframe/pipeline/render/plan.py:10-70`). `execute_render()` expands verdicts to `frame_actions: dict[int, dict]` (`plan.py:29-70`) and calls `apply_censoring_smart()` (`pureframe/pipeline/render/smart.py:170-281`) with fallback to `apply_censoring()` (`pureframe/pipeline/render/apply.py:13-44`).

### 1.2 Core data structures

All core models are Pydantic v2 `BaseModel` or `(str, Enum)` types:

- `Config(BaseSettings)` (`pureframe/config.py:100-343`): env prefix `PUREFRAME_`, holds thresholds, overrides, blur settings, hardware profile, `content_fingerprint`, `enabled_plugins`, `guide_*`, `cfr_input_path`, and computes `config_hash` (SHA-256 of canonical JSON).
- `HardwareProfile` (`HIGH`, `MEDIUM`, `LOW`, `CPU`) and `ProfileSettings` (`pureframe/hardware.py:9-39`).
- `VideoMetadata` (`pureframe/utils/ffmpeg.py:20-45`): dimensions, `fps`/`avg_fps` (`Fraction`), `total_frames`, streams, color tags, `is_hdr`, `master_display`, `max_cll`.
- `Detection(label, score, box: tuple[int, int, int, int])` (`pureframe/pipeline/detect/nudity.py:23-26`).
- `FrameResult`, `Shot`, `Box(x1, y1, x2, y2, frame_idx)`, `ShotVerdict` (`pureframe/pipeline/shots.py:9-69`).
- `Category` enum: `NUDITY_EXPLICIT`, `SEXUAL_ACT_VISIBLE`, `KISS_INTENSE`, `KISS_LIGHT`, `SEXUAL_CONTEXT_NO_NUDITY`, `VIOLENCE_GORE`, `PLUGIN_BOX`, `GUIDE_BOX`, `SAFE` (`pureframe/pipeline/shots.py:23-44`).
- `Action` enum: `BLACK_BOX`, `FULL_FRAME_BLUR`, `NONE` (`pureframe/pipeline/shots.py:47-50`).
- `ShotContext` (`pureframe/pipeline/detect/scene_clip.py:25-39`): 8 float scores (`explicit_act`, `implied_sex`, `kissing`, `safe`, `beach_pool`, `sports`, `museum_gallery`, `medical`).
- `AudioContext` (`pureframe/pipeline/detect/audio.py:15-26`): `moaning_score`, `sexual_audio_score`, `music_score`, `speech_score`, plus optional `rms_db`, `spectral_flatness`.
- `CensorPlan` (`pureframe/pipeline/render/plan.py:10-70`): versioned JSON (`plan_version = 1`) bundling `input_metadata`, `config_snapshot`, `shots`, `verdicts`, frame counts, and `build_frame_actions()`.
- `Job` (`pureframe/checkpoint.py:26-38`): SQLite job row mirror.

### 1.3 Caching and checkpointing

- **SQLite `CheckpointStore`** (`pureframe/checkpoint.py:41-178`): stored at `<user_data_dir>/PureFrame/jobs.db` or `$PUREFRAME_DATA_DIR/jobs.db` (`pureframe/cli.py:267-273`). Two tables: `jobs` (indexed on `(input_path, config_hash)`) and `shot_verdicts(job_id, shot_index, verdict_json)`.
- **Content identity:** `Config.from_cli` computes a streaming full-file SHA-256 (`content_fingerprint`, 1 MiB chunks, `pureframe/checkpoint.py:11-23`) and folds it into `config_hash` (`pureframe/config.py:338-343`). `--no-cache` appends `+nocache-{uuid4}` to the lookup key (`pureframe/checkpoint.py:76-83`).
- **Resume granularity:** Resumes at per-shot verdict granularity (`completed_indices`, `pureframe/cli.py:514-515, 578-580`). However, shots themselves are **not** stored in SQLite, so resuming a `DONE`/`RENDERING` job re-runs `detect_shots()` across the whole video (`pureframe/cli.py:443-451`). Rendered video chunks are **not** cached (each render uses a fresh `mkdtemp` deleted in `finally`, `pureframe/pipeline/render/smart.py:310-339`).
- **Model cache:** Dynamically int8-quantized NudeNet ONNX is cached in `platformdirs.user_cache_dir("PureFrame")` keyed by the first 12 hex chars of the source `320n.onnx` SHA-256 (`pureframe/pipeline/detect/quantize.py:25-49`).
- **Comparison to PureCut:** PureCut's `Workspace` (`src/purecut/core/workspace.py:44-94`) caches every stage (`frames`, `scan` segments, `audio`, video `chunks`) atomically on disk keyed by a fast 5-point 1 MiB `fingerprint()` (`src/purecut/core/media.py:103-112`), allowing partial re-renders when a decision changes without re-hashing multi-GB files or re-running shot detection.

### 1.4 Plugin system

- Implemented in `pureframe/plugin_api.py:1-177` (documented in `docs/plugin-api.md:1-163`).
- **Discovery:** Uses `importlib.metadata.entry_points(group="pureframe.plugins")` (`plugin_api.py:35, 160-177`). Classes are validated (`validate_plugin`, `plugin_api.py:82-119`) without instantiation so model loading stays lazy.
- **Contract:** A plugin class declares `label_categories: dict[str, str]` and optional `label_thresholds: dict[str, float]` (default `0.5`, `plugin_api.py:41`), `__init__(self, settings)`, `detect_batch(self, frames_bgr) -> list[list[Detection]]`, and `unload(self) -> None`.
- **Activation and portability:** Opt-in via repeatable `--enable-plugin <name>` (`pureframe/cli.py:1145-1149`); enabled names fold into `config_hash` (`pureframe/config.py:332-333`). Plan verdicts store `Category.PLUGIN_BOX` plus `ShotVerdict.plugin_category` so plans render on machines without the plugin installed (`pureframe/pipeline/shots.py:30-35, 67-69`).
- **Reference plugin:** `examples/pureframe-plugins-examples/src/pureframe_plugins_examples/motionblob.py:1-119` implements `MotionBlobDetector` (`MOTION_VISIBLE`, frame differencing + OpenCV contours, no ML model).
- **Batch folder orchestration (`pureframe/batch.py:1-131`):** Uses `ProcessPoolExecutor` with `multiprocessing.get_context("spawn")` (required for CUDA safety) and clones `base_config` via `model_copy`.

---

## 2. Licences (Code and Model Weights, Verified at Original Sources)

| Component | PureFrame usage (`path:line`) | Code licence (original source) | Weights licence (original source) | Mismatch with PureFrame claims |
|---|---|---|---|---|
| **PureFrame** | Repo (`LICENSE:1-21`, `pyproject.toml:10`, `docs/legal.md:39`) | **MIT** | N/A | Repo claims MIT while requiring AGPL-3.0 NudeNet and bundling unattributed binary weights below. |
| **NudeNet (`320n.onnx`)** | Mandatory core dependency `nudenet>=3.4.2` (`pyproject.toml:29`, `detect/nudity.py:4, 48-77`, `detect/quantize.py:19-22`) | **AGPL-3.0** in upstream `LICENSE` (`https://github.com/notAI-tech/NudeNet/blob/v3/LICENSE`), despite stale `MIT` string in `setup.py` / PyPI wheel metadata (`https://github.com/notAI-tech/NudeNet/blob/v3/setup.py`) | **AGPL-3.0**: `320n.onnx` is trained on Ultralytics YOLOv8n (`https://github.com/ultralytics/ultralytics/blob/main/LICENSE`, AGPL-3.0) with no separate permissive weights grant | **Critical mismatch:** PureFrame declares MIT and makes `nudenet` a required dependency with zero AGPL-3.0 disclosure in `LICENSE`, `README.md`, or `docs/legal.md`. |
| **OpenAI CLIP (`ViT-L/14` & `ViT-B/32`)** | `openai/clip-vit-large-patch14` on HIGH/MEDIUM; `openai/clip-vit-base-patch32` on LOW (`detect/scene_clip.py:98-100`; unused `detect/scene.py:14`) | **MIT** (`https://github.com/openai/CLIP/blob/main/LICENSE`); `transformers` loader is Apache-2.0 | **MIT** (covered by `https://github.com/openai/CLIP/blob/main/LICENSE`). Note: Hugging Face repos `https://huggingface.co/openai/clip-vit-large-patch14` and `https://huggingface.co/openai/clip-vit-base-patch32` omit the HF YAML `license` field and defer to `github.com/openai/CLIP/blob/main/model-card.md` | **Model/size doc mismatch:** `docs/architecture.md:54` and `docs/evaluation.md:8` claim `CLIP ViT-B/32`, while code loads `ViT-L/14` (~1.7 GB) on HIGH/MEDIUM; `README.md:19` claims "400-500 MB" total model download. |
| **PANNs (`Cnn14_DecisionLevelMax_mAP=0.385.pth`)** | Mandatory core dependency `panns-inference>=0.1.1` (`pyproject.toml:39`, `detect/audio.py:85, 98`) | **MIT** (`https://github.com/qiuqiangkong/panns_inference/blob/master/LICENSE.MIT`, `https://github.com/qiuqiangkong/audioset_tagging_cnn/blob/master/LICENSE.MIT`, `setup.py` trove MIT; note `LICENSE.MIT` retains a copy-pasted Google AngularJS copyright line) | **CC-BY-4.0** (verified via Zenodo API `https://zenodo.org/api/records/3987831` -> `metadata.license.id: "cc-by-4.0"`, record `https://zenodo.org/records/3987831`, hosting `Cnn14_DecisionLevelMax_mAP=0.385.pth`) | **Attribution & model mismatch:** PureFrame omits the CC-BY-4.0 weights license and required paper/Zenodo attribution in `LICENSE` and `docs/legal.md` (`README.md:122` only links to GitHub). Docs (`architecture.md:55`, `evaluation.md:9`) say "CNN14" rather than `Cnn14_DecisionLevelMax`. |
| **OpenCV Res10 SSD Face Detector** | Committed directly into git: `pureframe/data/deploy.prototxt` (28,104 B) and `pureframe/data/res10_300x300_ssd_iter_140000.caffemodel` (10,666,211 B), loaded by `detect/face.py:11-16` | **Apache-2.0** for `deploy.prototxt` from OpenCV (`https://github.com/opencv/opencv/blob/4.x/LICENSE`, `https://github.com/opencv/opencv/blob/4.x/samples/dnn/face_detector/deploy.prototxt`) | **No explicit weights licence found:** Upstream branch `https://github.com/opencv/opencv_3rdparty/tree/dnn_samples_face_detector_20170830` contains only `.gitignore`, a 35-byte `README.md`, and the `.caffemodel` (no `LICENSE`). `how_to_train_face_detector.txt` cites an unnamed online face dataset | **Redistribution/attribution mismatch:** PureFrame redistributes the 10.67 MB binary weights and Apache-2.0 prototxt inside its MIT repo with zero attribution, no Apache-2.0 license notice, and no disclosure of the unverified weights terms. |

---

## 3. Detection

### 3.1 Exact models and pre/post-processing

- **NudeNet (`pureframe/pipeline/detect/nudity.py:29-127`):**
  - Uses `nudenet.NudeDetector` wrapping bundled YOLOv8n `320n.onnx`. On `CPUExecutionProvider` with `quantize_cpu=True`, dynamically quantizes `320n.onnx` to `QuantType.QUInt8` via `onnxruntime.quantization.quantize_dynamic` (`pureframe/pipeline/detect/quantize.py:37-49`).
  - **Pre-processing (`pureframe/pipeline/detect/preprocess.py:21-82`):** If `needs_normalization(frame)` is True - either `frame_mean_luma(frame) < 70.0` (`DARK_MEAN_THRESHOLD`) or (`channel_deviation <= 12.0` AND `gray.std() < 30.0`, i.e., low-contrast grayscale) - runs `normalize_for_detection(frame)`: computes global 2nd and 98th percentiles (`STRETCH_PERCENTILES = (2.0, 98.0)`), skips if `span < 8.0` (`MIN_STRETCH_SPAN`), else applies a shared linear stretch `(frame - lo) * (255.0 / span)` clipped to `[0, 255]` (`preprocess.py:72-82`). Detection-only; original frames go to the renderer.
  - **Post-processing (`nudity.py:102-120`):** Converts NudeNet `[x, y, w, h]` to `(x1, y1, x2, y2)` and drops every class not in the 5-label `EXPLICIT_LABELS` set (`FEMALE_BREAST_EXPOSED`, `FEMALE_GENITALIA_EXPOSED`, `MALE_GENITALIA_EXPOSED`, `BUTTOCKS_EXPOSED`, `ANUS_EXPOSED`, `nudity.py:14-20`). Loops one frame at a time; `ProfileSettings.detection_batch_size` is unused (`docs/performance.md:62-65`).
- **CLIP (`pureframe/pipeline/detect/scene_clip.py:1-208`):**
  - Disabled on `HardwareProfile.CPU` (returns neutral `ShotContext` with `safe_score=1.0`, `scene_clip.py:93-96, 141-150`). Loads `openai/clip-vit-large-patch14` on `HIGH`/`MEDIUM`, `openai/clip-vit-base-patch32` on `LOW`, converted to `.half()` when `use_fp16=True` (`scene_clip.py:98-108`).
  - Precomputes L2-normalized text embeddings for 8 prompt groups (31 prompts total: `explicit_act`, `implied_sex_context`, `kissing`, `safe_neutral`, `beach_pool`, `sports_gym`, `museum_gallery`, `medical_clinical`, `scene_clip.py:42-90, 112-137`).
  - **Post-processing (`scene_clip.py:152-197`):** Runs on the middle keyframe only (`cli.py:613-616`), converts BGR to RGB PIL image, computes L2-normalized `image_embeds @ text_embeds.T`, takes max cosine similarity per group, and linearly maps `mapped = max(0.0, min(1.0, (sim + 1.0) * 0.5))`. **Critical flaw:** See Section 9.1 - raw CLIP cosine similarity for unrelated text/images is ~0.15-0.25, so `(sim + 1) * 0.5` maps even unrelated frames to ~0.57-0.63!
  - Unused legacy `SceneDetector` also exists in `pureframe/pipeline/detect/scene.py:10-45` (softmax over 7 prompts, ViT-B/32, never imported by the pipeline).
- **PANNs audio (`pureframe/pipeline/detect/audio.py:45-234`):**
  - Loads `panns_inference.SoundEventDetection(checkpoint_path=None, device=self.device)` (`Cnn14_DecisionLevelMax_mAP=0.385.pth`). Resolves AudioSet-527 label indices by substring search (`_LABEL_PATTERNS`: `speech`, `music`, `moan` -> `("Moan", "Groan", "Female speech")`, `sigh`, `pant` -> `("Pant", "Breath")`, `smack` -> `("Smack", "Kiss")`, `audio.py:57-65, 102-153`).
  - **Pre/post-processing (`audio.py:31-42, 165-218`):** Center-crops shot window to max `10.0s` (`AUDIO_ANALYSIS_WINDOW_SECONDS`), extracts 32 kHz mono WAV via `ffmpeg`, loads via `librosa.load`, zero-pads if `< 32000` samples (1s), runs `self.sed.inference(audio[None, :])`, takes `np.max(framewise, axis=0)`. Computes `moaning = max(moan, sigh)` and `sexual_audio = moaning * 0.6 + panting * 0.2 + smacking * 0.2`.
- **OpenCV Res10 SSD face/mouth detector (`pureframe/pipeline/detect/face.py:10-62`):**
  - Runs only on shots flagged `KISS_INTENSE` or `KISS_LIGHT` with `BLACK_BOX` (`cli.py:771-835`). Resizes frame to `300x300`, mean subtraction `(104.0, 177.0, 123.0)`, confidence `> 0.5`, defines mouth box as the bottom 35% of each detected face (`m_y1 = y2 - int(face_h * 0.35)`, `m_y2 = y2`). Gracefully degrades to `[]` if OpenCV 5 removes `readNetFromCaffe`.

### 3.2 Thresholds, calibration, scene-context gates, and music gate

- **Base strictness presets (`pureframe/config.py:66-70`):** `(nudity, clip, audio)` = `LOW: (0.75, 0.70, 0.80)`, `MEDIUM: (0.55, 0.50, 0.60)`, `HIGH: (0.35, 0.35, 0.40)`. `CUSTOM` uses `config.nudity_threshold`/`clip_threshold`/`audio_threshold`; per-category `threshold_overrides` (`--threshold-*` / `--thresholds` JSON) replace individual values (`config.py:258-281`).
- **Content-type multipliers (`config.py:55-63, 278-280`):** Applied to all three thresholds and capped at `0.99`: `live-action: 1.0`, `animation: 1.3`, `anime: 1.4`, `low-light: 0.85`, `art: 1.5`, `medical: 1.4`.
- **Additional multipliers in `fuse()` (`pureframe/pipeline/fuse.py:131-147`):**
  - `--strict`: `t_mod = 0.85` on nudity, CLIP, audio, and plugin bars.
  - `--guide`: `guide_threshold_factor` (default `0.7`) on nudity bar for overlapping shots.
  - **Scene-context gate (`fuse.py:29-69`):** If `config.scene_context_factor > 1.0` (default `1.4`, range `[1.0, 2.0]`) AND `max(beach_pool_score, sports_score, museum_gallery_score, medical_score) >= 0.60` (`SCENE_CONTEXT_CONFIDENCE`) AND neither `explicit_act_score >= explicit_act_thresh` nor `implied_sex_score >= implied_sex_thresh`, multiplies `nudity_thresh` by `scene_context_factor`.
- **Music / marginal-audio gate (`pureframe/pipeline/detect/audio_gate.py:1-128`):**
  - `segment_audio_profile` decodes the shot to 16 kHz mono `s16le`, computes `rms_db = 20 * log10(max(rms, 1e-9))` and mean Wiener spectral flatness across non-overlapping 8192-sample Hann-windowed FFTs (`audio_gate.py:37-84`).
  - `music_dominant`: `rms_db >= -30.0` AND `spectral_flatness <= 0.15` -> returns `(1.25, 1.25)` (`MUSIC_RAISE_FACTOR`), raising both `moaning_thresh` and `sexual_audio_thresh` by 25%.
  - Otherwise, if `scene_is_sexual` is True and either `moaning_score` or `sexual_audio_score` lies in `[0.5 * bar, bar)`, returns `(0.8, 0.8)` (`MARGINAL_DROP_FACTOR`), dropping both bars by 20%. Music dominance takes precedence (`audio_gate.py:100-128`).

### 3.3 Fusion rules (`pureframe/pipeline/fuse.py:119-281`)

Despite `docs/architecture.md:60` and `docs/evaluation.md:11` calling it "weighted voting", `fuse()` is a 6-step priority waterfall (first match returns):

1. **`NUDITY_EXPLICIT` (`fuse.py:150-173`):** If max score across `NUDITY_EXPLICIT_LABELS` `>= eff_nudity * t_mod * guide_factor * context_factor` -> `Action.BLACK_BOX`. (`NUDITY_PARTIAL_LABELS` is checked into `max_partial_score`, which is never read.)
2. **`SEXUAL_ACT_VISIBLE` (`fuse.py:175-204`):** Base audio bars `sexual_audio_thresh = 0.30 * t_mod * (eff_audio / 0.60)` and `moaning_thresh = 0.35 * t_mod * (eff_audio / 0.60)`, scaled by `audio_gate()`. If `explicit_act_score >= 0.40 * t_mod * (eff_clip / 0.50)` AND `sexual_audio_score >= sexual_audio_thresh` -> `Action.BLACK_BOX` if `has_any_nudity` else `Action.FULL_FRAME_BLUR`; confidence `min(explicit_act, sexual_audio)`.
3. **`SEXUAL_CONTEXT_NO_NUDITY` (`fuse.py:206-219`):** If `implied_sex_score >= 0.45 * t_mod * (eff_clip / 0.50)` AND (`moaning_score >= moaning_thresh` OR `sexual_audio_score >= sexual_audio_thresh`) -> `Action.FULL_FRAME_BLUR`.
4. **`PLUGIN_BOX` (`fuse.py:221-248`):** For each plugin category, if max score `>= eff_plugin[cat] * t_mod` -> `Action.BLACK_BOX`, `plugin_category = cat`. Audio is never consulted.
5. **`KISS_INTENSE` / `KISS_LIGHT` (`fuse.py:250-272`):** If `kissing_score >= 0.50 * t_mod * (eff_clip / 0.50)`: shot duration `>= 2.5s` -> `KISS_INTENSE` (`Action.BLACK_BOX`), else `KISS_LIGHT` (`Action.NONE`, promoted to `Action.BLACK_BOX` in `cli.py:674-675` if `config.strict` is True).
6. **`SAFE` (`fuse.py:274-281`):** `Action.NONE`, confidence `scene_ctx.safe_score`.

Lazy audio gate (`context_audio_needed`, `fuse.py:92-116`) skips PANNs whenever both `explicit_act_score` and `implied_sex_score` are below their thresholds, since branches 2 and 3 are the only consumers of `audio_ctx`.

### 3.4 Adaptive frame sampling, tiling, smoothing, tracking, masks, and padding

- **Sampling (`sample.py:11-20`, `hardware.py:109-166`):** First pass samples `5/3/3/2` evenly spaced keyframes per shot (`HIGH/MEDIUM/LOW/CPU`). Flagged shots densify at stride `1/2/3/5` (`densify_shot`, `densify.py:9-43`), always including `shot.end_frame - 1`.
- **Second pass + tiling (`second_pass.py:1-120`, `tiling.py:1-169`):** On unflagged shots with any first-pass score `>= 0.25` (`SECOND_PASS_FLOOR`) or a guide mark, `rescan_shot` samples at densify stride and runs `tiled_detect_frame` (default `2x2` grid, `0.15` overlap, each tile upscaled via `INTER_CUBIC` to match frame long edge = ~1.74x zoom, remapped to native coords, merged with class-aware greedy NMS at IoU `0.5`) only on frames whose full-frame pass fell below `shot_bar`. Silent shots where `scene_is_sexual()` is True run `closeup_scan` (`2x2`, `0.0` overlap) on existing keyframes.
- **Tracking (`pureframe/tracking/iou_tracker.py:1-78`):** Simple greedy same-label IoU matching (no motion model, no optical flow, no Hungarian matching). In `smooth_detections`, configured with `iou_threshold=0.2, max_age=10` (`smooth.py:30`).
- **Temporal smoothing and hysteresis (`pureframe/pipeline/smooth.py:10-111`):** Per track: linear `np.interp` across gap frames -> `scipy.ndimage.median_filter(size=5, mode="nearest")` on each coordinate (`x1, y1, x2, y2`) when length `>= 5` (replaced `scipy.signal.medfilt` to avoid zero-padding edge freeze). Box EMA and track hysteresis are **explicitly omitted** (docstring at `smooth.py:20-29` states EMA added lag RMSE 1.4-1.5x worse on sparse anchors and hysteresis delayed first-frame blur; note the cited `tests/test_box_ema.py` is `not found` in the repo).
- **Mask shapes and padding (`smooth.py:90-109`, `overlay.py:78-221`):** Axis-aligned rectangles only. Padded by `box_padding_pct = 0.12` on all four sides (`px = w * 0.12`, `py = h * 0.12`, `smooth.py:94-100`). Rendered as hard-edged rectangular ROIs in four modes (`config.py:29-36`): `BLUR` (`cv2.GaussianBlur`, `kernel=51`, `sigma=25.0`), `PIXELATE` (downscale to `16` blocks on long edge + nearest upscale), `BOX` (solid `cv2.rectangle`), or `EMOJI` (PIL color-emoji bitmap strike alpha-blended onto ROI center, falling back to solid black if no system emoji font exists). No feathering, no ellipse/superellipse, and no multi-frame temporal hull.

---

## 4. Rendering

### 4.1 PureFrame smart render, overlay path, and container handling

- **Dirty segment planning (`pureframe/pipeline/render/smart.py:39-167`):** Contiguous dirty frames from `frame_actions` are padded by `0.5s` on each side (`_find_dirty_segments`), converted to seconds, merged, and snapped outward to keyframe timestamps (`_snap_to_keyframes`). Keyframes are probed demux-only via `ffprobe -show_entries packet=pts_time,flags` (`_probe_keyframe_times`, `smart.py:87-130`), skipping packets with `N/A` PTS (so AVI/H.264 falls back to full re-encode). If `dirty_ratio > 0.6` or any step throws, falls back to full re-encode (`apply_censoring`, `smart.py:224-279`). If `frame_actions` is empty, runs pure `-c copy -map 0` (`smart.py:201-205`).
- **Seams and B-frames / open GOP (`smart.py:299-385`):** Avoids `-ss/-to -c copy` for clean chunks (comment notes decode-order B-frame truncation caused a 9.1s output from a 5s clip). Instead splits the input once with `-f segment -segment_times <bounds> -segment_time_delta 0.05 -c copy -map 0 -avoid_negative_ts make_zero -reset_timestamps 1` into `chunk_%04d.mkv`, replaces dirty intervals with re-encoded `dirty_%04d.mkv`, and joins via `-f concat -safe 0 -c copy -map 0` (`smart.py:429-466`). Open-GOP RASL frames and exact chunk frame counts are **not** checked or handled.
- **Audio priming and timestamps:** **Not handled.** Clean chunks carry segment-muxed compressed audio, while dirty chunks mux original audio via input-side `-ss <start:.3f> -to <end:.3f> -c copy` (`utils/ffmpeg.py:611-629`). Concatenating sliced AAC/Opus/MP3 packets without re-encoding or priming alignment introduces audio seam clicks/overlaps and drift across boundaries (`inferred` from FFmpeg `-c copy` concat semantics). Concat list omits `duration` directives (`smart.py:440-449`), non-zero container `start_time` is ignored, and dirty overlay frame lookup assumes `frame_offset = int(round(start * fps))` (`smart.py:406`).
- **Codec-parameter mismatch:** `select_render_encoder` matches the source codec family (`vp8 -> libvpx`, `vp9 -> libvpx-vp9`, `mpeg4 -> mpeg4`, `av1 -> libsvtav1/libaom-av1`, `hevc -> hevc_*`, `h264 -> h264_*`, `utils/ffmpeg.py:232-324`). However, `write_video_with_overlay` hardcodes `pix_fmt: "yuv420p"` (`utils/ffmpeg.py:517`) and does **not** match H.264/HEVC profile, level, SAR, SPS/PPS extradata, or MP4 timescale with the stream-copied chunks. Mismatches either corrupt playback or fail concat (triggering silent full re-encode fallback).
- **Overlay path (`utils/ffmpeg.py:456-642`, `overlay.py:232-287`):** Decodes dirty range to raw 8-bit `bgr24` pipe -> copies each frame into Python/NumPy -> runs OpenCV ROI blur/pixelate/box/emoji -> writes `bgr24` `memoryview` to encoder pipe (`temp_video.mkv`) -> second FFmpeg subprocess remuxes video + sliced audio/subs (`-map 0:v:0 -map 1:a? -map 1:s? -c copy`). HDR10 `master-display` and `max-cll` are re-injected for `libx265` (`utils/ffmpeg.py:534-541`) plus color tags (`color_primaries`, `color_trc`, `colorspace`), but the 8-bit BGR24 pipe destroys 10-bit precision (`docs/KNOWN_LIMITATIONS.md:35`).
- **Container handling:** Explicitly supports `.mp4`, `.mkv`, `.avi`, `.webm` (`tests/test_container_formats.py`), adding `-bsf:v h264_mp4toannexb` when muxing H.264 into `.avi` (`utils/ffmpeg.py:354-362`).

### 4.2 Concrete comparison to PureCut (`src/purecut/adapters/ffmpeg/render.py`)

**What PureFrame handles that PureCut does not:**
1. **HDR10 static metadata re-injection:** PureFrame parses `Mastering display` and `Content light` from stream side data AND first-frame SEI (`probe.py:168-216`, `utils/ffmpeg.py:43-102`) and passes `master-display=...:max-cll=...` to `libx265` (`utils/ffmpeg.py:534-541`). PureCut (`src/purecut/core/media.py:236-265`, `src/purecut/adapters/ffmpeg/render.py:72-95`) preserves 10-bit pixel format, color tags, and `hdr10-opt=1:repeat-headers=1`, but does not extract or re-inject `master-display` / `max-cll`.
2. **WebM and AVI output containers:** PureFrame supports VP8/VP9/AV1 WebM and MPEG-4/Annex-B H.264 AVI (`utils/ffmpeg.py:232-383`, `probe.py:37-68`). PureCut restricts outputs to `.mp4`, `.m4v`, `.mov`, `.mkv` (`render.py:32-33, 250`).
3. **Apple VideoToolbox hardware encoder:** PureFrame probes `h264_videotoolbox` and `hevc_videotoolbox` (`utils/ffmpeg.py:211-225`). PureCut handles `nvenc`, `qsv`, `amf` (`render.py:80-89`), not `videotoolbox`.
4. **Single-pass `-f segment` clean-chunk splitting and `>60%` full-reencode threshold:** PureFrame avoids seeking into the input per clean chunk (`smart.py:229, 338-385`).
5. **Emoji overlay style:** `BlurMode.EMOJI` with PIL color-emoji strike rendering (`overlay.py:121-221`).

**What PureCut handles that PureFrame does not:**
1. **Native 10-bit YUV filtergraph compositing (no 8-bit BGR24 round-trip):** PureCut pipes only a small 1-channel grayscale mask (`mask_size` = 1/8 width at 1080p, `editors/masks.py:43-45`) into an FFmpeg `filter_complex` (`alphamerge` + `overlay`) in native `yuv420p10` / `yuv422p10` / `yuv444p10` (`render.py:203-235`), preserving 10-bit HDR and avoiding full-frame Python copies.
2. **Feathered superellipse masks with 3-frame temporal hull and mask lead:** `MaskPainter` (`editors/masks.py:57-85`) unions `t - dt, t, t + dt` boxes, adds 1 mask pixel of slack, feathers outward only, and leads masks by `0.4` frame (`render.py:224`).
3. **Exact packet `FrameTable`, non-zero start time, and open-GOP verification:** PureCut builds a full PTS/keyframe table (`core/media.py:283-374`), handles VFR natively (`scale = 90000`) without an upfront full transcode, preserves `frames.time(0)` via `-itsoffset` (`render.py:281-282`), writes explicit `duration` per chunk in `ffconcat` (`render.py:390-393`), verifies every chunk's exact packet count via `ffprobe` (`render.py:182-189`), and automatically re-encodes any `copy` chunk that fails due to open GOPs (`render.py:372-377`).
4. **Resumable content-hashed parallel chunk rendering:** `ThreadPoolExecutor` + cached `.mp4` chunks (`render.py:157-180, 378-385`).
5. **Sample-accurate continuous audio rendering:** Decodes full audio tracks via `aresample=async=1:first_pts=0` and renders continuously (`editors/audio.py`), avoiding audio-seam glitches completely.
6. **Subtitles, chapters, timeline cuts/story cards, MP4 faststart/hvc1, safety guards:** Edits embedded and sidecar subtitles (`editors/subtitles.py`), remaps chapters (`render.py:409-417`), adds `-movflags +faststart` and `-tag:v hvc1`, checks free disk space, blocks overwriting inputs, and writes atomically via `.part` files (`render.py:252-352`).

---

## 5. Audio and Profanity

- **Word timing:** `not found`. PureFrame has no speech-to-text / ASR / Whisper module (`pyproject.toml:8`: *"No scene cutting, no audio changes."*).
- **Padding:** `not found` for profanity/audio editing. For PANNs classification only, shots longer than `10.0s` are center-cropped to `10.0s` (`pureframe/pipeline/detect/audio.py:31-42`) and audio shorter than 1s is zero-padded to 32,000 samples (`audio.py:194-195`).
- **Muting / bleeping:** `not found`. All audio tracks are copied unmodified (`-c copy`, `utils/ffmpeg.py:622`; `smart.py:293, 362`). PANNs audio scores only drive visual censoring (`FULL_FRAME_BLUR` / `BLACK_BOX`) in `fuse.py:175-219`.
- **Subtitle handling:** `not found` beyond stream-copy pass-through (`-map 1:s? -c copy` in `utils/ffmpeg.py:620-622`, `-c:s copy` in `probe.py:121`). `docs/KNOWN_LIMITATIONS.md:53` lists subtitle shift at smart-render segment boundaries as an accepted limitation.
- **Languages:** `not found` (no speech/lexicon pipeline). `audio_gate.py:16-17` and `docs/KNOWN_LIMITATIONS.md:48` state PANNs hears non-verbal sounds, not words (note `KNOWN_LIMITATIONS.md:48` inaccurately calls PANNs an "English-trained classifier" even though AudioSet classes are non-linguistic sound events).

---

## 6. Evaluation

### 6.1 `BENCHMARKS.md` and `bench-report.json`

- **What they actually measure:** `pureframe bench --duration 30 --reps 3` (`pureframe/bench.py:45-248`) generates a **30s 720p (1280x720, 30 fps) synthetic `testsrc2` video** overlaid with two moving solid skin-colored `drawbox` rectangles (`0xE0AC69`, `0xD8A074`) plus silent `anullsrc` mono audio (`bench.py:45-99`).
- **Actual numbers (`bench-report.json`, v0.1.0b16, Linux 7.1.5, i5-10400F 12 threads, RTX 3060 12 GB, FFmpeg 6.1.1):**
  - **CPU:** median `2.96s` (reps: `4.37s, 2.96s, 2.87s`), `flagged_median: 0`; phase medians: `scene_detect 0.701s`, `extract 0.365s`, `detect_nudity 0.213s`, `detect_clip 0.0s`, `fuse 0.0s`, `render 0.066s` (sum `1.353s`; ~1.6s unmeasured startup/model-init/hashing overhead).
  - **LOW:** median `15.07s` (reps: `16.44s, 15.07s, 14.59s`), `flagged_median: 1`; phase medians: `render 4.131s`, `detect_faces 4.049s`, `scene_detect 0.638s`, `extract_kiss 0.546s`, `extract 0.396s`, `detect_nudity 0.117s`, `detect_audio 0.078s`, `detect_clip 0.015s`.
  - **MEDIUM:** median `16.16s` (reps: `19.22s, 16.15s, 16.16s`), `flagged_median: 1`; phase medians: `detect_faces 5.764s`, `render 3.999s`, `scene_detect 0.729s`, `extract_kiss 0.676s`, `extract 0.361s`, `detect_audio 0.067s`, `detect_nudity 0.057s`, `detect_clip 0.024s`.
  - **HIGH:** median `23.68s` (reps: `24.96s, 23.28s, 23.68s`), `flagged_median: 1`; phase medians: `detect_faces 12.228s`, `render 3.971s`, `extract_kiss 1.616s`, `scene_detect 0.890s`, `extract 0.371s`, `detect_nudity 0.098s`, `detect_audio 0.067s`, `detect_clip 0.031s`.
- **What actually happened (hidden flaw):** `bench.py:51-53` claims the skin boxes give NudeNet something to fire on, **but NudeNet never fired (`densify` is absent from every profile in `bench-report.json`)**. Instead, GPU profiles ran `detect_audio`, `extract_kiss`, and `detect_faces` because CLIP's broken `(sim + 1) * 0.5` mapping false-flagged the synthetic `testsrc2` clip as `KISS_INTENSE`! On CPU (CLIP disabled), `flagged_median` dropped to `0` (`render 0.066s` stream copy).
- **Self-reported / estimated numbers in `BENCHMARKS.md`:**
  - Legacy pre-offensive 30s 1080p zero-detection clip (`BENCHMARKS.md:28-52`, author's RTX 3060): `HIGH 25.96s (~78 min / ~28 fps)`, `MEDIUM 41.23s (~124 min / ~18 fps)`, `LOW 27.83s (~83 min / ~26 fps)`, `CPU 21.37s (~64 min / ~34 fps)`.
  - Other GPUs/Apple Silicon (`BENCHMARKS.md:54-64`): RTX 4090 `~30 min`, RTX 4070 `~50 min`, GTX 1650 `~120 min`, M2 Pro `~90 min`, M4 Max `~35 min` - all explicitly marked `(estimated, not measured)`.

### 6.2 `eval-baseline.json`, `pureframe/eval/__init__.py`, and `scripts/check_eval_parity.py`

- **Dataset:** 55 synthetic 480x640 frames across 8 genres (20 expected explicit, 35 expected safe; `pureframe/eval/__init__.py:148-550`; note `cli.py:1945` still says "50 synthetic scenarios"). Every frame is flat colored rectangles with a `7x7` Gaussian blur, uniform `[-10, 10]` noise, and `[-18, 18]` horizontal gradient (`eval/__init__.py:553-684`). Only `NudityDetector` on `HardwareProfile.CPU` is evaluated (CLIP, PANNs, fusion, second-pass, and tiling are never invoked).
- **Actual numbers in `eval-baseline.json` (v0.2.4, 2026-09-17):**
  - `total_scenes: 55`
  - `precision: 0.0`, `recall: 0.0`, `f1_score: 0.0`, `false_positive_rate: 0.0`, `accuracy: 0.6364` (0 TP, 0 FP, 20 FN, 35 TN across every threshold from `0.3` to `0.9`, `eval-baseline.json:4-182`).
  - **Every single one of the 55 scenarios has `"confidence": 0.0` and `"labels": {}`** (`eval-baseline.json:184-945`).
- **Implication for CI gate:** `scripts/check_eval_parity.py:106-107` skips metrics when `base == 0.0 and cur == 0.0`, and `compare_signatures` (`check_eval_parity.py:34-68`) compares 55 empty `{}` dicts against 55 empty `{}` dicts. Therefore, the "eval-parity CI gate" cited across `docs/performance.md:8-10, 88-93` and `quantize.py:5-7` as proof that int8 quantization preserves accuracy actually verifies **nothing** - a broken model outputting all zeros passes green.

### 6.3 `pureframe/eval/real_footage.py` and `scripts/score_real_footage.py`

- Implements shot-level time-coverage precision, recall, and F1 against user-authored JSON marks (`{"ranges": [{start, end, category?}]}`) with configurable boundary tolerance (default `0.5s`, `real_footage.py:143-197`) and privacy-safe SHA-256 JSONL logging (`real_footage.py:251-318`).
- **Actual real-footage results in the repo:** `not found`.

---

## 7. Hardware and Performance Facts Stated

- **Author's test machine (`BENCHMARKS.md:10-16, 36-44`, `VERIFICATION_NOTES.md:5-13`):** Pop!_OS 24.04 (Linux kernel `7.1.5` in Sept 2026 / `6.18.7` in May 2026), Intel Core i5-10400F @ 2.90 GHz (6 cores / 12 threads), NVIDIA RTX 3060 (12 GB VRAM, 11 GB free), Python `3.13.12`, PyTorch `2.11.0+cu130`, CUDA `13.0`, FFmpeg `6.1.1`.
- **How measured:**
  - Current (`pureframe/bench.py:139-248`): In-process Typer `CliRunner` invoking `pureframe process --profile <P> --force`, wall-clock via `time.perf_counter()`, per-phase breakdown via `PhaseTimers` (`pureframe/utils/timing.py:15-44`), checkpoint isolated via `PUREFRAME_DATA_DIR`, model cache kept warm across 3 reps, medians reported.
  - Legacy (`scripts/run_benchmarks.sh:1-20`): Shell `date +%s.%N` around `pureframe process` on a 30s 1080p synthetic clip, wiping `~/.cache/pureframe` before each profile.
- **Hardware profiles (`pureframe/hardware.py:72-166`):**
  - Auto-detected via `torch.cuda.mem_get_info(cuda_device)[0]`: `>=11 GB -> HIGH`, `>=6 GB -> MEDIUM`, `>=3 GB -> LOW`, else `CPU`. **No MPS/CoreML/DirectML support** despite `docs/architecture.md:104` mentioning MPS.
  - Knobs (`detection_resolution`, `sample_keyframes_per_shot`, `densify_every_n_frames`, `scene_frame_skip`, `encoder_preset`, `keep_models_loaded`, `use_fp16`):
    - `HIGH`: 1080px, 5 kf, densify 1, skip 0, `medium`, keep=True, fp16=True.
    - `MEDIUM`: 720px, 3 kf, densify 2, skip 1, `faster`, keep=True, fp16=True.
    - `LOW`: 540px, 3 kf, densify 3, skip 2, `veryfast`, keep=False, fp16=True.
    - `CPU`: 480px, 2 kf, densify 5, skip 2, `veryfast`, keep=False, fp16=False.
- **ETA calibration (`pureframe/eta.py:21-41`):** Derived from `bench-report.json` (`(total - render) / 900`): `ANALYSIS_SPF` = `CPU 0.0032`, `LOW 0.0122`, `MEDIUM 0.0135`, `HIGH 0.0219` s/frame; `REENCODE_SPF` = `CPU 0.020` (unmeasured estimate, `eta.py:31-33`), `GPU 0.0046` s/frame; `COPY_SPF = 0.0001` s/frame.
- **Stated optimization claims (`docs/performance.md:14-27`):** Seek-based extraction (removes quadratic frame-0 decode), persistent ONNX session, lazy audio gate, `scene_frame_skip` (2-3x faster scene detect), x264 presets (2-3x faster encode), `memoryview` pipe write, extraction/inference thread overlap, int8 CPU quantization ("2-4x CPU inference" - no isolated before/after quantization benchmark is recorded in the repo).

---

## 8. Ranked Reuse List

All reusable PureFrame code is under the **MIT License** (`LICENSE:1-21`). Porting any snippet into Apache-2.0 PureCut requires retaining the PureFrame MIT copyright and permission notice in file headers or `THIRD_PARTY_NOTICES` (compatible with Apache-2.0).

### A. Meaningful improvements over what PureCut currently has

#### 1. HDR10 static metadata (`master-display` + `max-cll`) stream & first-frame SEI probing and `libx265` re-injection
- **Source:** `pureframe/utils/ffmpeg.py:47-102, 534-541` and `pureframe/pipeline/probe.py:168-216`
- **What it does:** Parses Mastering Display and Content Light Level side data (both stream-level and frame-level SEI via `ffprobe -show_frames -read_intervals %+#1`) and formats `master-display=G(...)B(...)R(...)WP(...)L(...)` and `max-cll=cll,fall` for `libx265 -x265-params`.
- **Dependencies:** Stdlib + `ffprobe` (already in PureCut).
- **Licence obligation:** MIT attribution notice.
- **Target PureCut module:** `src/purecut/core/media.py` (`_video` / `probe`) and `src/purecut/adapters/ffmpeg/render.py` (`_video_codec`).
- **Expected benefit:** High. PureCut already keeps a true 10-bit pipeline and sets `hdr10-opt=1:repeat-headers=1` (`render.py:78`), so adding `master-display` and `max-cll` finishes true HDR10 preservation on re-encoded chunks.
- **Risk:** Low. Guard against missing chromaticity keys so zeroed `G(0,0)` strings are never emitted (PureFrame's helper defaults missing coords to `"0"`, which should be hardened to require all chromaticity keys before emitting).

```python
# pureframe/utils/ffmpeg.py:59-83 (excerpt, 24 lines)
def _master_display_from_side_data(side_data: dict) -> str:
    def coord(key: str) -> str:
        return str(int(round(_parse_fraction(side_data.get(key, "0")) * 50000)))

    def luminance(key: str, default: int) -> str:
        raw = side_data.get(key)
        if not raw:
            return str(default)
        return str(int(round(_parse_fraction(raw) * 10000)))

    return (
        f"G({coord('green_x')},{coord('green_y')})"
        f"B({coord('blue_x')},{coord('blue_y')})"
        f"R({coord('red_x')},{coord('red_y')})"
        f"WP({coord('white_point_x')},{coord('white_point_y')})"
        f"L({luminance('max_luminance', 10000000)},{luminance('min_luminance', 1)})"
    )
```

#### 2. Detection-only dark and low-contrast grayscale percentile stretch
- **Source:** `pureframe/pipeline/detect/preprocess.py:21-82`
- **What it does:** Detects dark frames (`mean_luma < 70`) or low-contrast grayscale frames (`channel_deviation <= 12` and `luma_std < 30`) and applies a shared-channel 2nd-98th percentile linear stretch (skipped if `span < 8` to avoid amplifying flat noise).
- **Dependencies:** `cv2`, `numpy` (already in PureCut).
- **Licence obligation:** MIT attribution notice.
- **Target PureCut module:** `src/purecut/analyzers/scan.py` and `src/purecut/analyzers/vision.py` (adapt BGR->RGB since PureCut frames are RGB).
- **Expected benefit:** Medium-High. Improves detection recall on dim cinema scenes and dark B&W films without touching rendered output pixels or box coordinates.
- **Risk:** Low-Medium. May slightly raise false positives on dark non-explicit scenes; should be tested against PureCut's Marqo ViT-tiny and CLIP thresholds (or gated to dark frames only, or used during second-pass screening).

```python
# pureframe/pipeline/detect/preprocess.py:66-82 (17 lines)
def needs_normalization(frame: np.ndarray) -> bool:
    return is_dark_frame(frame) or is_low_contrast_grayscale(frame)

def normalize_for_detection(frame: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(frame, STRETCH_PERCENTILES)
    span = float(hi) - float(lo)
    if span < MIN_STRETCH_SPAN:
        return frame
    stretched = (frame.astype(np.float32) - float(lo)) * (255.0 / span)
    return np.clip(stretched, 0, 255).astype(np.uint8)
```

#### 3. Overlapping tile grid + coordinate remapping + class-aware NMS for small/distant detections
- **Source:** `pureframe/pipeline/detect/tiling.py:25-169` (and candidate-gated pattern in `pureframe/pipeline/second_pass.py:40-109`)
- **What it does:** Splits a frame into an overlapping `grid` (default `2x2`, `overlap=0.15`), upscales each tile so its long edge matches the frame long edge, runs the detector, maps boxes back to native coordinates, and merges boundary duplicates with class-aware greedy NMS (`iou_threshold=0.5`).
- **Dependencies:** `cv2`, `numpy` (already in PureCut).
- **Licence obligation:** MIT attribution notice.
- **Target PureCut module:** `src/purecut/analyzers/vision.py` (`find_people`, opt-in `find_exposed`, and/or candidate-frame rescan in `analyzers/scan.py`).
- **Expected benefit:** Medium-High. Catches distant or small figures/exposed regions on uncertain frames without 4x-ing whole-film scan cost.
- **Risk:** Low. Must stay candidate-gated (e.g., frames in review band or flagged by whole-frame NSFW/CLIP where box localization returned nothing) to avoid 4x inference cost.

```python
# pureframe/pipeline/detect/tiling.py:25-56 (excerpt, 22 lines)
def tile_grid(
    width: int, height: int, grid: tuple[int, int] = (2, 2), overlap: float = 0.15
) -> list[Tile]:
    if width <= 0 or height <= 0:
        raise ValueError(f"frame must be non-empty, got {width}x{height}")
    cols, rows = max(1, int(grid[0])), max(1, int(grid[1]))
    overlap = min(max(overlap, 0.0), 0.9)

    def _axis(total: int, n: int) -> list[tuple[int, int]]:
        cell = total / n
        size = min(total, int(np.ceil(cell * (1 + overlap))))
        if n == 1 or size >= total:
            return [(0, total)]
        starts = [round(i * (total - size) / (n - 1)) for i in range(n)]
        return [(s, size) for s in starts]

    return [(x, y, tw, th) for y, th in _axis(height, rows) for x, tw in _axis(width, cols)]
```

#### 4. Shot/interval real-footage evaluation harness (`score_ranges` + privacy-safe JSONL)
- **Source:** `pureframe/eval/real_footage.py:39-197`
- **What it does:** Compares predicted intervals against hand-marked JSON ranges (`{"ranges": [{start, end, category?}]}`) using disjoint interval union, tolerance-widened overlap (`0.5s`), precision/recall/F1 per category, missed/extra span reporting, and SHA-256-only JSONL logging.
- **Dependencies:** Python stdlib only.
- **Licence obligation:** MIT attribution notice.
- **Target PureCut module:** New evaluation/testing utility (e.g., `tests/` or `scripts/`) scoring PureCut EDL/signal outputs on real user-owned clips.
- **Expected benefit:** Medium. PureCut has no built-in interval precision/recall evaluator for real movies yet; privacy-safe SHA-256 logs allow tracking threshold changes safely.
- **Risk:** Very low. Pure math helper; zero runtime risk to production pipeline.

```python
# pureframe/eval/real_footage.py:109-123 (15 lines)
def _overlap_seconds(
    a: list[tuple[float, float]], b: list[tuple[float, float]]
) -> float:
    total, i, j = 0.0, 0, 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total
```

#### 5. Benign high-skin neutral prompts (concept only, not PureFrame's cosine math)
- **Source:** `pureframe/pipeline/detect/scene_clip.py:70-90` (`beach_pool`, `sports_gym`, `museum_gallery`, `medical_clinical`)
- **What it does:** Adds explicit museum/painting/statue, medical/surgery, and sports/gym prompts so CLIP distinguishes benign high-skin contexts from nudity.
- **Dependencies:** None (PureCut's `ClipModel` already caches text embeddings).
- **Licence obligation:** None for prompt concept; MIT notice if copying verbatim prompt strings.
- **Target PureCut module:** `src/purecut/analyzers/vision.py:44-66` (`PROMPTS["neutral"]`).
- **Expected benefit:** Low-Medium. PureCut already has `"a person at the beach"` and `"a baby"`, and uses proper temperature-scaled contrastive softmax (`100.0 * v @ text.T`, `vision.py:114`). Adding art/statue, medical/surgery, and gym/wrestling prompts to `PROMPTS["neutral"]` is a cheap, clean false-positive reducer.
- **Risk:** Low (rebuild cached `.npy` text embedding automatically via prompt hash in `vision.py:85`).

#### 6. Apple VideoToolbox hardware encoder + cheap spectral music-dominance proxy (conditional)
- **Source:** `pureframe/utils/ffmpeg.py:211-225` (`*_videotoolbox`) and `pureframe/pipeline/detect/audio_gate.py:37-102` (`flatness_of_spectrum`, `segment_audio_profile`, `music_dominant`).
- **What they do:** Adds macOS hardware encoding (`h264_videotoolbox`, `hevc_videotoolbox`) to PureCut's `_video_codec`; spectral flatness + RMS dBFS gives a model-free music detector if PureCut later adds non-verbal audio screening.
- **Dependencies:** Stdlib + NumPy + FFmpeg.
- **Licence obligation:** MIT attribution notice.
- **Target PureCut module:** `src/purecut/adapters/ffmpeg/render.py:80-89` (VideoToolbox); future audio analyzer (music gate).
- **Expected benefit:** Low-Medium (only matters on macOS or if PureCut adds audio-event detection).
- **Risk:** Low (`videotoolbox` uses `-q:v` rather than `-crf`, so do not copy PureFrame's `_quality_args` bug that passes `-crf` to hardware encoders).

---

### B. Not worth reusing (skip)

| PureFrame component (`path:lines`) | Why not worth it for PureCut |
|---|---|
| **Smart renderer & overlay pipe** (`pipeline/render/smart.py:1-539`, `overlay.py:1-287`, `utils/ffmpeg.py:456-642`) | PureCut's `adapters/ffmpeg/render.py` + `editors/masks.py` is already far stronger: native 10-bit YUV filtergraph compositing, feathered superellipse masks with 3-frame temporal hull, exact `FrameTable` PTS, `ffconcat` durations, per-chunk packet verification, open-GOP fallback, continuous sample-accurate audio, and parallel cached chunks. |
| **IoU tracker & median smoother** (`tracking/iou_tracker.py:1-78`, `pipeline/smooth.py:10-111`) | PureCut's `editors/tracking.py` (`FlowTracker` with forward-backward LK optical flow, appearance verification, multi-scale template re-acquisition, bidirectional blending, uncertainty expansion, RDP simplification) strictly outperforms greedy IoU + linear interp. |
| **CLIP classifier** (`pipeline/detect/scene_clip.py:1-208`) | Pulls in PyTorch + `transformers`, loads a 1.7 GB model on HIGH/MEDIUM, and uses broken `(sim + 1) * 0.5` scoring. PureCut's ONNX INT8 `ClipModel` (`analyzers/vision.py:70-119`) is lighter, faster, multi-template, and uses proper contrastive softmax. |
| **NudeNet wrapper & dynamic quantizer** (`detect/nudity.py:1-127`, `detect/quantize.py:1-49`) | PureCut already runs opt-in `nudenet-320n` directly via ONNX Runtime (`analyzers/vision.py:143-174`) without the `nudenet` package's AGPL-3.0 mandatory dependency trap or wrapper quirks. |
| **PANNs audio classifier** (`detect/audio.py:45-234`) | Heavy PyTorch + `librosa` + `torchlibrosa` + `matplotlib` footprint, CC-BY-4.0 327 MB checkpoint downloaded via `os.system('wget')` (breaks Windows), silently falls back to CPU on `"cuda:0"`, and maps `"Female speech"` as `"moan"` fallback. |
| **OpenCV Caffe face detector** (`detect/face.py:1-62` + 10.67 MB `.caffemodel`) | Deprecated Caffe DNN removed in OpenCV 5, unverified weights license, naive bottom-35% mouth heuristic. |
| **SQLite `CheckpointStore`** (`checkpoint.py:1-178`) | PureCut's `Workspace` (`core/workspace.py`) already caches every stage and render chunk atomically without slow full-file SHA-256 startup reads or re-running shot detection on resume. |
| **Entry-point plugin API** (`plugin_api.py:1-177`) | PureCut is provider-agnostic via validated JSON `signals.schema.json` + `FrameModel` protocol, which cleanly decouples external agents/detectors without tight in-process coupling. |
| **Synthetic eval suite** (`eval/__init__.py:1-781`, `scripts/check_eval_parity.py:1-133`) | Colored rectangles produce `0.0` F1 and empty `{}` signatures across all 55 scenes, creating a false sense of test coverage. |

---

## 9. Weaknesses and Bugs in PureFrame to Avoid

1. **Broken CLIP score mapping triggers pervasive false positives (`pureframe/pipeline/detect/scene_clip.py:182-186`):** Mapping raw cosine similarity `[-1, 1]` via `(sim + 1.0) * 0.5` puts orthogonal vectors (`sim = 0`) at `0.50` and typical unrelated CLIP pairs (`sim = 0.15-0.25`) at `0.575-0.625` - above `explicit_act_thresh` (`0.40`), `implied_sex_thresh` (`0.45`), and `kissing_thresh` (`0.50`). Proven by `bench-report.json`: GPU profiles false-flagged the synthetic `testsrc2` clip as `KISS_INTENSE` and triggered `detect_audio`, `extract_kiss`, and `detect_faces`.
2. **Vacuous `eval-parity` CI gate (`eval-baseline.json:4-945`, `scripts/check_eval_parity.py:106-107`):** All 55 baseline scenarios have `confidence: 0.0` and `labels: {}`. Skipping `0.0 == 0.0` metrics and comparing empty dicts means CI passes even if quantization destroys model weights.
3. **PANNs silently pinned to CPU on GPU machines (`pureframe/pipeline/detect/audio.py:92-98`, `pureframe/hardware.py:62`):** PureFrame passes `device="cuda:0"` to `panns_inference.SoundEventDetection`, whose upstream code (`panns_inference/inference.py`) checks `if device == 'cuda'` (exact string equality) and silently falls back to `'cpu'`. Upstream also downloads weights via `os.system('wget ...')`, failing on stock Windows.
4. **Severe licence hygiene failures (`pyproject.toml:10, 29`, `pureframe/data/res10_300x300_ssd_iter_140000.caffemodel`):** Ships mandatory AGPL-3.0 `nudenet` under an MIT claim, omits CC-BY-4.0 attribution for PANNs weights, and commits a 10.67 MB OpenCV Caffe binary with no license or Apache-2.0 notice.
5. **VFR mismatch in plugin densification (`pureframe/cli.py:183`):** `_densify_plugin_shot` extracts frames from `config.input_path` instead of `config.analysis_source`, misaligning frame indices on VFR videos converted to CFR.
6. **`scene_context_factor` drops `--strict` multiplier (`pureframe/pipeline/fuse.py:51-52` vs `84-85, 134-135`):** Computes `explicit_act_thresh` and `implied_sex_thresh` without `t_mod = 0.85`, so under `--strict` the benign context gate can stay active on shots that `scene_is_sexual()` considers sexual.
7. **Audio-seam and codec-parameter hazards in smart render (`pureframe/pipeline/render/smart.py:338-466`, `pureframe/utils/ffmpeg.py:517, 611-629`):** Concatenates sliced stream-copied compressed audio without priming compensation; hardcodes `pix_fmt: "yuv420p"` (destroying 10-bit HDR and breaking 10-bit concat); never matches H.264/HEVC profile/level/SPS/PPS/timescale or checks chunk frame counts; passes `-crf` directly to hardware encoders (`nvenc`/`qsv`/`amf`/`videotoolbox`) in `_quality_args` (`utils/ffmpeg.py:365-383`, though `-crf` is ignored or rejected by several HW encoders).
8. **Dangerous audio label fallback (`pureframe/pipeline/detect/audio.py:61`):** `_LABEL_PATTERNS["moan"] = ("Moan", "Groan", "Female speech")` maps ordinary female speech as moaning if `"Moan"`/`"Groan"` are absent.
9. **Dead code, stale docs, and dependency hazards:**
   - `pyproject.toml:26-27` installs both `opencv-python-headless` and `opencv-python` simultaneously (pip `cv2` namespace collision).
   - `NUDITY_PARTIAL_LABELS` (`fuse.py:19-23, 159-161`), `Category.VIOLENCE_GORE` (`shots.py:29`), `detection_batch_size` (`hardware.py:20`), and `detect/scene.py` are dead/unwired.
   - `docs/architecture.md:54, 104-112` contradicts code (`ViT-B/32` vs `ViT-L/14`, VRAM tiers `8/4/2 GB` vs `11/6/3 GB`, MPS listed as supported).
   - `checkpoint.py:11-23` hashes entire multi-GB input files via SHA-256 on startup; `cli.py:443-451` re-runs full PySceneDetect on cached jobs; `apply` re-transcodes VFR inputs from scratch (`cli.py:1304`).
   - `overlay.py:50-75` rescales boxes using the *current* profile's `detection_resolution` instead of storing normalized `[0, 1]` coordinates like PureCut, risking box misalignment if a plan is applied under different settings.
