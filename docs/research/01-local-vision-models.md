# Vision & Content-Safety Model Research Report (Local CPU-Only ONNX Pipeline)

- **Target Environment:** Windows 11, Python 3.12, CPU-only (AMD Ryzen 7 5700U, 16 GB RAM, no NVIDIA GPU), `onnxruntime` (current PyPI version: `1.32.0`, MIT, `onnxruntime-1.32.0-cp312-cp312-win_amd64.whl` = 15.93 MiB).
- **Use Case:** Open-source family-friendly movie filter detecting nudity, kissing/intimacy, explicit scenes, and graphic gore (while avoiding false cuts on ordinary action fights) to blur regions or cut scenes locally.
- **Verification Date:** 2026-12-26. All sizes reported in binary MiB (`bytes / 1,048,576`) alongside exact byte counts where retrieved from primary APIs/manifests. Items not directly confirmed on a primary source are explicitly marked **"not verified"**.

---

## 1. NudeNet & Region-Box Nudity Detectors

### 1.1 NudeNet (`nudenet`)
- **Primary URLs:**
  - PyPI: https://pypi.org/project/nudenet/ (JSON API: https://pypi.org/pypi/nudenet/json)
  - GitHub repo (default branch `v3`): https://github.com/notAI-tech/NudeNet
  - Source code: https://github.com/notAI-tech/NudeNet/blob/v3/nudenet/nudenet.py
  - `setup.py`: https://github.com/notAI-tech/NudeNet/blob/v3/setup.py
  - `MANIFEST.in`: https://github.com/notAI-tech/NudeNet/blob/v3/MANIFEST.in
- **Current PyPI Version:** `3.4.2` (`nudenet-3.4.2-py3-none-any.whl`, 10.10 MiB; `nudenet-3.4.2.tar.gz`, 10.11 MiB).
- **Licence (CRITICAL CONFLICT):**
  - **PyPI metadata & `setup.py`:** declares `license="MIT"` and trove classifier `License :: OSI Approved :: MIT License` (https://github.com/notAI-tech/NudeNet/blob/v3/setup.py).
  - **Repository `LICENSE` & `LICENSE.md`:** **GNU Affero General Public License v3.0 (AGPL-3.0)** (34,523 bytes; https://github.com/notAI-tech/NudeNet/blob/v3/LICENSE).
  - **Model Weights Licence:** No separate permissive license exists for the weights. The README (`https://github.com/notAI-tech/NudeNet/blob/v3/README.md`) explicitly states that both `320n` and `640m` are based on **Ultralytics YOLOv8n** and **Ultralytics YOLOv8m**, which are themselves **AGPL-3.0** (`https://github.com/ultralytics/ultralytics/blob/main/LICENSE`). Therefore, NudeNet's weights and repo carry **AGPL-3.0 copyleft encumbrance** despite the stale `MIT` string in `setup.py`.
- **ONNX Bundling & Model Sizes:**
  - **`320n.onnx` (default):** **Bundled directly inside the PyPI wheel** (`MANIFEST.in` has `include nudenet/320n.onnx`; `setup.py` has `package_data={'nudenet': ['nudenet/320n.onnx']}`). Exact size in repo: **12,150,158 bytes (11.59 MiB)**.
  - **`640m.onnx` (optional higher-accuracy model):** NOT bundled in the wheel; README links to `https://github.com/notAI-tech/NudeNet/releases/download/v3.4-weights/640m.onnx`. Exact ONNX byte size: **not verified** directly from upstream (the `notAI-tech/NudeNet/releases` endpoints currently return HTTP 302 redirect to `github.com/login` for unauthenticated requests). For reference only, community mirrors `vladmandic/nudenet` and `SD-Next/NudeNet` host `nudenet-v34-640m.pt` at 52,023,681 bytes (49.61 MiB), suggesting an FP32 ONNX export around ~99–105 MiB (inferred, not verified).
- **Input Sizes:**
  - `320n.onnx`: `320 x 320` RGB (`inference_resolution=320`, default).
  - `640m.onnx`: `640 x 640` RGB (`inference_resolution=640`).
  - Preprocessing (`_read_image` in `nudenet/nudenet.py`): square-pads bottom and right with black (`cv2.copyMakeBorder`), resizes to `(target_size, target_size)`, rescales by `1/255.0`, swaps R/B channels.
- **Exact Class Labels (18 classes, verified from `__labels` in `nudenet/nudenet.py`):**
  1. `FEMALE_GENITALIA_COVERED`
  2. `FACE_FEMALE`
  3. `BUTTOCKS_EXPOSED`
  4. `FEMALE_BREAST_EXPOSED`
  5. `FEMALE_GENITALIA_EXPOSED`
  6. `MALE_BREAST_EXPOSED`
  7. `ANUS_EXPOSED`
  8. `FEET_EXPOSED`
  9. `BELLY_COVERED`
  10. `FEET_COVERED`
  11. `ARMPITS_COVERED`
  12. `ARMPITS_EXPOSED`
  13. `FACE_MALE`
  14. `BELLY_EXPOSED`
  15. `MALE_GENITALIA_EXPOSED`
  16. `ANUS_COVERED`
  17. `FEMALE_BREAST_COVERED`
  18. `BUTTOCKS_COVERED`
- **Box Output Format (verified from `_postprocess` in `nudenet/nudenet.py`):**
  - Python API returns `list[dict]`: `{"class": str, "score": float, "box": [int(x), int(y), int(w), int(h)]}` where `(x, y)` is the **top-left corner** and `(w, h)` is width/height in **original image pixel coordinates** (clipped to image bounds).
  - Raw ONNX tensor is standard YOLOv8 `[1, 22, N]` (transposed to `[N, 22]`: `[cx, cy, w, h]` + 18 class scores), pre-filtered at `max_score >= 0.2`, then `cv2.dnn.NMSBoxes(..., score_threshold=0.25, nms_threshold=0.45)`.
- **Known Weaknesses & Maintenance Status:**
  - **AGPL-3.0 / YOLOv8 license trap** (incompatible with MIT/Apache-2.0 distribution without AGPL compliance).
  - **Low maintenance:** README banner explicitly states: *"I have become busy with other stuff in the last years... Looking for interested maintainer"*. Upstream releases link currently redirects to GitHub login.
  - **Code bug in `nudenet/nudenet.py`:** `_read_image` calls `cv2.cvtColor(mat, cv2.COLOR_RGBA2BGR)` unconditionally on `cv2.imread` BGR arrays (dropping/corrupting channel assumptions depending on OpenCV version/input channels), and hardcodes `providers` commented out in `NudeDetector.__init__`.
  - **Detection limitations (inferred from architecture/resolution & community reports):** `320x320` input loses small or distant regions in 1080p/4K widescreen movies (due to square padding further shrinking vertical resolution to ~180px on 16:9 frames); single-frame only (flickers across video frames); prone to false positives on skin-colored arms/knees/cleavage/close-ups and misses heavily shadowed or motion-blurred cinema scenes; cannot detect kissing, clothed intimacy, or gore.
- **Verification:** Confirmed on primary PyPI JSON API and primary GitHub `v3` source files (`LICENSE`, `setup.py`, `MANIFEST.in`, `README.md`, `nudenet/nudenet.py`); `640m.onnx` exact byte size not verified due to GitHub login redirect.

### 1.2 Region-Box Successors & Alternatives to NudeNet

| Project / Repo ID | Primary URL | Version / Files & Sizes | Classes | Licence & Primary URL | Assessment |
|---|---|---|---|---|---|
| `deepghs/nudenet_onnx` | https://huggingface.co/deepghs/nudenet_onnx | `320n.onnx` (12,150,158 B / 11.59 MiB), `nms-yolov8.onnx` (3,096 B) | Same 18 NudeNet classes | HF card tags `apache-2.0` (https://huggingface.co/deepghs/nudenet_onnx/raw/main/README.md) — **CONFLICT** | Exact byte-for-byte re-upload of NudeNet's `320n.onnx` (AGPL-3.0 / YOLOv8). Do **not** treat as clean Apache-2.0. Confirmed on primary HF API. |
| `erax-ai/EraX-Anti-NSFW-V1.1` | https://huggingface.co/erax-ai/EraX-Anti-NSFW-V1.1 | `.pt` only (no ONNX in repo): `erax-anti-nsfw-yolo11n-v1.1.pt` (5.20 MiB), `...s...pt` (18.27 MiB), `...m...pt` (38.62 MiB) | 5 classes: `anus`, `make_love`, `nipple`, `penis`, `vagina` | HF card claims `apache-2.0` (https://huggingface.co/erax-ai/EraX-Anti-NSFW-V1.1/raw/main/README.md) — **CONFLICT**: `base_model: Ultralytics/YOLO11` (AGPL-3.0) | Interesting `make_love` class, trained on 40,192 private internet images, but fine-tuned from AGPL-3.0 Ultralytics YOLO11 with no ONNX export provided. Confirmed on primary HF API. |
| `Pakaho-q1/yolo26-nsfw-labels` | https://huggingface.co/Pakaho-q1/yolo26-nsfw-labels | `v1/yolo26s-nsfw_v1.onnx` (18.27 MiB), `v3/yolo26s-nsfw_v3.onnx` (36.42 MiB) | 19 classes (NudeNet 18 + `HAND`) | **AGPL-3.0** (https://huggingface.co/Pakaho-q1/yolo26-nsfw-labels/raw/main/README.md) | Actively maintained (4,347 recent downloads), honest about AGPL-3.0 (Ultralytics YOLO26), includes ONNX. Unsuitable if avoiding AGPL-3.0. Confirmed on primary HF API. |

- **Bottom line on Section 1:** **No actively maintained, permissively licensed (MIT/Apache-2.0) anatomical nudity bounding-box detector with clean non-AGPL weights was found.** Every widely used nudity box detector (`NudeNet`, `EraX`, `yolo26-nsfw-labels`) is derived from AGPL-3.0 Ultralytics YOLO. For a strictly permissive open-source pipeline, pair a **permissive whole-frame NSFW classifier** (Section 2) with a **permissive person detector/segmenter** (Section 6) to blur the person region (or cut the scene), or offer NudeNet strictly as an optional user-installed AGPL plugin.

---

## 2. Whole-Frame NSFW Classifiers (ONNX + Permissive Licences)

### 2.1 `Marqo/nsfw-image-detection-384` (and ONNX port `KanariKanaru/nsfw-image-detection-384-onnx`)
- **Primary URLs:**
  - Upstream weights: https://huggingface.co/Marqo/nsfw-image-detection-384 (commit `0c26ec22111b83f106d72a55f611ec35962bcb65`)
  - Pre-exported ONNX: https://huggingface.co/KanariKanaru/nsfw-image-detection-384-onnx
- **Licence:** **Apache-2.0** (verified on both https://huggingface.co/Marqo/nsfw-image-detection-384/raw/main/README.md and https://huggingface.co/KanariKanaru/nsfw-image-detection-384-onnx/raw/main/LICENSE-APACHE-2.0.txt).
- **Architecture & Size:** `timm` `vit_tiny_patch16_384` (~5.6M params).
  - Official repo: `model.safetensors` = **22,404,720 B (21.37 MiB)** — **no ONNX file in official Marqo repo**.
  - `KanariKanaru/nsfw-image-detection-384-onnx`: **`model.onnx` = 22,450,633 B (21.41 MiB)** (FP32, opset 17, fixed batch size 1; conversion report verifies max abs logit diff `7.15e-7` vs PyTorch).
- **Input Size & Preprocessing:** `384 x 384` RGB, NCHW `[1, 3, 384, 384]`, bicubic resize (original `timm` config: `crop_pct=1.0`, `crop_mode="center"`), rescale `/255.0`, normalize `mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]`.
- **Output Labels:** 2 classes — **Index 0: `NSFW`**, **Index 1: `SFW`** (note reversed index order vs Falconsai/AdamCodd!).
- **Reported Metrics & Reporter:** **98.56% accuracy** reported by **Marqo** (author) on Marqo's proprietary 20,000-image test set (10k NSFW / 10k SFW; trained on 200k images covering real photos, drawings, Rule 34, memes, AI-generated). Marqo's card includes a comparison plot (`images/Comparison.png`) claiming it outperforms `AdamCodd/vit-base-nsfw-detector` and `Falconsai/nsfw_image_detection`, though exact competitor numbers are only inside the PNG chart (not verified numerically from text).
- **Verification:** Confirmed on primary HF API, `README.md`, `config.json`, `conversion_report.json`.

### 2.2 `Falconsai/nsfw_image_detection` (and `onnx-community/nsfw_image_detection-ONNX`)
- **Primary URLs:**
  - Upstream: https://huggingface.co/Falconsai/nsfw_image_detection
  - Pre-exported ONNX: https://huggingface.co/onnx-community/nsfw_image_detection-ONNX
- **Licence:** **Apache-2.0** (verified on https://huggingface.co/Falconsai/nsfw_image_detection/raw/main/README.md; `onnx-community` repo omits `cardData.license` but declares `base_model: Falconsai/nsfw_image_detection`).
- **Architecture & Size:** `google/vit-base-patch16-224-in21k` (~85.8M params).
  - Upstream `model.safetensors`: 343,223,968 B (327.32 MiB) — no standard ViT ONNX in upstream repo (contains a misnamed `falconsai_yolov9_nsfw_model_quantized.pt` 83.10 MiB; note `Falconsai/nsfw_image_detection_26` exists on HF with `onnx_model/model.onnx` 327.59 MiB and `quantized_onnx/quantized_model.onnx` 83.10 MiB, Apache-2.0, though its README returned 401/gated-or-restricted).
  - `onnx-community/nsfw_image_detection-ONNX`:
    - `onnx/model.onnx`: **343,401,688 B (327.49 MiB)**
    - `onnx/model_fp16.onnx`: **171,801,382 B (163.84 MiB)**
    - `onnx/model_int8.onnx` / `onnx/model_quantized.onnx` / `onnx/model_uint8.onnx`: **87,333,629 B (83.29 MiB)**
    - `onnx/model_q4f16.onnx`: **49,718,585 B (47.42 MiB)**
- **Input Size & Preprocessing:** `224 x 224` RGB, bilinear resize (`resample: 2`), rescale `1/255`, `mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]`.
- **Output Labels:** `{"0": "normal", "1": "nsfw"}`.
- **Reported Metrics & Reporter:**
  - **Author (Falconsai):** `eval_accuracy = 0.980375` (98.04%), `eval_loss = 0.0746` on Falconsai's proprietary ~80k-image dataset.
  - **Third-party (Freepik internal benchmark, on `Freepik/nsfw_image_detector` card):** `99.27%` Neutral, `97.92%` High NSFW, `78.54%` Medium, `31.25%` Low (misses mild/suggestive scenes; poor on AI-generated imagery).
- **Verification:** Confirmed on primary HF API, `README.md`, `config.json`, `preprocessor_config.json`.

### 2.3 `AdamCodd/vit-base-nsfw-detector`
- **Primary URL:** https://huggingface.co/AdamCodd/vit-base-nsfw-detector
- **Licence:** **Apache-2.0** (verified on https://huggingface.co/AdamCodd/vit-base-nsfw-detector/raw/main/README.md).
- **Architecture & Size:** `google/vit-base-patch16-384` (~86.1M params). **Ships official ONNX files directly in the primary repo:**
  - `onnx/model.onnx`: **344,569,044 B (328.61 MiB)**
  - `onnx/model_fp16.onnx`: **172,385,122 B (164.40 MiB)**
  - `onnx/model_int8.onnx` / `onnx/model_quantized.onnx` / `onnx/model_uint8.onnx`: **88,500,985 B (84.40 MiB)**
  - `onnx/model_q4.onnx`: **57,925,254 B (55.24 MiB)**
  - `onnx/model_q4f16.onnx`: **50,302,325 B (47.97 MiB)**
- **Input Size & Preprocessing:** `384 x 384` RGB, rescale `1/255`, `mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]`.
- **Output Labels:** `{"0": "sfw", "1": "nsfw"}`.
- **Reported Metrics & Reporter:**
  - **Author (AdamCodd):** On ~25,000 non-generative images (photos + drawings): **Accuracy = 96.54%**, **AUC = 0.9948**, **Loss = 0.0937**. Drops to 86.00% accuracy (0.9376 AUC) on AI-generated images (not relevant to live-action movies). Author explicitly warns it is **restrictive** and flags cleavage / "sexy" images as `nsfw` (actually advantageous for family-friendly movie filtering if thresholded carefully).
  - **Third-party (Freepik internal benchmark):** `98.62%` High, `91.65%` Medium, `89.66%` Low, `98.37%` Neutral.
- **Verification:** Confirmed on primary HF API, `README.md`, `config.json`, `preprocessor_config.json`.

### 2.4 `Freepik/nsfw_image_detector` (and `doppeltilde/nsfw_image_detector-ONNX`)
- **Primary URLs:**
  - Upstream: https://huggingface.co/Freepik/nsfw_image_detector
  - Community ONNX: https://huggingface.co/doppeltilde/nsfw_image_detector-ONNX
- **Licence:** **MIT** (verified on https://huggingface.co/Freepik/nsfw_image_detector/raw/main/README.md and `config.json`; base model `timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` is also MIT).
- **Architecture & Size:** `eva02_base_patch14_448`.
  - Upstream `model.safetensors` (bf16): 172,725,672 B (164.72 MiB).
  - `doppeltilde/nsfw_image_detector-ONNX`: `onnx/model.onnx` = **346,154,840 B (330.12 MiB)**, `onnx/model_fp16.onnx` = **173,189,540 B (165.17 MiB)**, `onnx/model_int8.onnx` = **90,543,085 B (86.35 MiB)**, `onnx/model_q4f16.onnx` = **51,108,565 B (48.74 MiB)**.
- **Input Size & Preprocessing:** `448 x 448` RGB, bicubic squash resize, `mean=[0.48145466, 0.4578275, 0.40821073]`, `std=[0.26862954, 0.26130258, 0.27577711]`.
- **Output Labels (4 severity levels):** `["neutral", "low", "medium", "high"]` (very useful for configurable family-filter strictness, though heavy on CPU due to 448x448 / 1024-patch ViT-Base).
- **Reported Metrics & Reporter:** **Author (Freepik)** on internal benchmark: `99.87%` Neutral, `98.31%` Low, `97.02%` Medium, `99.54%` High (trained on 100k synthetically labeled images). No independent third-party benchmark verified.
- **Verification:** Confirmed on primary HF API, `README.md`, `config.json`.

### 2.5 `LukeJacob2023/nsfw-image-detector` (and `onnx-community/nsfw-image-detector-ONNX`)
- **Primary URLs:** https://huggingface.co/LukeJacob2023/nsfw-image-detector ; ONNX: https://huggingface.co/onnx-community/nsfw-image-detector-ONNX
- **Licence:** **Apache-2.0** (verified on https://huggingface.co/LukeJacob2023/nsfw-image-detector/raw/main/README.md).
- **Size:** `onnx/model.onnx` = **343,423,381 B (327.51 MiB)**, `onnx/model_int8.onnx` = **87,348,425 B (83.30 MiB)**.
- **Input Size:** `224 x 224` RGB, `mean/std = 0.5`.
- **Output Labels:** 5 classes: `{"0": "drawings", "1": "hentai", "2": "neutral", "3": "porn", "4": "sexy"}`.
- **Reported Metrics & Reporter:** **Author (LukeJacob2023)** on ~28k custom dataset: **93.16% accuracy**, validation loss 0.8138 (clear overfitting after epoch 3 where val loss was 0.2334). Weaker than Marqo/AdamCodd/Falconsai.
- **Verification:** Confirmed on primary HF API, `README.md`, `config.json`.

### 2.6 `OpenNSFW2` (`bhky/opennsfw2` / Yahoo `open_nsfw`)
- **Primary URLs:**
  - PyPI: https://pypi.org/project/opennsfw2/ (`v0.19.0`, wheel 0.02 MiB; Keras/TF/JAX backend, no bundled weights)
  - GitHub wrapper: https://github.com/bhky/opennsfw2
  - Upstream weights/architecture: https://github.com/yahoo/open_nsfw
  - Community ONNX export: https://huggingface.co/bluefoxcreation/open-nsfw
- **Licence:**
  - `bhky/opennsfw2` code: **MIT** (https://github.com/bhky/opennsfw2/blob/main/LICENSE).
  - Upstream `yahoo/open_nsfw` model & weights: **BSD-2-Clause** (verified in https://github.com/yahoo/open_nsfw/blob/master/README.md and `classify_nsfw.py` header; note `yahoo/open_nsfw` has no standalone `LICENSE` file at root, linking to BVLC Caffe's BSD-2-Clause text).
  - `bluefoxcreation/open-nsfw` ONNX repo: **BSD-2-Clause** (https://huggingface.co/bluefoxcreation/open-nsfw/raw/main/README.md).
- **Architecture & Size:** ResNet-50 thin (`1by2`) CNN (2016).
  - `open_nsfw_weights.h5` (GitHub release v0.1.0): **24,221,200 B (23.10 MiB)** (verified via HEAD).
  - `bluefoxcreation/open-nsfw` `open-nsfw.onnx`: **23,590,724 B (22.50 MiB)**.
- **Input Size & Preprocessing (verified from `bhky/opennsfw2/opennsfw2/_image.py`):** Resize `256x256` bilinear -> JPEG re-encode -> center crop `224x224` (or simple `224x224` resize) -> **RGB to BGR** -> subtract VGG mean `[104, 117, 123]` (no `/255`).
- **Output Labels:** 2 probabilities: `[sfw_prob, nsfw_prob]`. Explicitly scoped to photographic pornography only (not drawings, cartoons, gore, or suggestive scenes).
- **Reported Metrics & Reporter:** Original 2016 Yahoo engineering blog reported ROC/FPR numbers on Yahoo's internal dataset; exact figures on that blog post are **not verified** directly. Broadly superseded in accuracy by 2024–2025 ViT classifiers (`Marqo`, `AdamCodd`, `Freepik`).
- **Verification:** Confirmed on primary PyPI, GitHub (`bhky/opennsfw2`, `yahoo/open_nsfw`), and HF API (`bluefoxcreation/open-nsfw`).

---

## 3. Zero-Shot Image-Text Models (ONNX)

For recognizing nuanced scenes like `"two people kissing passionately"`, `"graphic bloody gore wound"`, vs `"ordinary action movie fight scene"`, **split ONNX encoders (`vision_model` + `text_model`) are crucial on CPU**: you encode your fixed prompt bank **once at startup** (or cache `.npy` text embeddings), so only the **vision encoder** runs per sampled video frame!

### 3.1 OpenAI CLIP ViT-B/32 (`Xenova/clip-vit-base-patch32`)
- **Primary URLs:**
  - Upstream code: https://github.com/openai/CLIP
  - Upstream HF: https://huggingface.co/openai/clip-vit-base-patch32
  - ONNX HF repo: https://huggingface.co/Xenova/clip-vit-base-patch32 (309,325 downloads)
- **Licence (Code & Weights):** **MIT** (verified at https://github.com/openai/CLIP/blob/main/LICENSE and `cardData.license: mit` on `Xenova/clip-vit-base-patch32`; note `openai/clip-vit-base-patch32` omits `cardData.license` on HF, inheriting MIT from `openai/CLIP`).
- **Exact ONNX Files & Sizes (`Xenova/clip-vit-base-patch32`):**
  - Combined: `onnx/model.onnx` (577.73 MiB), `onnx/model_fp16.onnx` (289.45 MiB), `onnx/model_quantized.onnx` (146.58 MiB), `onnx/model_uint8.onnx` (145.66 MiB), `onnx/model_q4f16.onnx` (119.99 MiB).
  - **Vision encoder (runs per frame):**
    - `onnx/vision_model.onnx`: **351,685,709 B (335.39 MiB)**
    - `onnx/vision_model_fp16.onnx`: **176,080,659 B (167.92 MiB)**
    - `onnx/vision_model_int8.onnx`: **88,648,877 B (84.54 MiB)**
    - `onnx/vision_model_uint8.onnx`: **88,648,915 B (84.54 MiB)**
    - `onnx/vision_model_quantized.onnx`: **89,117,001 B (84.99 MiB)**
    - `onnx/vision_model_q4f16.onnx`: **53,267,374 B (50.80 MiB)**
  - **Text encoder (runs once per session):**
    - `onnx/text_model.onnx`: **254,058,553 B (242.29 MiB)**
    - `onnx/text_model_int8.onnx`: **64,070,791 B (61.10 MiB)**
    - `onnx/text_model_fp16.onnx`: **127,339,794 B (121.44 MiB)**
- **Preprocessing (`preprocessor_config.json`):** Resize `shortest_edge=224` (bicubic, `resample: 3`), center crop `224 x 224`, RGB, rescale `1/255`, `mean=[0.48145466, 0.4578275, 0.40821073]`, `std=[0.26862954, 0.26130258, 0.27577711]`.
- **Tokenizer Files & Max Text Length:** `tokenizer.json` (2.12 MiB), `vocab.json` (0.82 MiB), `merges.txt` (0.50 MiB), `tokenizer_config.json`, `special_tokens_map.json` (CLIP BPE, vocab 49,408). **Max text length: `77` tokens** (`model_max_length: 77`).
- **Verification:** Confirmed on primary GitHub `LICENSE` and primary HF API (`Xenova/clip-vit-base-patch32`).

### 3.2 Apple MobileCLIP & MobileCLIP2 (WARNING: NON-COMMERCIAL WEIGHTS LICENCE!)
- **Primary URLs:**
  - Upstream repo: https://github.com/apple/ml-mobileclip
  - Upstream HF (V1/V2): https://huggingface.co/apple/MobileCLIP-S0 , https://huggingface.co/apple/MobileCLIP2-S0 , https://huggingface.co/apple/MobileCLIP2-S2
  - ONNX HF repos (V1): https://huggingface.co/Xenova/mobileclip_s0 , https://huggingface.co/Xenova/mobileclip_s2
  - ONNX HF repos (V2): https://huggingface.co/plhery/mobileclip2-onnx , https://huggingface.co/RuteNL/MobileCLIP2-S0-OpenCLIP-ONNX , https://huggingface.co/RuteNL/MobileCLIP2-S2-OpenCLIP-ONNX
- **Licence (CRITICAL CODE vs WEIGHTS SPLIT):**
  - **Code (`apple/ml-mobileclip/LICENSE`):** **MIT License** (https://github.com/apple/ml-mobileclip/blob/main/LICENSE) — explicitly notes *"The ML-MobileCLIP model weights and data copyright and license terms can be found in LICENSE_MODELS and LICENSE_DATA."*
  - **Model Weights (`LICENSE_MODELS` & `apple-amlr` on HF):** **Apple Machine Learning Research Model License Agreement (`apple-amlr`)** (https://github.com/apple/ml-mobileclip/blob/main/LICENSE_MODELS). Verified verbatim text: *"exclusively for Research Purposes... 'Research Purposes' does not include any commercial exploitation, product development or use in any commercial product or service."* **Applies to BOTH MobileCLIP V1 and MobileCLIP2 V2** (verified `license: apple-amlr` on `apple/MobileCLIP-S0`, `apple/MobileCLIP2-S0`, `apple/MobileCLIP2-S2`, `apple/MobileCLIP2-B`). **NOT OSI-compliant / NOT permissive open-source.**
- **Exact ONNX Files & Sizes:**
  - **MobileCLIP-S0 (`Xenova/mobileclip_s0`):**
    - `onnx/vision_model.onnx` (**43.43 MiB**), `onnx/vision_model_fp16.onnx` (**21.82 MiB**), `onnx/vision_model_int8.onnx` (**11.30 MiB**), `onnx/vision_model_uint8.onnx` (**11.30 MiB**).
    - `onnx/text_model.onnx` (**161.94 MiB**), `onnx/text_model_fp16.onnx` (**81.03 MiB**), `onnx/text_model_int8.onnx` (**40.82 MiB**).
  - **MobileCLIP-S2 (`Xenova/mobileclip_s2`):**
    - `onnx/vision_model.onnx` (**136.40 MiB**), `onnx/vision_model_fp16.onnx` (**68.39 MiB**), `onnx/vision_model_int8.onnx` (**35.03 MiB**).
    - `onnx/text_model.onnx` (**242.13 MiB**), `onnx/text_model_int8.onnx` (**61.15 MiB**).
  - **MobileCLIP2 (`plhery/mobileclip2-onnx`, FP32 only; no quantized variants in repo):**
    - S0: `onnx/s0/vision_model.onnx` (**43.45 MiB**), `onnx/s0/text_model.onnx` (**242.28 MiB**).
    - S2: `onnx/s2/vision_model.onnx` (**136.42 MiB**), `onnx/s2/text_model.onnx` (**242.28 MiB**).
    - B: `onnx/b/vision_model.onnx` (**329.54 MiB**), `onnx/b/text_model.onnx` (**242.56 MiB**).
  - *(Also `RuteNL/MobileCLIP2-S0-OpenCLIP-ONNX`: external-data FP32 `visual.onnx` + `visual.onnx.data` = 44.47 MiB; `text.onnx` + `text.onnx.data` = 243.40 MiB.)*
- **Preprocessing:** Resize `shortest_edge=256` (bilinear, `resample: 2`), center crop `256 x 256` (S0/S2; 224x224 for B), RGB, rescale `1/255`, **no ImageNet/CLIP normalization** (`do_normalize: false`, i.e., `mean=[0, 0, 0]`, `std=[1, 1, 1]`).
- **Tokenizer Files & Max Text Length:** `tokenizer.json` (2.12–3.47 MiB), `tokenizer_config.json` (CLIP BPE, vocab 49,408). **Max text length: `77` tokens** (`context_length: 77`, `model_max_length: 77`).
- **Verification:** Confirmed on primary GitHub `LICENSE` & `LICENSE_MODELS`, upstream Apple HF repos, and ONNX HF repos.

### 3.3 Google SigLIP & SigLIP 2 (BEST PERMISSIVE ZERO-SHOT OPTION)
- **Primary URLs:**
  - SigLIP v1 upstream: https://huggingface.co/google/siglip-base-patch16-224 ; ONNX: https://huggingface.co/Xenova/siglip-base-patch16-224
  - SigLIP 2 upstream: https://huggingface.co/google/siglip2-base-patch16-224 , https://huggingface.co/google/siglip2-base-patch32-256
  - SigLIP 2 ONNX:
    - https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX (23,795 downloads)
    - https://huggingface.co/onnx-community/siglip2-base-patch32-256-ONNX (2,404 downloads — **~3x faster vision encoder on CPU** due to 32x32 patches = 64 patches vs 196 patches!)
    - https://huggingface.co/onnx-community/siglip2-base-patch16-256-ONNX (4,414 downloads)
    - https://huggingface.co/immich-app/ViT-B-16-SigLIP2__webli (33,304 downloads; FP32 only: `visual/model.onnx` 354.46 MiB, `textual/model.onnx` 1077.11 MiB)
- **Licence (Code & Weights):** **Apache-2.0** (verified on https://huggingface.co/google/siglip-base-patch16-224 , https://huggingface.co/google/siglip2-base-patch16-224 , https://huggingface.co/google/siglip2-base-patch32-256 , and `onnx-community/siglip2-base-patch16-224-ONNX`).
- **Exact ONNX Files & Sizes:**
  - **`Xenova/siglip-base-patch16-224` (SigLIP v1 — smaller text vocab 32k):**
    - Vision: `onnx/vision_model.onnx` (**354.60 MiB**), `onnx/vision_model_fp16.onnx` (**177.52 MiB**), `onnx/vision_model_int8.onnx` (**89.74 MiB**), `onnx/vision_model_q4f16.onnx` (**52.09 MiB**).
    - Text: `onnx/text_model.onnx` (**420.89 MiB**), `onnx/text_model_int8.onnx` (**105.84 MiB**), `onnx/text_model_q4f16.onnx` (**94.14 MiB**).
    - Combined: `onnx/model.onnx` (775.48 MiB), `onnx/model_uint8.onnx` (195.59 MiB).
  - **`onnx-community/siglip2-base-patch16-224-ONNX` (SigLIP 2 — Gemma 256k vocab makes text encoder larger, but vision encoder stays ~90 MiB INT8!):**
    - Vision: `onnx/vision_model.onnx` (**354.58 MiB**), `onnx/vision_model_fp16.onnx` (**177.42 MiB**), `onnx/vision_model_int8.onnx` / `onnx/vision_model_quantized.onnx` / `onnx/vision_model_uint8.onnx` (**90.17 MiB**), `onnx/vision_model_q4f16.onnx` (**52.10 MiB**).
    - Text: `onnx/text_model.onnx` (**1,077.15 MiB**), `onnx/text_model_fp16.onnx` (**538.69 MiB**), `onnx/text_model_int8.onnx` (**270.31 MiB**), `onnx/text_model_q4f16.onnx` (**422.27 MiB**).
    - Combined: `onnx/model.onnx` (1,431.74 MiB), `onnx/model_int8.onnx` (360.49 MiB).
  - **`onnx-community/siglip2-base-patch32-256-ONNX` (Fastest SigLIP 2 on CPU):**
    - Vision: `onnx/vision_model.onnx` (**360.95 MiB**), `onnx/vision_model_fp16.onnx` (**180.60 MiB**), `onnx/vision_model_int8.onnx` (**91.47 MiB**), `onnx/vision_model_q4f16.onnx` (**55.28 MiB**).
    - Text: `onnx/text_model_int8.onnx` (**270.31 MiB**), `onnx/text_model.onnx` (**1,077.15 MiB**).
- **Preprocessing (`preprocessor_config.json`):**
  - Direct resize (no center crop) to `224 x 224` (or `256 x 256` for `patch32-256`), RGB, rescale `1/255`, `mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]`, resample: `3` (bicubic) for SigLIP v1, `2` (bilinear) for SigLIP 2.
- **Tokenizer Files & Max Text Length:**
  - SigLIP v1 (`SiglipTokenizer`, SentencePiece vocab 32,000): `spiece.model` (0.76 MiB), `tokenizer.json` (2.29 MiB), `tokenizer_config.json`, `special_tokens_map.json`. **Max text length: `64` tokens** (`model_max_length: 64`).
  - SigLIP 2 (`GemmaTokenizer`, SentencePiece vocab 256,000): `tokenizer.model` (4.04 MiB), `tokenizer.json` (32.77 MiB), `tokenizer_config.json`, `special_tokens_map.json`. **Max text length: `64` tokens** (`max_length: 64` in `tokenizer_config.json`, `context_length: 64` in `immich-app/ViT-B-16-SigLIP2__webli/config.json`; note `do_lower_case: true` — prompts MUST be lowercased and padded to 64 with `<pad>`!).
- **Why SigLIP / SigLIP 2 excels for content safety:** Sigmoid pairwise loss yields calibrated per-prompt probabilities (independent scores per concept rather than forced softmax competition), and SigLIP 2 improves fine-grained localization/captioning alignment over CLIP ViT-B/32.
- **Verification:** Confirmed on primary HF API, `config.json`, `preprocessor_config.json`, `tokenizer_config.json`.

### 3.4 Microsoft TinyCLIP (`onnx-community/TinyCLIP-...-ONNX`)
- **Primary URLs:**
  - Upstream repo: https://github.com/microsoft/Cream (subdirectory `TinyCLIP`)
  - Upstream HF: https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M , https://huggingface.co/wkcn/TinyCLIP-ViT-40M-32-Text-19M-LAION400M
  - ONNX HF repos:
    - https://huggingface.co/onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX (3,931 downloads)
    - https://huggingface.co/onnx-community/TinyCLIP-ViT-40M-32-Text-19M-LAION400M-ONNX (910 downloads)
- **Licence (Code & Weights):** **MIT** (verified at https://github.com/microsoft/Cream/blob/main/LICENSE and `license: mit` on both upstream `wkcn/TinyCLIP-*` HF repos).
- **Exact ONNX Files & Sizes (NOTE: Combined graphs only, no split vision/text ONNX in `onnx-community` repos):**
  - **`TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX`:** `onnx/model.onnx` (**89.71 MiB**), `onnx/model_fp16.onnx` (**44.99 MiB**), `onnx/model_int8.onnx` / `model_quantized.onnx` / `model_uint8.onnx` (**23.16 MiB**), `onnx/model_q4f16.onnx` (**30.63 MiB**).
  - **`TinyCLIP-ViT-40M-32-Text-19M-LAION400M-ONNX`** (59.8% zero-shot ImageNet; LAION-400M gives much broader concept coverage than YFCC15M): `onnx/model.onnx` (**321.60 MiB**), `onnx/model_fp16.onnx` (**160.99 MiB**), `onnx/model_int8.onnx` / `model_quantized.onnx` / `model_uint8.onnx` (**81.65 MiB**), `onnx/model_q4f16.onnx` (**82.66 MiB**).
- **Preprocessing (`preprocessor_config.json`):** Identical to OpenAI CLIP — resize `shortest_edge=224` (bicubic `resample: 3`), center crop `224 x 224`, RGB, rescale `1/255`, `mean=[0.48145466, 0.4578275, 0.40821073]`, `std=[0.26862954, 0.26130258, 0.27577711]`.
- **Tokenizer Files & Max Text Length:** `tokenizer.json` (3.47 MiB), `vocab.json` (0.82 MiB), `merges.txt` (0.50 MiB), `tokenizer_config.json`, `special_tokens_map.json`. **Max text length: `77` tokens** (verified `"max_position_embeddings": 77` in upstream `wkcn/TinyCLIP-*` `config.json`; note `onnx-community` `tokenizer_config.json` has the HF sentinel `1000000000000000019884624838656`, so callers MUST explicitly truncate/pad to 77!).
- **Verification:** Confirmed on primary GitHub `LICENSE` and primary HF API (`wkcn/*`, `onnx-community/*`).

---

## 4. Dedicated Kissing, Gore/Blood, or Violence Detection Models

**Plain verdict: None of the publicly available dedicated kissing, gore/blood, or violence detection models are trustworthy for family-friendly movie filtering.**

Every category has severe gaps:

1. **Dedicated Kissing Detection:**
   - **No trustworthy pretrained weights with a clear permissive license exist** on Hugging Face or GitHub.
   - Almost all Hugging Face repos matching `kissing` are generative LoRAs (image/video generation), not classifiers.
   - The most cited GitHub repo, `amirziai/kissing-detector` (https://github.com/amirziai/kissing-detector, 2019 Stanford CS231n student project, paper arXiv:1906.01843), provides PyTorch training scripts for audio+video segments, **does not ship reusable pretrained ONNX weights**, and has **no verified license** (`LICENSE` not verified).
   - **Verification:** Confirmed via Hugging Face Hub API search (`kissing`) and primary GitHub README of `amirziai/kissing-detector`.

2. **Dedicated Gore / Blood Detection:**
   - **No trustworthy standalone permissive ONNX model with verified benchmarks exists** on Hugging Face or GitHub.
   - Hugging Face searches for `gore` and `blood` return medical NLP/NER models, generative LoRAs, or unverified hobbyist uploads without benchmarks. Only training datasets (e.g., `NeuralShell/Gore-Blood-Dataset-v1.0`) appear, not vetted ONNX classifiers.
   - **Verification:** Confirmed via Hugging Face Hub API searches (`gore`, `blood`, filtered by `image-classification`, `object-detection`, `video-classification`).

3. **Dedicated Violence Detection Models (Inspected & Rejected for Movie Gore vs. Action Fight):**
   - **`jaranohaal/vit-base-violence-detection`** (https://huggingface.co/jaranohaal/vit-base-violence-detection ; ONNX: https://huggingface.co/onnx-community/vit-base-violence-detection-ONNX):
     - **Licence:** Apache-2.0 (confirmed on HF card).
     - **Size:** `onnx/model.onnx` = 326.99 MiB, `onnx/model_int8.onnx` = 82.78 MiB (`vit-base-patch16-224-in21k`).
     - **Why untrustworthy here:** Trained on Kaggle's *Real Life Violence Situations* dataset (predominantly low-res street fights/brawls/CCTV). Claims 98.80% test accuracy on that single Kaggle split, has **no `id2label` mapping in `config.json`**, and **cannot distinguish graphic gore/blood from ordinary PG-13 action fights** — it will false-positive heavily on standard Hollywood fight choreography. Confirmed on primary HF API & `README.md`/`config.json`.
   - **`HappyGook/videomae-violence-detector`** (https://huggingface.co/HappyGook/videomae-violence-detector):
     - **Licence:** MIT (confirmed on HF card). **Size:** `model.safetensors` = 328.99 MiB (no ONNX).
     - **Why untrustworthy here:** VideoMAE fine-tuned on UCF-Crime + Bus Violence CCTV surveillance footage. Notably, its own card reports that the upstream UCF-Crime checkpoint scored **48% accuracy (64% FPR)** zero-shot on bus footage before domain fine-tuning — stark proof that surveillance violence classifiers do not generalize to cinematic movies. Confirmed on primary HF README.
   - **`Manas-Maahir/violence-detection-yolov26`** (https://huggingface.co/Manas-Maahir/violence-detection-yolov26):
     - **Licence:** **AGPL-3.0** (Ultralytics YOLO26-s, `best.pt` = 57.42 MiB, no ONNX). Trained on UCF-Crime/ShanghaiTech surveillance data (research-only datasets). Disqualified on both license and domain. Confirmed on primary HF README.
   - **`Intel/fight-and-violence-detection`** (https://huggingface.co/Intel/fight-and-violence-detection):
     - **Licence:** MIT wrapper around `Qwen3.5-2B` (Apache-2.0) via OpenVINO GenAI INT4.
     - **Why impractical here:** 2B-parameter generative VLM (requires OpenVINO GenAI, too slow per frame on Ryzen 7 5700U CPU for full-length movies) and designed for surveillance fight alerting, not graphic gore separation. Confirmed on primary HF README.

**Takeaway for Section 4:** Use **zero-shot SigLIP 2 (or CLIP ViT-B/32)** with carefully paired positive/negative prompts (e.g., `"two people kissing passionately on the lips"` vs `"two people talking"` / `"a person smiling"`; `"graphic bloody gore, dismemberment, open wound"` vs `"action movie fight scene without blood"` / `"normal movie scene"`) combined with **temporal persistence** (requiring multiple consecutive sampled frames above threshold) and user-adjustable sensitivity thresholds.

---

## 5. Lightweight Object Tracking in OpenCV

### 5.1 Current PyPI Package Versions & Licences
- **Primary URLs:**
  - https://pypi.org/project/opencv-python-headless/ (JSON: https://pypi.org/pypi/opencv-python-headless/json)
  - https://pypi.org/project/opencv-contrib-python-headless/ (JSON: https://pypi.org/pypi/opencv-contrib-python-headless/json)
  - Build repo: https://github.com/opencv/opencv-python
- **Current Version (both packages):** **`5.1.0.95`** (released 2026-11-17; OpenCV 4.x line latest was `4.14.0.94`, 2026-07-28).
  - Windows x64 wheel sizes: `opencv_python_headless-5.1.0.95-cp37-abi3-win_amd64.whl` = **45.58 MiB**; `opencv_contrib_python_headless-5.1.0.95-cp37-abi3-win_amd64.whl` = **56.35 MiB**.
- **Licence:** OpenCV itself is **Apache-2.0** (https://github.com/opencv/opencv/blob/5.x/LICENSE); `opencv-python` packaging scripts are **MIT**. **Note:** Prebuilt wheels bundle FFmpeg under **LGPLv2.1** (verified in `opencv-python` README).

### 5.2 Tracker Availability: `opencv-python-headless` vs `opencv-contrib-python-headless`
Verified **directly from C++ headers** in `opencv/opencv` (`5.x` and `4.x`: `modules/video/include/opencv2/video/tracking.hpp`) and `opencv/opencv_contrib` (`5.x` and `4.x`: `modules/tracking/include/opencv2/tracking.hpp` & `tracking_legacy.hpp`):

| Tracker | Ships in `opencv-python-headless` (main `video` module)? | Requires `opencv-contrib-python-headless`? | Extra Weights Needed? | Weights Size & Licence | Notes for CPU Movie Blur Tracking |
|---|---|---|---|---|---|
| **`TrackerVit`** (ViTTrack) | **YES** (`cv2.TrackerVit_create`) | No | Yes (1 ONNX file) | **`object_tracking_vittrack_2023sep.onnx` = 714,726 B (0.68 MiB)**; `..._int8bq.onnx` = **271,327 B (0.26 MiB)** — **Apache-2.0** (https://huggingface.co/opencv/object_tracking_vittrack/raw/main/LICENSE) | **BEST CHOICE.** Single tiny ONNX file, runs >20% faster than NanoTrack on CPU (per OpenCV Zoo README), and outputs a **true confidence score** that drops when target is lost/occluded. |
| **`TrackerMIL`** | **YES** (`cv2.TrackerMIL_create`) | No | **None** | N/A (Apache-2.0) | Zero extra weights, but slower and poor at reporting tracking failure/drift. |
| **`TrackerNano`** (NanoTrack) | **YES** (`cv2.TrackerNano_create`) | No | Yes (2 ONNX files) | NanoTrackV2: `nanotrack_backbone_sim.onnx` (1,056,849 B / **1.01 MiB**) + `nanotrack_head_sim.onnx` (726,198 B / **0.69 MiB**) from `HonglinChu/SiamTrackers` — **NO LICENSE FILE** (`LICENSE` 404 on upstream repo!) | Fast, but **unlicensed upstream weights** AND OpenCV Zoo README warns NanoTrack returns `~0.9` score even when target is completely lost. Avoid in favor of `TrackerVit`. |
| **`TrackerDaSiamRPN`** | **YES** (`cv2.TrackerDaSiamRPN_create`) | No | Yes (3 ONNX files) | OpenCV Zoo (`object_tracking_dasiamrpn_*_2021nov.onnx`): 86.82 MiB + 45.02 MiB + 22.51 MiB = **154.35 MiB total** — **Apache-2.0** (OpenCV Zoo) / **MIT** (upstream `foolwood/DaSiamRPN`) | Far too large/heavy compared to 0.68 MiB ViTTrack. |
| **`TrackerCSRT`** | **NO** | **YES** (`cv2.TrackerCSRT_create`) | **None** | N/A (Apache-2.0) | Accurate traditional DCF tracker with no extra weights, handles scale change well, but slower (~20–40 fps per box on CPU) and adds +11 MiB wheel size for `contrib`. |
| **`TrackerKCF`** | **NO** | **YES** (`cv2.TrackerKCF_create`) | **None** | N/A (Apache-2.0) | Very fast, no weights, reports failure cleanly, but loses target easily on fast motion or partial occlusion. |

*(Note: `TrackerGOTURN` shipped in OpenCV 4.x main `video` module and was removed in OpenCV 5.x; legacy trackers `MOSSE`, `MedianFlow`, `Boosting`, `TLD` live in `cv2.legacy.*` inside `opencv-contrib-python-headless` only.)*
- **Verification:** Confirmed directly from `opencv/opencv` and `opencv/opencv_contrib` (`5.x` & `4.x`) headers, `opencv/opencv/5.x/samples/dnn/models.yml`, `opencv/opencv_zoo` HF repos, and `curl -sIL` HEAD sizes.

---

## 6. Person Detection & Segmentation ONNX Models (Permissive Licences)

### 6.1 Popular Options to AVOID (Copyleft / Non-Commercial Traps)
- **Ultralytics YOLOv8 / YOLO11 / YOLO12 / YOLO26** (`ultralytics/ultralytics`): **AGPL-3.0** (verified: https://github.com/ultralytics/ultralytics/blob/main/LICENSE).
- **THU-MIG YOLOv10** (`THU-MIG/yolov10`): **AGPL-3.0** (verified: https://github.com/THU-MIG/yolov10/blob/main/LICENSE).
- **YOLOv9** (`WongKinYiu/yolov9`): **GPL-3.0** (verified via GitHub API `spdx_id: GPL-3.0`).
- **YOLO-NAS** (`Deci-AI/super-gradients`): Custom revocable non-commercial weights license (`LICENSE.YOLONAS.md`, verified: https://github.com/Deci-AI/super-gradients/blob/master/LICENSE.YOLONAS.md).
- **SegFormer / `mattmdjaga/segformer_b2_clothes`** (`NVlabs/SegFormer`): **NVIDIA Source Code License for SegFormer** (non-commercial research only; verified: https://github.com/NVlabs/SegFormer/blob/master/LICENSE).
- **RF-DETR Atto/Femto/Pico/XL/2XL**: **Roboflow PML 1.0** (commercial self-hosting restricted; verified in `roboflow/rf-detr` README — **ONLY RF-DETR N/S/M/L and segmentation models are Apache-2.0!**).

### 6.2 Permissive Person / Object Detection ONNX Models (COCO `person` = class 0)

| Model / Repo ID | Primary URL | Exact ONNX Files & Sizes | Input Size & Preproc | Licence & URL | CPU Suitability & Verification |
|---|---|---|---|---|---|
| **`onnx-community/dfine_n_coco-ONNX`** (D-FINE-Nano) | https://huggingface.co/onnx-community/dfine_n_coco-ONNX (upstream: https://github.com/Peterande/D-FINE , `ustc-community/dfine_n_coco`) | `onnx/model.onnx` (**14.55 MiB**), `onnx/model_fp16.onnx` (**7.50 MiB**), **`onnx/model_int8.onnx` (4.27 MiB)**, `onnx/model_q4f16.onnx` (5.69 MiB) | `640 x 640` RGB, rescale `1/255`, `do_normalize: false` | **Apache-2.0** (https://github.com/Peterande/D-FINE/blob/master/LICENSE ; `ustc-community/dfine_n_coco` card `apache-2.0`) | **Top permissive detector.** 3.8M params, 42.7 COCO AP, NMS-free end-to-end transformer, tiny 4.27 MiB INT8 ONNX. Confirmed on primary HF API & GitHub. |
| **`Megvii-BaseDetection/YOLOX`** / **`opencv/object_detection_yolox`** | https://github.com/Megvii-BaseDetection/YOLOX ; https://huggingface.co/opencv/object_detection_yolox | Official release `0.1.1rc0`: `yolox_nano.onnx` (**3.49 MiB**), `yolox_tiny.onnx` (**19.28 MiB**), `yolox_s.onnx` (**34.20 MiB**). OpenCV Zoo (YOLOX-s): `object_detection_yolox_2022nov.onnx` (**34.20 MiB**), **`..._int8.onnx` (8.66 MiB)**, `..._int8bq.onnx` (**9.29 MiB**) | `416x416` (nano/tiny) or `640x640` (s) | **Apache-2.0** (https://huggingface.co/opencv/object_detection_yolox/raw/main/LICENSE) | Battle-tested CNN, ultra-fast on x86 CPU (`yolox_nano` 3.49 MiB or `yolox_s_int8` 8.66 MiB). Confirmed via curl HEAD & HF API. |
| **`RangiLyu/nanodet`** (NanoDet-Plus) | https://github.com/RangiLyu/nanodet (release `v1.0.0-alpha-1`) | `nanodet-plus-m_320.onnx` (**4.57 MB**), `nanodet-plus-m_416.onnx` (**4.57 MB**), `nanodet-plus-m-1.5x_416.onnx` (**9.43 MB**) | `320x320` or `416x416` | **Apache-2.0** (GitHub repo `spdx_id: Apache-2.0`) | Ultra-fast mobile CPU CNN, older (2022–2024) and lower AP than D-FINE-N. Confirmed on GitHub release assets & API. |
| **`onnx-community/rfdetr_nano-ONNX`** (RF-DETR-Nano) | https://huggingface.co/onnx-community/rfdetr_nano-ONNX (upstream: https://github.com/roboflow/rf-detr) | `onnx/model.onnx` (**103.07 MiB**), `onnx/model_fp16.onnx` (**51.84 MiB**), `onnx/model_int8.onnx` (**27.49 MiB**), `onnx/model_q4f16.onnx` (**18.12 MiB**) | `384 x 384` RGB, rescale `1/255`, `do_normalize: false` | **Apache-2.0** (https://github.com/roboflow/rf-detr/blob/develop/LICENSE ; README confirms N/S/M/L are Apache-2.0) | Very high accuracy (48.4 COCO AP, 30.5M params), NMS-free, ~6x larger than D-FINE-N INT8. Confirmed on primary HF API & GitHub. |
| **`onnx-community/rtdetr_v2_r18vd-ONNX`** (RT-DETRv2-R18) | https://huggingface.co/onnx-community/rtdetr_v2_r18vd-ONNX | `onnx/model.onnx` (**77.30 MiB**), `onnx/model_int8.onnx` (**20.02 MiB**) | `640 x 640` | **Apache-2.0** (https://github.com/lyuwenyu/RT-DETR/blob/main/LICENSE & HF tag) | Solid ResNet-18 DETR; D-FINE-N is smaller and newer. Confirmed on HF API. |
| **`opencv/person_detection_mediapipe`** | https://huggingface.co/opencv/person_detection_mediapipe | `person_detection_mediapipe_2023mar.onnx` (**11.43 MiB**), `..._int8bq.onnx` (**3.32 MiB**) | BlazePose detector (`224x224`, not verified in code) | **Apache-2.0** (https://huggingface.co/opencv/person_detection_mediapipe/raw/main/LICENSE) | Person-only detector (single-person-oriented BlazePose). Less suited to multi-person movie scenes than D-FINE-N or YOLOX. Confirmed on HF API. |

### 6.3 Permissive Person / Human Segmentation ONNX Models (Pixel Masks for Clean Blur)

| Model / Repo ID | Primary URL | Exact ONNX Files & Sizes | Input Size & Preproc | Licence & URL | CPU Suitability & Verification |
|---|---|---|---|---|---|
| **`onnx-community/mediapipe_selfie_segmentation_landscape`** | https://huggingface.co/onnx-community/mediapipe_selfie_segmentation_landscape | **`onnx/model.onnx` (462,338 B / 0.44 MiB)**, `onnx/model_int8.onnx` (**0.21 MiB**) | **`256 x 144`** (16:9 landscape!), RGB, rescale `1/255`, no mean/std norm | **Apache-2.0** (HF card & https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE) | **Fastest mask generator (~0.44 MiB).** 16:9 input matches movie aspect ratios; best for close/medium shots, coarser edges on distant people. Confirmed on HF API. |
| **`clickup/pp-humansegv2-lite-onnx`** | https://huggingface.co/clickup/pp-humansegv2-lite-onnx | **`model-320x192.onnx` (12,206,048 B / 11.64 MiB)** (landscape), `model.onnx` (11.64 MiB, 192x192) | **`320 x 192`** (landscape) | **Apache-2.0** (https://huggingface.co/clickup/pp-humansegv2-lite-onnx/raw/main/LICENSE ; PaddleSeg Apache-2.0) | **Best widescreen full-body human mask on CPU.** Full bodies + multiple people; README reports 0.841 IoU on DAVIS 2017 vs 0.770 for 192x192. Confirmed on HF API. |
| **`opencv/human_segmentation_pphumanseg`** | https://huggingface.co/opencv/human_segmentation_pphumanseg | `human_segmentation_pphumanseg_2023mar.onnx` (**5.88 MiB**), **`..._int8bq.onnx` (1.65 MiB)**, `..._int8.onnx` (1.53 MiB — degraded mIoU 0.364!) | `192 x 192` | **Apache-2.0** (https://huggingface.co/opencv/human_segmentation_pphumanseg/raw/main/LICENSE) | Tiny 1.65 MiB `int8bq` preserves 0.9162 mIoU (vs 0.9164 FP32); **avoid plain `_int8.onnx`** (drops to 0.364 mIoU per README). Confirmed on HF API. |
| **`Xenova/modnet`** | https://huggingface.co/Xenova/modnet | `onnx/model.onnx` (**24.69 MiB**), `onnx/model_quantized.onnx` (**6.32 MiB**) | `shortest_edge=512`, `size_divisibility=32`, RGB, rescale `1/255`, `mean/std=[0.5, 0.5, 0.5]` | **Apache-2.0** (https://github.com/ZHKKKe/MODNet/blob/master/LICENSE & HF tag) | High-quality portrait matting, slower on CPU than PP-HumanSeg / MediaPipe. Confirmed on HF API & GitHub. |
| **`onnx-community/BiRefNet_lite-ONNX`** | https://huggingface.co/onnx-community/BiRefNet_lite-ONNX | `onnx/model.onnx` (**213.63 MiB**), `onnx/model_fp16.onnx` (**109.23 MiB**) | High-res salient object segmentation | **MIT** (https://github.com/ZhengPeng7/BiRefNet/blob/main/LICENSE & HF tag) | General foreground (not person-specific) and too heavy for per-frame CPU video. Confirmed on HF API & GitHub. |

---

## 7. Ranked Recommendation for a CPU-Only Pipeline (Ryzen 7 5700U, 16 GB RAM, Permissive OSS)

Architecture: **3-stage cascade** so heavy models only run when needed, keeping total disk footprint under **~135 MiB** (or **~405 MiB** if shipping the SigLIP 2 text encoder instead of pre-computed prompt embeddings) and peak RAM well under **1.5 GB**:

1. **Rank #1 — Fast Whole-Frame Nudity / Explicit Triage (every 0.5–1.0 s):**
   - **Recommended:** `KanariKanaru/nsfw-image-detection-384-onnx` → **`model.onnx`** (**21.41 MiB**, Apache-2.0, `vit_tiny_patch16_384`). Smallest and fastest modern ViT NSFW detector (5.6M params), 98.56% author-reported accuracy.
   - **Runner-up / High-Sensitivity Verifier (run only on ambiguous frames):** `AdamCodd/vit-base-nsfw-detector` → **`onnx/model_int8.onnx`** (**84.40 MiB**, Apache-2.0) — official ONNX in primary repo, intentionally strict on cleavage/suggestive scenes. (Or `onnx-community/nsfw_image_detection-ONNX` → `onnx/model_int8.onnx`, 83.29 MiB, Apache-2.0, faster 224px fallback.)

2. **Rank #2 — Zero-Shot Semantic Scene Classifier (Kissing / Intimacy & Graphic Gore vs. Action Fight):**
   - **Recommended (Best Quality, Permissive):** `onnx-community/siglip2-base-patch32-256-ONNX` (or `onnx-community/siglip2-base-patch16-224-ONNX` if maximum spatial detail outweighs ~3x CPU speedup):
     - Runtime per-frame encoder: **`onnx/vision_model_int8.onnx`** (**91.47 MiB** for `patch32-256`, or **90.17 MiB** for `patch16-224`, Apache-2.0).
     - Prompt encoder (run once at startup or pre-cache `.npy` prompt vectors): **`onnx/text_model_int8.onnx`** (**270.31 MiB**, Apache-2.0).
   - **Runner-up (Smaller Total Footprint if User Customizes Prompts Offline):** `Xenova/clip-vit-base-patch32` → **`onnx/vision_model_int8.onnx`** (**84.54 MiB**) + **`onnx/text_model_int8.onnx`** (**61.10 MiB**, MIT; 145.64 MiB combined).
   - **Ultra-Fast CPU Option:** `onnx-community/TinyCLIP-ViT-40M-32-Text-19M-LAION400M-ONNX` → **`onnx/model_int8.onnx`** (**81.65 MiB**, MIT).
   - **Avoid:** `MobileCLIP` / `MobileCLIP2` (despite top CPU speed, weights are **non-commercial `apple-amlr`**).

3. **Rank #3 — Region Localization, Person Masking & Inter-Frame Blur Tracking (Triggered Only Inside Flagged Segments):**
   - **Person Detection (boxes):** `onnx-community/dfine_n_coco-ONNX` → **`onnx/model_int8.onnx`** (**4.27 MiB**, Apache-2.0) OR `Megvii-BaseDetection/YOLOX` → **`yolox_nano.onnx`** (**3.49 MiB**, Apache-2.0) / `opencv/object_detection_yolox` → **`object_detection_yolox_2022nov_int8bq.onnx`** (**9.29 MiB**, Apache-2.0).
   - **Person Segmentation (clean pixel-mask blur):** `clickup/pp-humansegv2-lite-onnx` → **`model-320x192.onnx`** (**11.64 MiB**, Apache-2.0) for best widescreen accuracy, OR `onnx-community/mediapipe_selfie_segmentation_landscape` → **`onnx/model.onnx`** (**0.44 MiB**, Apache-2.0) for maximum CPU speed.
   - **Inter-Frame Tracker (avoids running detection on every frame):** `cv2.TrackerVit` in plain **`opencv-python-headless==5.1.0.95`** (no `contrib` needed!) with `opencv/object_tracking_vittrack` → **`object_tracking_vittrack_2023sep.onnx`** (**0.68 MiB**, Apache-2.0). Re-detect whenever ViTTrack confidence drops below threshold or every N frames.
   - **Optional Anatomical-Box Note:** Do **not** bundle NudeNet (`320n.onnx`, 11.59 MiB) in an MIT/Apache-2.0 distribution due to its **AGPL-3.0** `LICENSE` and YOLOv8 weights; only consider it if the entire project adopts AGPL-3.0 or supports user-supplied external plugins with clear license separation.

---

## 8. Master Licence Table

| Component / Model | Code Licence | Weights Licence | Permissive / Commercial-Safe? | Primary Licence URL |
|---|---|---|---|---|
| `onnxruntime` (`1.32.0`) | MIT | N/A | **Yes** | https://pypi.org/project/onnxruntime/ |
| `opencv-python-headless` (`5.1.0.95`) | Apache-2.0 (OpenCV) / MIT (packaging); ships LGPLv2.1 FFmpeg | N/A | **Yes** (LGPLv2.1 notice for FFmpeg) | https://github.com/opencv/opencv/blob/5.x/LICENSE |
| `NudeNet` (`3.4.2`, `320n.onnx`, `640m.onnx`) | **AGPL-3.0** (`LICENSE` file; `setup.py` erroneously says MIT) | **AGPL-3.0** (Ultralytics YOLOv8) | **NO (Copyleft AGPL-3.0)** | https://github.com/notAI-tech/NudeNet/blob/v3/LICENSE |
| `deepghs/nudenet_onnx` | HF card says Apache-2.0 | **AGPL-3.0 conflict** (identical `320n.onnx`) | **NO (License conflict)** | https://github.com/notAI-tech/NudeNet/blob/v3/LICENSE |
| `erax-ai/EraX-Anti-NSFW-V1.1` | HF card says Apache-2.0 | **AGPL-3.0 conflict** (Ultralytics YOLO11) | **NO (License conflict)** | https://github.com/ultralytics/ultralytics/blob/main/LICENSE |
| `Pakaho-q1/yolo26-nsfw-labels` | AGPL-3.0 | AGPL-3.0 (Ultralytics YOLO26) | **NO (AGPL-3.0)** | https://huggingface.co/Pakaho-q1/yolo26-nsfw-labels/raw/main/README.md |
| `Marqo/nsfw-image-detection-384` + `KanariKanaru/...-onnx` | Apache-2.0 | Apache-2.0 | **Yes** | https://huggingface.co/Marqo/nsfw-image-detection-384/raw/main/README.md |
| `Falconsai/nsfw_image_detection` + `onnx-community/...-ONNX` | Apache-2.0 | Apache-2.0 | **Yes** | https://huggingface.co/Falconsai/nsfw_image_detection/raw/main/README.md |
| `AdamCodd/vit-base-nsfw-detector` | Apache-2.0 | Apache-2.0 | **Yes** | https://huggingface.co/AdamCodd/vit-base-nsfw-detector/raw/main/README.md |
| `Freepik/nsfw_image_detector` + `doppeltilde/...-ONNX` | MIT | MIT | **Yes** | https://huggingface.co/Freepik/nsfw_image_detector/raw/main/README.md |
| `LukeJacob2023/nsfw-image-detector` + `onnx-community/...` | Apache-2.0 | Apache-2.0 | **Yes** | https://huggingface.co/LukeJacob2023/nsfw-image-detector/raw/main/README.md |
| `OpenNSFW2` (`bhky/opennsfw2` + `yahoo/open_nsfw` + `bluefoxcreation/open-nsfw`) | MIT (`bhky`) / BSD-2-Clause (`yahoo`) | BSD-2-Clause | **Yes** | https://github.com/bhky/opennsfw2/blob/main/LICENSE & https://github.com/yahoo/open_nsfw/blob/master/README.md |
| OpenAI CLIP ViT-B/32 (`Xenova/clip-vit-base-patch32`) | MIT | MIT | **Yes** | https://github.com/openai/CLIP/blob/main/LICENSE |
| Apple MobileCLIP & MobileCLIP2 (`apple/ml-mobileclip`, `Xenova/mobileclip_*`, `plhery/mobileclip2-onnx`) | MIT | **`apple-amlr` (Research-Only / Non-Commercial)** | **NO (Non-commercial weights)** | https://github.com/apple/ml-mobileclip/blob/main/LICENSE_MODELS |
| Google SigLIP & SigLIP 2 (`Xenova/siglip-*`, `onnx-community/siglip2-*`) | Apache-2.0 | Apache-2.0 | **Yes** | https://huggingface.co/google/siglip2-base-patch16-224/raw/main/README.md |
| Microsoft TinyCLIP (`onnx-community/TinyCLIP-*`) | MIT | MIT | **Yes** | https://github.com/microsoft/Cream/blob/main/LICENSE |
| `jaranohaal/vit-base-violence-detection` + `onnx-community/...` | Apache-2.0 | Apache-2.0 | **Yes** (not recommended: domain mismatch) | https://huggingface.co/jaranohaal/vit-base-violence-detection/raw/main/README.md |
| `HappyGook/videomae-violence-detector` | MIT | MIT | **Yes** (not recommended: CCTV domain) | https://huggingface.co/HappyGook/videomae-violence-detector/raw/main/README.md |
| `opencv/object_tracking_vittrack` | Apache-2.0 | Apache-2.0 | **Yes** | https://huggingface.co/opencv/object_tracking_vittrack/raw/main/LICENSE |
| `HonglinChu/SiamTrackers` (NanoTrack) | **No LICENSE file** | **No LICENSE file** | **NO (Unlicensed)** | https://github.com/HonglinChu/SiamTrackers (404 on `LICENSE`) |
| `opencv/object_tracking_dasiamrpn` / `foolwood/DaSiamRPN` | Apache-2.0 / MIT | Apache-2.0 / MIT | **Yes** | https://github.com/foolwood/DaSiamRPN/blob/master/LICENSE |
| `onnx-community/dfine_n_coco-ONNX` (D-FINE) | Apache-2.0 | Apache-2.0 | **Yes** | https://github.com/Peterande/D-FINE/blob/master/LICENSE |
| `Megvii-BaseDetection/YOLOX` / `opencv/object_detection_yolox` | Apache-2.0 | Apache-2.0 | **Yes** | https://huggingface.co/opencv/object_detection_yolox/raw/main/LICENSE |
| `RangiLyu/nanodet` | Apache-2.0 | Apache-2.0 | **Yes** | https://github.com/RangiLyu/nanodet |
| `onnx-community/rfdetr_nano-ONNX` (RF-DETR N/S/M/L only) | Apache-2.0 | Apache-2.0 (N/S/M/L only; A/F/P/XL/2XL are PML 1.0) | **Yes (N/S/M/L)** | https://github.com/roboflow/rf-detr/blob/develop/LICENSE |
| `onnx-community/rtdetr_v2_r18vd-ONNX` | Apache-2.0 | Apache-2.0 | **Yes** | https://github.com/lyuwenyu/RT-DETR/blob/main/LICENSE |
| `onnx-community/mediapipe_selfie_segmentation_landscape` | Apache-2.0 | Apache-2.0 | **Yes** | https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE |
| `clickup/pp-humansegv2-lite-onnx` & `opencv/human_segmentation_pphumanseg` | Apache-2.0 | Apache-2.0 | **Yes** | https://huggingface.co/clickup/pp-humansegv2-lite-onnx/raw/main/LICENSE |
| `Xenova/modnet` | Apache-2.0 | Apache-2.0 | **Yes** | https://github.com/ZHKKKe/MODNet/blob/master/LICENSE |
| `onnx-community/BiRefNet_lite-ONNX` | MIT | MIT | **Yes** | https://github.com/ZhengPeng7/BiRefNet/blob/main/LICENSE |
| Ultralytics YOLOv8/11/12/26 & THU-MIG YOLOv10 | **AGPL-3.0** | **AGPL-3.0** | **NO (AGPL-3.0)** | https://github.com/ultralytics/ultralytics/blob/main/LICENSE |
| `WongKinYiu/yolov9` | **GPL-3.0** | **GPL-3.0** | **NO (GPL-3.0)** | https://github.com/WongKinYiu/yolov9 |
| `NVlabs/SegFormer` (`mattmdjaga/segformer_b2_clothes`) | NVIDIA Source Code License | NVIDIA Non-Commercial | **NO (Non-commercial)** | https://github.com/NVlabs/SegFormer/blob/master/LICENSE |
