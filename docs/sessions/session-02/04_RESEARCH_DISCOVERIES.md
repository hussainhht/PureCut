# Research decisions

The independent visual and audio investigations compared [visual models and tracking](05_MODEL_COMPARISON.md) and [audio models and rights](18_LICENSE_REVIEW.md). Earlier [PureCut research](../../RESEARCH.md) supplied conversion and deployment evidence. Shortlist scores from general datasets are not cinema benchmarks.

* **Short events.** A classifier cannot recover an event it never observes. Retain the existing shot detector and test displaced samples against 4 fps first. [PySceneDetect](https://www.scenedetect.com/docs/latest/api/detectors.html) offers content and adaptive detectors, but a static small overlay may not cause a shot change.
* **Background detail.** [Slicing aided inference](https://arxiv.org/abs/2202.06934) motivates an overlapping crop audit. PureCut uses four review views, without detection-box merging or fine tuning. Evaluate false alarms from lost context before considering automated actions.
* **Temporal context.** [X-CLIP](https://arxiv.org/abs/2208.02816) could rescore a proposed clip. Full-length CPU cost and domain mismatch remain unknown. Start with ordered shot evidence and preserve each shot's own labels.
* **Identity.** Compare independent anchors, optical flow and camera motion compensation before shipping an embedding-based tracker. [SAM 2](https://github.com/facebookresearch/sam2) can propagate masks after a prompt, but cannot decide which object needs concealment. [Tracking trials](09_TRACKING_AND_MASKS.md) test that distinction.
* **Audio.** Generic tags do not establish intent. FLEURS speech and acoustic confounders argue against an audio-only automatic edit. Prioritize channel-specific verification and cue timing. Separate background speech still needs labeled mixtures.
* **Calibration.** Split by title before fitting thresholds. Use per-title bootstrap intervals and a false-alarm budget. [Conformal risk control](https://arxiv.org/abs/2208.02814) needs sufficiently many exchangeable calibration units. Repeated frames from one film do not supply them.
* **Runtime.** [ONNX Runtime threading](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) and bounded batches are lower-risk than swapping execution providers on a shared CPU. [DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html) is a future Windows experiment. [OpenVINO](https://docs.openvino.ai/) targets Intel hardware. Neither was enabled here.

## Unconventional proposal, research only

Neon proposed using dense [SigLIP 2](https://arxiv.org/abs/2502.14786) patch tokens to nominate localized detail from one forward pass. Its attention pooling does not make individual patch vectors equivalent to the final image representation. A new export and a localization benchmark against actual crops are prerequisites. Compressed motion vectors could select candidate gaps, but codec support varies and static inserts may have no useful motion. Neither proposal was integrated.
