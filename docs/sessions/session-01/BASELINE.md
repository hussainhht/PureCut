# Baseline and scope

Started from clean main at 74888e2 on Windows, Python 3.12.16, FFmpeg 7.1.1, ONNX Runtime 1.32.0, OpenCV 5.1.0.95 and faster-whisper 1.2.1. Ryzen 7 5700U, integrated Radeon, 15.3 GiB usable RAM, about 3.5 GiB available initially and 33 GiB disk free. ONNX listed CPU and Azure providers. PureCut used local CPU inference. No DirectML or CUDA provider was installed. FilmCraft CLI was present outside PATH.

The router resolves skills and fallback commands from a registry. Picture and language analyzers emit signals. Policy 1.2.0 and the planner control edits. The resolver builds one timeline for audio, video, subtitles and cards. FFmpeg reuses unchanged chunks. Studio preserves per-render snapshots, feedback and time maps. The verifier compares media and can feed findings back into planning.

The installed suite covers Marqo, CLIP, SigLIP 2, D-FINE, Freepik levels, Whisper small and OmniASR. Earlier experiments in [RESEARCH](../../RESEARCH.md) found material score drift from quantization and missed candidates from selective inference. This session preserved the scan rate, model precision, cache formats and mandatory profanity rule.

## Local review

Four render records, a surviving long output and its source, scan and track caches, analysis, signals, logs and 97 feedback entries were available. Feedback belonged to earlier versions, with 50 marked correct and 47 other verdicts. These are selected reports with no unbiased denominator. The surviving render had 162 decisions and 68 unresolved items. The editable plan had moved to 141 decisions. The snapshot matched the source fingerprint and expected output frame count.

The previous verifier reported 14 cuts, 69 blur intervals, 33 sound edits, 14 unedited comparisons and 6,986 visual samples. Its overall verdict was uncertain. This session independently decoded 91 mapped pairs, including 55 points across the timeline, 16 rapid-transition points and 20 near blur boundaries. Two requested transition points fell in removed footage. Of those pairs, 30 had source mean gray below 45/255. The largest mean absolute difference outside the blur guard was 0.486/255. This is a technical correspondence check. It cannot identify objectionable content.

A separate local model pass scored 40 output frames. No manual viewing, listening, external frame analysis or private re-render occurred. Local coordinates, scores and the historical feedback cross-reference stay in the ignored workspace. No labels support a real-world precision or recall estimate.
