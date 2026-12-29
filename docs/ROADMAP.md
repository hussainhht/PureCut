# Roadmap

## Known gaps in 0.2

- How much nudity and how many explicit scenes are found is unmeasured. One real episode was processed, but nobody has compared it by eye. See
  [RESEARCH.md](RESEARCH.md).
- Kissing, intimacy, gore and explicit scenes are judged by general picture models. Good for finding candidates, weaker at judging them. A reviewer is needed.
- Whether a silent nude shot matters to the story is decided by whether someone speaks. A meaningful look is not understood.
- Intimate sound without a picture is not detected.
- Arabic and Hindi speech were measured on short read clips, Hindi also on one dubbed film without a hand-made transcript. About one word in six
  (Arabic) and one in four (Hindi) is written wrong even in clear speech, so some profanity will be missed. Arabic dialects are unmeasured.
- Picture-based subtitles are removed, not read.
- Dolby Vision, HDR10+ and object-based sound do not survive an edit of that stream.
- macOS, Linux and graphics chips are untested.

## Session 01

[Engineering measurements](sessions/session-01/SESSION_REPORT.md) cover grouped decoding, optional independent sampling, temporal evidence and audio verification. Real-world detection accuracy remains unmeasured.

## Next

1. A labelled test set of freely licensed films, run through `purecut.evaluate` for every release.
2. A small open model for kissing, wounds and exposed parts with a permissive licence, in place of zero-shot labels. Or a small vision-language
   model as judge for the few doubtful moments: SmolVLM2-500M (358 MB) is the first to try (see `research/07`).
3. Reading PGS and VobSub subtitles with OCR, so they can be masked.
4. Sound model for intimate audio.
5. Measure Arabic dialects, and an even better speech model for them. Cohere Transcribe 2.0 Nano looks promising in published numbers (see `research/03`).
6. FLAC as an option for edited tracks in MKV.

## Later

- `.kdenlive` export as a second editing option. The format can be written without linking to Kdenlive (see `research/06`).
- Segmentation masks in place of ellipses, if a small model proves stable enough.
- VideoToolbox and VAAPI presets, tested on real machines.
- Dubbing-safe word replacement in place of mute or beep.
- An MCP server, only if an agent appears that cannot run commands.
