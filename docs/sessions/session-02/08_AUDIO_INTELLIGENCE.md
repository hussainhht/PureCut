# Audio intelligence: nonverbal sound candidates (prototype)

## Objective

Point a reviewer to passages of repeated, voice-like sound without words. Review only. It makes no edit, gives no
score and does not say what a sound is.

## What was built

| Path | Content |
|---|---|
| `src/purecut/analyzers/audio_events.py` | detector, NumPy only, no model and no download |
| `tools/audio_events.py` | command line: `--list-tracks`, `--track N` (required), `--subtitles`, `--context`, `--out` |
| `tests/test_audio_events.py` | 22 tests on generated tones and noise |

It is not part of `purecut analyze` or of the planner. The output has its own format (`review_only: true`, no
`signals` key), so it cannot become an edit by accident.

Rules: a burst is a voiced run of 0.25 to 2.5 s, 12 dB above the track's noise floor, with harmonics and a pitch
that moves smoothly. Held or stepped notes are rejected. A candidate is at least 3 bursts, no more than 2.5 s
apart, over at least 2 s. These thresholds were chosen by hand and adjusted on the synthetic set below, so that
set is not an independent measure of them.

Each candidate carries the burst count, lengths, gaps, pitch, level, the level around it, the share of dialogue
(`null` when unknown) and any observation from `--context`. The document names the analyzed track and the tracks
that were not analyzed.

## Synthetic results

| Group | Cases | Listed |
|---|---|---|
| Wanted pattern: gliding, uneven rhythm, breathy, quiet | 4 | 4 |
| Negatives: silence, noise bursts, hum, beeps, harmonic alarm, whistle glides, stepped melody, fast syllables, drums, siren, one isolated cry | 11 | 0 |
| Confounders: sob-like, exertion grunts, sung phrases with vibrato, animal calls | 4 | 4 |

The stepped melody was listed at first. The rule for held notes was added because of it (0.94 to 0.96 of its
frames did not move in pitch, against at most 0.11 for the gliding cases).

The confounders are imitations made of tones. They show that the rules cannot separate these patterns, not how
often real ones occur.

## Harder cases

**Speech without a transcript.** Windows synthetic voices read English text at three speeds: 370 s of speech,
12 candidates, about 2 per minute. All are false. With dialogue times, bursts that are more than half inside a cue
are set aside, so **use it with subtitles**. The effect of real subtitle timing was not measured. Cues that only
describe a sound (`[sighs]`, `(music)`, lyrics with `♪`) do not count as dialogue.

**Masking.** The same positive clip (burst level about -21 dBFS):

| Added sound | Still listed |
|---|---|
| white noise at 0.005, 0.01, 0.02, 0.04 | yes |
| white noise at 0.08 (about 10 dB below the bursts) | no |
| steady chord at 0.02, 0.05 | yes |
| steady chord at 0.1, 0.2 (6 dB below the bursts or louder) | no |

Film music is often this loud, so scenes with a score will be missed.

## Speed and memory

This Windows 11 laptop, CPU, detection only (decoding not included): 10 minutes of sound in about 5 s, 60 minutes
in about 29 s. Peak traced memory of the detector stays near 50 MB; the decoded track comes on top (about 115 MB
per hour).

## Not measured

The synthetic development trials used no human sound. The follow-up below used licensed read speech. No private film was used. Precision and recall on films are unknown. Speech was
only synthetic voices in one language.

## Next steps

1. Label a few clearly licensed recordings of laughter, crying, exertion and speech, and measure before tuning.
2. Compare with a local audio tagging model, if its license allows it (see the audio research report).
3. Decide with the owner whether candidates should show up in Studio, still as review items only.

## Integration check on human speech

Run `python tools/benchmark_voice_negatives.py` with the existing local [FLEURS](https://huggingface.co/datasets/google/fleurs) recordings (Google, CC BY 4.0). Each clip was scored separately without cues, after the synthetic thresholds were fixed. This is a read-speech challenge, not a manually adjudicated film set.

|Locale|Clips|Seconds|Flagged clips|Review prompts|Listed seconds|
|---|---:|---:|---:|---:|---:|
|English US|40|339.86|7|7|36.07|
|Arabic Egypt|40|456.74|29|30|223.18|
|Hindi India|40|455.34|22|25|170.67|

The workload of 62 prompts in 1,251.94 seconds rules out automatic muting. There were zero edits by design. No conclusion about language effects follows from these different recordings. The production verifier separately isolates the center for supported layouts. See [verification](10_INDEPENDENT_VERIFICATION.md).
