---
name: purecut-language
description: Find and judge profanity in the speech and subtitles of a video for PureCut, in English, Arabic (standard, dialects, Latin-letter spelling), Hindi and, with your help, any other language. Use when swear words must be muted or beeped, when a word is ambiguous, when slang or another language is spoken, when subtitles need masking, or when the speech recognition missed something.
license: Apache-2.0
compatibility: Needs the purecut command. A text-only agent is enough.
metadata:
  version: "0.1.0"
---

# Reviewing language

Speech and subtitles are searched with built-in word lists that judge a word by its neighbours, and are compared with each
other: a word that only the subtitles contain is listened for again. Censoring profanity is mandatory; what you decide is
whether something *is* profanity, and what the lists do not know.

## Steps

1. `purecut transcript "FILE"` prints the text with every known word already masked as `***`. Each line has a cue id and
   a time. `--raw` shows the unmasked text when you need it to judge a word.
2. Read all of it once, in order. Look for:
   - insults, slurs, sexual or religious profanity that is **not** masked: slang, dialect, misspellings, code words made
     clear by the context, other languages;
   - masked words that are innocent here: a name, an animal, a place, a quoted title;
   - lines where the recogniser clearly guessed. Names and noise are often misheard.
3. Write what you found to an answer file and store it with `purecut annotate "FILE" answer.json --name words`:

```json
{
  "version": "1.0", "source": {"provider": "agent"},
  "profanity_terms": ["the exact word as it is written in the transcript"],
  "signals": [
    {"label": "profanity", "start": 812.4, "end": 812.9, "score": 0.9, "modality": "speech", "audio_track": 0,
     "evidence": {"masked": "k***", "certainty": "strong", "category": "insult"}}
  ]
}
```

   `profanity_terms` is the better way whenever the word is written in the transcript: every occurrence is then found and
   timed exactly. Use `signals` for single moments, for example a word that the recogniser left out.
4. `purecut plan "FILE"`, then `purecut review "FILE"` lists the uncertain words. Reject only innocent ones, with the reason:
   `purecut review "FILE" --reject d0012 --note "a bird, not an insult"`. Clear profanity cannot be rejected.

## Good to know

- `--censor mute`, `--censor beep` or `--censor auto` (default) on `plan`. Auto beeps in the middle of running speech and
  mutes next to a pause.
- "position estimated from the subtitle" means the word was not heard. Check the moment, or widen it:
  `purecut review "FILE" --set-range d0031 0:45:10.2 0:45:11.0`.
- **Is the transcript in the language that is really spoken?** File tags are often wrong, and a dub is easy to miss. Leave `--language` out
  unless detection fails: told the wrong language, Whisper translates smoothly instead of writing down the words, and no profanity
  is found. A warning in the coverage, or a transcript that reads like a stiff translation with odd names, is the sign.
- For a language without a word list, `coverage` says "partial". Then your reading is the only check: be thorough and tell
  the user that no list exists for it.
- Audio tracks that were not checked are left out of the new file. `--audio-tracks all` on `analyze` checks every track.
- Subtitles stored as pictures (PGS, VobSub) cannot be read and are left out as well.
- Do not repeat the offensive words in your messages. Use the masked form and the time.
