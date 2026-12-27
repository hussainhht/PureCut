# PureCut Content Policy, version 1.0.0

This is the readable form of `purecut-policy-v1.json`. The program follows the JSON file. The rules do not depend on any
AI model: detectors report what they found and how sure they are, and this policy decides what happens.

| Rule | Content | What PureCut does | When the detectors are unsure |
|---|---|---|---|
| **R1** | Explicit sexual scenes | Removes the scene at the nearest shot changes. If dialogue is lost, a short text card can take its place, but only with text a reviewer has backed with lines from the transcript | Hides the picture and mutes the sound until someone confirms |
| **R2** | Kissing, foreplay, intimate scenes | Blurs the people and mutes intimate sound. Speech that is not intimate stays audible | Flags the moment, changes nothing |
| **R3** | Nudity | Blurs the person and follows them. If the tracker loses the target, more is hidden, never less | Blurs and flags |
| **R4** | Sensitive things in the background (posters, screens, passers-by) | Blurs only that area | Blurs and flags. Without a location it asks |
| **R5** | Graphic blood and gore | Blurs the wound or the area. Fights, light blood and small injuries stay | Flags the moment, changes nothing |
| **R6** | Profanity. **Mandatory, there is no switch to turn it off** | Silences or beeps only the offending word, in every audio track that is kept, and masks it in embedded and separate subtitles | Censors and flags |
| **R7** | Story preservation | Cuts as little as possible, keeps sound and subtitles in sync, and flags the plan when more than 12% of the film would be removed | |

## R6 in detail

- Languages with built-in word lists: English, Arabic (standard and Egyptian, Gulf, Iraqi, Levantine, Maghrebi), Hindi, and both in
  Latin letters. For any other language a reviewer reads the transcript and names the words.
- The user chooses *how* a word is hidden (`auto`, `mute` or `beep`), not *whether*. `auto` beeps inside running speech and
  mutes beside a pause.
- Words that are only sometimes offensive are judged by their neighbours. If that does not settle it, they are censored and flagged.
  A reviewer can dismiss those with a reason. Clear profanity cannot be dismissed.
- Second pass: words that only the subtitles contain are listened for again, and the finished film is transcribed and checked again.
- Audio tracks and picture-based subtitles that could not be checked are left out of the new file.

## Uncertainty

Uncertain content is never reported as safe. A finding is `approved`, `provisional` (applied, not confirmed), `pending` (not
applied, waiting) or `rejected` (dismissed, with a reason). `purecut render` stops while anything is pending unless told otherwise,
and the report lists it.

## What PureCut never claims

Automated filtering can miss content. PureCut reports what was checked, what was changed and what is uncertain; it never
certifies a video as completely clean.

## Changing the policy

Copy the JSON file, edit it and pass it with `--policy FILE`. Files that switch R6 off, or lower its protection, are refused.
Give a changed policy its own `policy_id` and raise `version`: both are stored in every edit list.
