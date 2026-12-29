# PureCut Content Policy, version 1.2.0

This is the readable form of `purecut-policy-v1.json`. The program follows the JSON file. The rules do not depend on any
AI model: detectors report what they found and how sure they are, and this policy decides what happens.

| Rule | Content | What PureCut does | When the detectors are unsure |
|---|---|---|---|
| **R1** | Explicit sexual scenes | Removes the whole scene, from its first to its last explicit shot, at shot changes. Blurring and muting are not enough. If dialogue with a meaning is lost, a short English card tells what was said, never what was seen | Hides the picture and mutes the sound until someone confirms |
| **R2** | Kissing, foreplay, intimate scenes | Blurs the people and mutes intimate sound. Speech that is not intimate stays audible | Flags the moment, changes nothing |
| **R3** | Nudity | With dialogue: blurs the person and follows them; if the tracker loses the target, more is hidden, never less. Clear nudity in a shot where nobody speaks: removes the shot | Blurs and flags |
| **R4** | Sensitive things in the background (posters, screens, passers-by) | Blurs only that area | Blurs and flags. Without a location it asks |
| **R5** | Graphic violence and gore | Blurs the wound or the area and follows it, including what is left to see afterwards. Dialogue stays. Fights, light blood and small injuries stay | Blurs the place if there is one and flags; without a place it asks |
| **R6** | Profanity. **Mandatory, there is no switch to turn it off** | Silences or beeps only the offending word, in every audio track that is kept, and masks it in embedded and separate subtitles | Censors and flags |
| **R7** | Story preservation | Cuts as little as possible, keeps sound and subtitles in sync, and flags the plan when more than 12% of the film would be removed | |

## R1 and R3: cut or blur

- A scene is judged as a whole. Its close-ups and reaction shots go with it, also when they look harmless alone.
- Acting without being asked needs several explicit shots. One shot alone, or a scene in which nobody is naked, is hidden and asked about.
- Nudity without a sexual act is R3, however long it is: undressing, a bath, a painter's model. A man without a shirt is not nudity.
- A nude shot is only removed when two different models are sure, the picture shows it for most of the shot, and the speech
  check found no words in it. If speech was not checked, it is blurred. A silence of less than 6 seconds is a pause in a
  conversation: such a shot is blurred as well, so that the conversation does not jump.
- A shot that matters is kept with a blur when a reviewer marks it with `"relevance": "story"`; `"none"` removes it.
- See-through clothes are R3. The person is covered in every shot of the scene in which the clothes can be seen, not the whole picture, and the finding waits for a reviewer. It is never a reason to cut.
- At most 45 seconds in a row are removed for nudity alone. More than that is a scene and belongs under R1 or to a reviewer.

### Conflicting visual evidence

An apparent injury in a short shot near an explicit or intimate moment can be a classification error.
When nearby body or sexual cues support that possibility in the same scene, the local detector adds a
separate, uncertain R1 finding. The default policy applies full-picture blur and mutes every retained
audio track during the suspect interval. The reviewer can see both findings. A contextual finding
cannot extend a confirmed cut. Ordinary R5 findings alone do not trigger R1.

## Story cards

- Written from the lines that were spoken in the removed part, and from nothing else. A statement that the lines do not support is
  not shown. No sexual content, no picture descriptions, nothing that is revealed later in the film.
- If nothing important was said there is no card. The film continues at the next shot.
- At most 45 words. The time on screen follows from the length of the text, at least 3.5 and at most 16 seconds.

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

## Changes in 1.2.0

R5 reduces colour inside the mask. When a confirmed R5 edit hides the whole picture for a sustained
interval, PureCut also suppresses sound in gaps between spoken lines if speech or subtitles were analysed.
Uncertain R5 findings without a location still require review. R1 and mandatory R6 remain in force.

## Changes in 1.1.0

R1 removes whole scenes and no longer waits for a reviewer when the evidence is clear. R3 can remove a shot. R5 acts on its own
when two models agree, hides uncertain wounds for the time being, and includes the aftermath. The time a card stays depends on its text.
