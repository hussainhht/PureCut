---
name: purecut-story
description: Keep the story understandable after PureCut removed a scene. Writes short, neutral English text cards from the dialogue that was lost, or decides that no card is needed. Use after scenes were cut, when a jump in the story is confusing, when a card is wrong, too long or reveals too much, or when someone asks for a summary in place of a removed scene.
license: Apache-2.0
compatibility: Needs the purecut command and a transcript or subtitles. Local models are optional (about 0.9 GB); without them a person or a permitted agent writes the card.
metadata:
  version: "0.2.0"
---

# Story cards

A card stands in for a removed scene. It tells what was **said** and still matters, in English, in one or two calm sentences.

> During their conversation, they agreed to keep the discovery a secret and meet again the following morning.

## Steps

1. `purecut story "FILE"` reads the dialogue inside every removed scene, writes a card where something important was said, checks
   each statement against the lines it came from, and plans again. Everything happens on this computer.
2. Read its answer. Each scene ends in one of three ways: a card, "nothing important was said" (the cut simply joins), or `open`.
3. For `open` scenes write the card yourself, or leave the scene without one and say so in your report.

**Online models:** the lines are part of someone's private film. Ask before you read them. Without a yes, use step 1 only.

## Writing a card yourself

- Only what the lines say. No guess, no name that is not spoken, nothing you know from other sources about this film.
- Never what happened in the picture, and nothing that hints at it. No bodies, no bed, no "after their night together".
- Only this scene. Nothing that is revealed later.
- Past tense, 8 to 30 words, no quotation marks, no questions, no swear words.
- Small talk, sweet talk, nothing understandable: no card. A clean cut is better than an empty sentence.

```json
{"version": "1.0", "source": {"provider": "agent"}, "signals": [], "story_cards": [
  {"start": 2310.0, "end": 2371.0, "text": "They agreed to leave for the north.", "language": "en", "grounded_in": ["a0-512"]},
  {"start": 3120.0, "end": 3164.0, "none": "Only greetings are lost"}
]}
```

`grounded_in` lists the ids of the lines that support the card (`purecut transcript "FILE"` shows them). Without them the card is
flagged. Store the file with `purecut annotate "FILE" answer.json`, then `purecut plan "FILE"`.

How long a card stays depends on its length (15 characters a second, plus fades). Do not set it by hand.
