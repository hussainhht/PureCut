# answer.json

```json
{
  "version": "1.0",
  "source": {"provider": "agent", "reviewer": "name of the model or person"},
  "reviewed": [{"start": 0, "end": 5400}],
  "signals": [
    {
      "label": "nudity", "start": 1201.5, "end": 1208.0, "score": 0.95, "note": "woman leaving the bath",
      "regions": [{"shape": "ellipse", "keyframes": [{"t": 1202.0, "box": [0.35, 0.2, 0.3, 0.6]}]}]
    },
    {"label": "explicit_sex", "start": 2310.0, "end": 2371.0, "score": 0.9},
    {"label": "safe", "start": 3000.0, "end": 3004.0, "score": 0.9, "note": "robot hand touches a face, no kiss"}
  ],
  "story_cards": [
    {"start": 2310.0, "end": 2371.0, "text": "They agree to leave for the north.", "language": "en", "grounded_in": ["a0-512"]},
    {"start": 3120.0, "end": 3164.0, "none": "Only greetings are lost"}
  ],
  "profanity_terms": []
}
```

| Field | Meaning |
|---|---|
| `reviewed` | Ranges you looked at, in seconds. Unconfirmed model findings that lie completely inside are dismissed |
| `signals[].label` | `explicit_sex`, `kissing`, `intimacy`, `intimate_audio`, `nudity`, `background_sensitive`, `gore`, `profanity`, and the ones that are never edited: `combat`, `blood_mild`, `minor_injury`, `safe` |
| `signals[].score` | How sure you are, 0 to 1 |
| `signals[].relevance` | For `nudity`: `story` keeps the shot and blurs it, `none` removes the shot. Without it the program decides by whether someone speaks |
| `regions[].keyframes[]` | Time and box. One per shot is enough, add more where the target moves fast or changes size |
| `regions[].start`, `end` | Only when the box is valid for a part of the finding |
| `regions[].tracked` | `true` only if you already give a box for every few frames |
| `story_cards[].text` or `none` | The card, in English, or the reason why the scene needs none |
| `story_cards[].grounded_in` | Ids of the lines that support the text (`purecut transcript` shows them) |
| `story_cards[].keep_dialogue` | `{"start", "end"}` of a safe line inside the removed scene that should still be heard |
| `profanity_terms` | Extra words to censor everywhere (see the purecut-language skill) |

Each review can be stored under its own name: `purecut annotate FILE answer.json --name act-2`. The same name replaces the
earlier answer. `purecut annotate` lists every error with its position.
