---
name: purecut-scenes
description: Remove explicit sexual scenes completely from a video with PureCut, and decide between cutting and blurring nudity. Use when a sex scene must go as a whole, when a cut starts too late, ends too early or leaves single pictures behind, when nudity adds nothing to the story, or when a scene was only blurred and should be gone.
license: Apache-2.0
compatibility: Needs the purecut command. Finding and cutting works without looking at pictures; confirming a doubtful scene needs a reviewer who can see.
metadata:
  version: "0.2.0"
---

# Explicit scenes and unnecessary nudity

A love scene is never one shot. Close-ups, the wall, the person who listens at the door: judged alone they look harmless,
and a cut that follows only the clear shots leaves the rest behind. PureCut therefore joins shots into scenes first, and then
takes out everything from the first to the last explicit shot of a scene, at shot changes.

## What the policy does

| Situation | Result |
|---|---|
| Several shots of one scene clearly show the act | The whole sequence is **removed**, without asking. Blur and mute are not enough here |
| It may be explicit, but one shot is all there is, or nobody is naked | Hidden and muted for now (`provisional`), and on the list for you |
| Nudity while somebody speaks, or a reviewer says the moment matters | The body is blurred and followed, the dialogue stays |
| Clear nudity in a shot where nobody says anything | The **shot is removed**, unless it is a short pause in a conversation |
| Men without a shirt | Nothing |
| Nudity, but it cannot be told whether the shot matters | Blurred and flagged |

What is said before and after in the same room stays. If a removed scene contained dialogue, go on with purecut-story.

## Check the edges

1. `purecut plan "FILE"` lists `remove_segment` decisions. Read `evidence.shots` and `explicit_shots` in `edl.json`.
2. With permission to look at pictures: `purecut frame "FILE" --at SECONDS` for the last picture before the cut and the first one
   after it. Both must be harmless on their own.
3. Wrong edge? `purecut review "FILE" --set-range ID START END`. Move outwards to the next shot change, not into the scene.

## Correct what the program got wrong

Store it with `purecut annotate` and plan again (format: purecut-visual, `references/answer-format.md`):

- A missed scene: one signal `explicit_sex` over the **whole** scene, score 0.9 or higher if you are sure.
- A shot that matters to the story although a body is visible: `nudity` with `"relevance": "story"` and a box. It is blurred, not cut.
- A shot that can go: `nudity` with `"relevance": "none"`.
- Never split a scene into its worst moments, and never shorten a removal to save running time.
