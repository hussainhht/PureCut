---
name: purecut-violence
description: Find and hide graphic violence in a video with PureCut - decapitation, dismemberment, open wounds, heavy blood and their aftermath - while ordinary fights, light blood and dialogue stay. Use when gore was missed or the blur is too large, too small or too short, when a fight was blurred for no reason, or when a video needs a check for brutal scenes.
license: Apache-2.0
compatibility: Needs the purecut command. Judging doubtful moments needs a reviewer who can see pictures.
metadata:
  version: "0.2.0"
---

# Graphic violence

| Hide it: `gore` | Leave it: `combat`, `blood_mild`, `minor_injury` |
|---|---|
| A head, arm or leg is cut off, and what is left of it | Sword fights, battles, punches, falls |
| Open wounds, organs, torn bodies of people or animals | A scratch, a bandage, a nosebleed |
| Blood that sprays, soaks or pools | A little blood on a hand or a blade |
| The blow itself, if the wound is visible | A blow seen from behind, or only heard |

Films rarely show the worst for more than a second. Look at the pictures **after** the blow as well: the result is often on
screen longer than the act.

## How PureCut looks for it

Two picture models have to describe the same thing. Suspicious spots are looked at five times a second and in tiles, so the
blur goes on the wound instead of the whole picture. Without a clear place the whole picture is hidden if the finding is sure,
and you are asked if it is not. Sound and dialogue are not touched.

## Correct it

1. `purecut packet "FILE" --findings-only` for the findings, `--every 2` for a closer look at a fight. Ask first if you are an online model.
2. Missed: a signal `gore` from the first picture of the wound to the last, with a box per shot around the wound **and** where it will
   be a moment later. Include the aftermath, also when it is in the next shot.
3. Only a fight: the same range as `combat`, and list it in `reviewed`. The finding is then dismissed.
4. Blur in the wrong place: give a new box in `signals` for that range; it replaces the program's own.

Then `purecut annotate`, `purecut plan`. Weak findings that were not edited are listed in `notes` of `edl.json`
(`below_threshold`): the first place to look when something was missed.
