---
name: purecut-visual
description: Review and locate sensitive pictures in a video for PureCut - nudity, sexual scenes, kissing, intimate moments, graphic gore, and sensitive things in the background. Use after purecut plan, when contact sheets must be checked, when a detector was unsure or wrong, when a scene was missed, or when a blur needs an exact box.
license: Apache-2.0
compatibility: Needs the purecut command and a reviewer who can see pictures (an agent with vision, or a person).
metadata:
  version: "0.2.0"
---

# Reviewing pictures

The local detectors are good at finding candidates and less good at judging them. Kissing, intimacy, gore and explicit scenes
come from general picture models that also react to faces close together, wounds in make-up, or red light. You are the judge.

**Before opening any sheet as an online model, ask the user**: the sheets contain frames of their film.

## Steps

1. `purecut packet "FILE"` writes contact sheets, `packet.json` and `README.md` to `review/` in the working folder.
   `--findings-only` leaves out the overview pictures; `--every 5` looks more closely at the whole film.
2. Look at every sheet. Findings come first, then an overview of the whole film. Each picture is labelled with its number,
   its time and the finding it belongs to.
3. Write `answer.json` from `answer.template.json`. See the next sections, and `references/answer-format.md` for all fields.
4. `purecut annotate "FILE" answer.json`, then `purecut plan "FILE"` again.

## Judging

| What you see | Label | What the policy does |
|---|---|---|
| Sexual act, clearly shown or strongly implied by movement and nudity | `explicit_sex` | The scene is removed |
| Kissing on the mouth, passionate embrace, foreplay | `kissing` or `intimacy` | Blur, intimate sound muted, other dialogue kept |
| Bare breasts, buttocks, genitals, or see-through equivalents | `nudity` | Tracked blur on the person. A clearly nude shot in which nobody speaks is removed; `"relevance"` decides otherwise |
| Any of this small in the background, on a screen or a poster | `background_sensitive` | Blur on that area only |
| Open wounds, organs, dismemberment, blood spraying, and what is left of it afterwards | `gore` | Blur on that area |
| Fighting, a little blood, a scratch, a kiss on the cheek between relatives, a baby, swimwear, a bare chest of a man | `combat`, `blood_mild`, `minor_injury`, `safe` | Nothing. Say so instead of leaving it out |

- A model finding inside a range you list in `reviewed` is dismissed unless you repeat it in `signals`. List only what you
  really looked at. If a cell is too small to be sure, use `purecut frame "FILE" --at SECONDS` before you decide.
- Not sure? Give a score below 0.7. It then stays flagged for the user.
- Start and end: check one picture before the first and after the last. Too long is better than too short.

## Boxes

Boxes are x, y, width, height as fractions of the picture (0 to 1). `purecut frame` draws a grid to read them from.
Give one good box per shot, around everything that must be hidden and a little more. The tracker follows it from there.
No box means the whole picture is blurred, except for `background_sensitive`, which then waits for you.

## Removed scenes

Whole scenes, edges of a cut, and the choice between cutting and blurring: purecut-scenes. Wounds and fights: purecut-violence.
What the viewer has to know after a cut: purecut-story.
