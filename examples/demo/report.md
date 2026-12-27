# PureCut report: demo.mp4

Policy purecut-default 1.1.0.

Output: `demo.purecut.mp4` (encoded video)

## What was checked

| Part | Status | Detail |
|---|---|---|
| visual | not run | No picture model was used. purecut doctor shows what is missing |
| speech | not run | No speech recognition model was used. purecut doctor shows what is missing |
| intimate audio | not run | No local model; sound is muted together with intimate pictures |
| subtitles | done |  |
| agent review | not run | Nobody has looked at the findings yet |

## What was changed

2 scene edit(s), 1 spoken word(s) or phrase(s) censored, 1 subtitle line(s) masked; 4.0 s removed.

| Time | Rule | What | Edit | Confidence |
|---|---|---|---|---|
| 0:00:00.7 - 0:00:07.3 | R3 | nudity | area blurred | 0.95 |
| 0:00:08.0 - 0:00:12.0 | R1 | explicit sex | removed with a story card | 0.93 |

<details><summary>Censored words</summary>

- 0:00:03.4 d*** (sound muted, subtitle masked)

</details>

## Still uncertain

No open decisions.
- Cuts remove 4 s (25%), above the 12% the policy considers compatible with story preservation. Review the cuts before rendering.

## Second check: not run

| Check | Result | Detail |
|---|---|---|
| original unchanged | pass | Size and content fingerprint |
| playable | pass | Frame count, track lengths, complete decode |
| cuts | pass | 1 cut(s): last picture before and first after each |
| blurs | pass | 4 places inside 1 blurred range(s) |
| mutes | pass | 1 muted or beeped range(s) no longer resemble the original |
| untouched parts | pass | 2 unedited places compared |
| subtitles | pass | 1 track(s) read again |
| second look | not run | No picture model was used. purecut doctor shows what is missing |
| second listening | not run | No speech recognition model was used. purecut doctor shows what is missing |

Automated filtering can miss content. PureCut reports what was checked, what was changed and what is uncertain; it never certifies a video as completely clean.
