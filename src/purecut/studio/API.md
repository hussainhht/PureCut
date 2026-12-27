# Review Studio: contract between server and page

The page is plain ES modules in `web/`, no build step, no package from the internet at run time. The server is Python's standard library.
All times are seconds as numbers. "src" is the clock of the original, "out" the clock of the copy.

## Rules

- The server listens on 127.0.0.1 only and answers only when the `Host` header is `127.0.0.1:PORT` or `localhost:PORT`. Requests that change something
  need `Content-Type: application/json` and, if an `Origin` is sent, the same host. No CORS headers.
- The page never sends a file path. Jobs, renders and edits are named by their ids; an unknown id is 404 with `{"error": "..."}`.
- Nothing is loaded from or sent to another computer. A `Content-Security-Policy` of `default-src 'self'` (plus `blob:` for media, inline styles) enforces it.
- The original and the finished copies are only read.

## Requests

| Request | Answer |
|---|---|
| `GET /` and `/assets/...` | the page from `web/` |
| `GET /api/jobs` | `{"jobs": [{"id", "title", "duration", "renders": 2, "updated": ISO, "source_exists": true, "output_exists": true, "edits": 127, "open": 3}], "selected": id or null}` newest first |
| `GET /api/jobs/JOB?render=r002` | the job, see below. Without `render`: the last one |
| `GET /api/jobs/JOB/copies?render=r002` | `{"copies": [{"job", "render", "name", "created", "offset", "agreement"}]}` other finished copies of the same film, newest first: earlier versions of this job, and jobs made from another file of the film (recognised by their scene changes) |
| `GET /api/jobs/JOB/compare?render=r002&with=JOB&version=r001` | the earlier copy and the differences, see "Comparing two copies" |
| `GET /api/jobs/JOB/regions/EDIT?render=r002` | `{"regions": [{"shape": "ellipse" or "rect", "start", "end", "keyframes": [[t, x, y, w, h], ...]}]}`, fractions of the picture, source times, linear in between |
| `GET /api/jobs/JOB/frames?t=12.5&count=120` | `{"times": [...]}` exact source times of the pictures around t (`detail.frame_times`, at most 600). For stepping one picture; the copy uses the same times through the map |
| `GET /api/jobs/JOB/waveform?which=source&track=0` | `{"rate": 20, "peaks": [0..255, ...]}` peaks per second of the sound, computed once and stored. 202 `{"state": "working"}` until it is there |
| `GET /media/JOB/source?render=r002`, `/media/JOB/output?render=r002` | the video with `Accept-Ranges`, 206 for `Range` (also open-ended and suffix ranges), 416 if impossible, `ETag`, `HEAD`. Add `&preview=1` for the preview copy |
| `GET /api/jobs/JOB/preview?render=r002` | `{"source": P, "output": P}` with `P = {"state": "none" or "working" or "ready" or "failed", "progress": 0..1, "needed": bool, "why": text}`. `needed`: this browser cannot be expected to play the file, or its time stamps are damaged |
| `POST /api/jobs/JOB/preview` `{"which": "source" or "output", "render"}` | starts making a small copy for smooth scrubbing (H.264, AAC, a keyframe twice a second, same clock). 202 |
| `GET /api/jobs/JOB/feedback` | `{"items": [ITEM, ...]}` |
| `POST /api/jobs/JOB/feedback` `ITEM without id` | the stored item, 201 |
| `PATCH /api/jobs/JOB/feedback/ID` `{changed fields}` | the stored item |
| `DELETE /api/jobs/JOB/feedback/ID` | 204 |
| `GET /api/jobs/JOB/feedback/ID/prompt`, `GET /api/jobs/JOB/prompt?state=open` | `text/plain`, the text for a coding agent, for one item or for all |
| `GET /api/jobs/JOB/feedback.json`, `/feedback.md` | downloads |

## Job

What `purecut.studio.detail.job_detail` returns: `id, title, source{duration, fps, width, height, name}, output{duration, name}` (null if nothing was rendered),
`render, renders[], policy, map[], removed[], tracks[], edits[], candidates[], shots[]`.

- `map`: rows `{"kind": "source", "out": [a, b], "src": [c, d]}` or `{"kind": "card", "out": [a, b], "src": null, "at": t, "decision": id, "text"}`. Sorted, without gaps in `out`.
- `removed`: `{"src": [a, b], "out_at": t, "edits": [ids], "card": text or null}`.
- `edits`: `id, track, tracks[], category, rule, title, action, actions[], src[a, b], out[[a, b], ...]` (empty: not in the copy), `duration, confidence 0..1, detectors[],
  word, applied, status (approved | provisional | pending | rejected), requires_review, why, open[], decided_by, note, card, has_regions`.
- `candidates`: weak findings nobody acted on: `id, label, src, out, score, why`. They can get a verdict too: send the feedback with the candidate's id
  (`c0001`) in `edit` and `kind` "edit". "correct" then means that leaving it alone was right, "needs_improvement" or "missed" that it should have been acted on.
- `tracks`: `id, name, about`. The page adds two of its own: `waveform` and `feedback`.

A complete example is `.tools/studio-demo/detail.sample.json`.

## From one clock to the other (server `detail.to_output`, page `timemap.js`)

- `src -> out`: the row whose `src` contains t gives `out[0] + t - src[0]`. No row: t was removed. The matching place in the copy is then `removed.out_at`: the
  start of the card that stands for it, or the cut.
- `out -> src`: a source row gives `src[0] + t - out[0]`. A card row stands for the removed range that begins at `at`: position it at `at`.
- A row contains its start, not its end.
- While the original plays inside a removed range, the copy waits: paused at `out_at` (on the card if there is one) with a clear notice.
  While the copy plays a card, the original waits at `at`.

## Comparing two copies

The earlier copy takes the place of the original in the left picture. The timeline stays on the clock of this job's original.
`compare` returns `job, render, name, created, duration` of the earlier copy, `offset` (its original minus ours, in seconds), `agreement`, its `map` and `removed`
already moved to our clock, and `changes`: `id (n001), src, out, part ("picture" or "sound"), before, now, stricter, seconds, mix[{what, seconds}], edits[ids]`.
`before` is what the earlier copy did for most of that stretch, `mix` everything it did there. Differences under 0.4 seconds are left out.

## Feedback item

```json
{
  "id": "f0001", "created": "ISO", "updated": "ISO", "state": "open | resolved",
  "kind": "edit | missed",
  "render": "r002", "edit": "d0042 or null",
  "verdict": "correct | false_positive | wrong_type | insufficient_blur | wrong_timing | incomplete_mask | unnecessary_cut | needs_improvement | missed",
  "category": "explicit_sex | nudity | intimate_scene | gore | profanity | background_sensitive | subtitles | story_card | other",
  "expected": ["remove_scene | remove_and_summarise | blur_region | enlarge_blur | better_tracking | mute | beep | mask_subtitle | restore"],
  "src": [863.4, 866.8], "out": [[840.1, 843.5]],
  "region": {"t": 864.2, "box": [0.31, 0.2, 0.18, 0.4]},
  "note": "free text"
}
```

`region.box` is x, y, width, height as fractions of the picture, on the original. `out` is computed by the server from `src`; the page need not send it. Stored in
`feedback.json` in the working folder, so it survives restarts and new renders.
