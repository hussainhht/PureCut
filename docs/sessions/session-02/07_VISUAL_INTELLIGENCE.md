# Visual sampling: events between two samples

## Objective

Find short visual events that the first pass never looks at, without changing the default behaviour or any existing cache.

## The gap

The first pass looks at one frame every half second (`scan.py`, 2 per second). Only spots that one of those pictures hints at
get the close look at 5 per second. An event shorter than half a second can begin and end between two samples. Then there is
no hint, no close look and no signal. The one exception is the rule for very short shots right after a suspicious spot.

## What was added

`analyzers/stagger.py`, function `widen(info, frames, ws, seen, models, mode, progress)`, called between `scan` and `visual_signals`.

|Mode|Extra pictures|
|---|---|
|`off` (default)|none, returns the same object|
|`stagger`|one in the middle of every gap|
|`adaptive`|shots without any sample, and gaps in which the picture jumps twice (something appears and is gone again). Jumps come from the frame changes the first decode already stored. At most 25 % of the gaps are chosen because of jumps|

`visual.py` changed in two places, with one additional integration fix:

- The rule for flashes next to a finding counts regular samples only, and preserves the current shot labels for regular and extra samples. The original single-sample path dropped these labels. The sorted labels already participate in the close-look cache key.
- Scene borders are calculated from regular samples only.

**Cache.** Extra pictures are ordinary scan pieces with another first frame, so they get their own files and `SCAN_VERSION`
covers them. Regular files are not rewritten. Switching back to `off` gives the earlier result without scoring anything.
No version number had to be raised.

## Benchmark

Synthetic only: 144 s at 24 fps, 48 events of 2 to 18 frames at random phases, a cut every 3 s. The stand-in detector finds
the target without error, so the numbers measure sampling, not model quality. "Uncovered" is event time without a signal, out
of 15.75 s. "Marked too much" is signal time outside the events. Pictures: scored in the first pass / in total with close looks.

|Film|Sampling|Missed of 48|Uncovered s|Marked too much s|Pictures|
|---|---|---|---|---|---|
|Still background|off|19|4.29|3.17|105 / 259|
||adaptive|0|1.54|5.71|125 / 374|
||stagger|9|2.50|4.83|211 / 437|
||`--fps 4`|9|2.08|3.96|126 / 268|
|Moving background|off|19|4.29|3.17|288 / 442|
||adaptive|**19**|4.29|3.17|288 / 442|
||stagger|9|2.50|4.83|576 / 802|
||`--fps 4`|9|2.08|3.96|576 / 718|
|Events fade in and out|off|31|10.88|0.79|99 / 184|
||adaptive|17|9.33|2.96|123 / 279|
||stagger|12|6.79|2.12|204 / 387|
||`--fps 4`|13|6.38|1.50|140 / 248|

A film without events gave no signals in any mode, and `adaptive` added no pictures to it.

Time for the extra pass on a 60 s clip at 320x180, three runs, stand-in model, on a computer shared with other jobs (noisy):
`stagger` 0.6 to 1.5 s for 120 pictures, `adaptive` 5.2 to 9.2 s for 20 pictures. `adaptive` starts FFmpeg once per picture.

Repeat: `python tests/test_stagger.py` (or with `still`, `moving`, `fade`, `clean` to run only those).

## What this means

- **For a new analysis, `--fps 4` is the better choice.** It misses about as many events as `stagger`, covers slightly more
  time, marks less too much and decodes once. It already existed.
- `stagger` is useful to deepen an analysis that is already there: it scores only the new pictures.
- `adaptive` is an experiment. It is best where the picture is calm and useless where the camera moves, because motion hides
  the jumps. It must not be presented as a safety guarantee.
- No mode sees everything. `stagger` halves the gap to a quarter of a second at 24 fps; events of 2 to 4 frames still slip through.

The default should stay `off` until real models have been measured on licensed film. More pictures also mean more chances for
a real model to be wrong, and this benchmark cannot show that.


## Integrated results

Run `purecut analyze VIDEO --sampling stagger` or `--sampling adaptive`. The normal second look still uses its own regular rate. [Optional crop audits](10_INDEPENDENT_VERIFICATION.md) use another schedule. Tests include cached reuse and exact barcodes with damaged timestamps.

Across three equally sized event-bearing trials, 69 of 144 events were missed by default, 36 by adaptive, 30 by stagger and 31 at 4 fps. Summing rounded table entries gives 19.46, 15.16, 11.79 and 10.54 uncovered seconds respectively. Excess marked time was 7.13, 11.84, 11.78 and 9.42 seconds. These are signals before planning. Repeated phases across backgrounds are correlated, so no population confidence interval is inferred.
