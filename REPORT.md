# Report: semantic video search

**Task.** Find the moment in a set of silent videos that matches a sentence, or say that it is not there.
**Result.** 19 of 24 public queries correct: 15 of 20 real events at the right moment, and 4 of 4 absent ones
rejected. A warm query takes 4.89 s on a MacBook Air M1 (2020).

## How it works

1. **Index once.** Take 2 frames per second, with each frame's own timestamp. SigLIP 2 (384x384 input) turns each
   frame into a vector. Vectors, times and small pictures are saved, so searching never opens the videos.
2. **Split the question.** "The bus passing, before the cyclist appears" becomes a wanted event, a relation and
   another event. For "after", a frame scores the average of its own match and the best match of the other event
   *earlier* in the same video. "Before" looks later. Other questions skip this step.
3. **Shortlist.** The 3 best moments, at least 2 seconds apart.
4. **Check.** Qwen3.5-0.8B looks at each picture and says how sure it is that everything described is there. The
   surest moment wins. Below 0.379, the answer is `NOT_FOUND`.

## Accuracy by checkpoint

| Checkpoint | Change | Before | After |
|---|---|---|---|
| 1 | SigLIP 2 baseline | | 4 of 5 |
| 2 | Input 256 to 384 px (zoomed crops tried, rejected: 8 of 13) | 9 of 13 | 10 of 13 |
| 3 | Second model that can reject | 12 of 20 | 16 of 20 |
| 4 | Event order | 18 of 24 | 19 of 24 |

Event order fixed Q23 (0 s, now 52.5 s) and broke nothing. Q22 changed from rejected to the wrong moment.

## Performance: smaller pictures for the second model

**Bottleneck.** The second model took 7.73 s of an 8.08 s query. We changed one thing, the width of its pictures.

**How we chose.** The rule was fixed before the runs: take the fastest width whose separation on 30 practice queries
is within 0.03 of the full size. Each width got its own cut-off from those practice queries.

| Width | Time per picture | Separation (practice) | Absent rejected | Right moment | Decision |
|---|---|---|---|---|---|
| 1280 px | 2.57 s | 0.87 | 4 of 4 | 15 of 20 | Baseline |
| **960 px** | **1.51 s** | **0.85** | 4 of 4 | 15 of 20 | **Used** |
| 640 px | 0.77 s | 0.79 | 3 of 4 | 15 of 20 | Rejected by the rule |

| Same device, index and 24 queries | Before | After |
|---|---|---|
| Warm median | 8.08 s | **4.89 s** |
| Warm p95 | 8.41 s | **5.24 s** |
| Cold start, one query | 31.7 s | 24.8 s |
| Indexed frames / build time / size | 480 / 58.1 s / 111.6 MB | unchanged |

*Method:* one warm-up, then 3 passes of 24 queries timed one at a time (72 timings). The GPU is synchronized before
each clock reading. Times include text encoding, search, reading pictures and verification. There is no caching
between queries, apart from the operating system's file cache. "After" also includes the event-order step, which adds
one short text to encode for 4 of the 24 queries. Cold start was measured once, in a new process.

**Trade-off.** No public query changed between right and wrong, but separation fell slightly (0.87 to 0.85), so more
mistakes are possible on new footage. We predicted that small details would suffer first. That was wrong: they
survived even at 640 px, where the damage was a false match (Q20).

## Two failures

**Q22, V2 at 16.5 s (correct: 18.5 to 22 s).** "The bus crossing in front of the orange lift, before the cyclist
appears." The order is right but the bus has not reached the lift. When it does, it *hides* the lift. We tested the
second model on "an orange lift": 43.8% at 16.5 s, but only 19.9% at 19.5 s. It prefers the frame where both objects
are visible, which is the wrong one. Looking at several frames together could fix this.

**Q07, V2, visible throughout, for example at 8 s; answered `NOT_FOUND`.** "A small red fire hydrant on grass." The
hydrant is about 22 pixels wide in the video and 11 after shrinking. On the full frame the second model said 28.9%.
On a zoomed-in crop of the same frame it said 43.8%, above the cut-off. So it is too small in the picture, not
unrecognisable. Zooming in before rejecting could recover it, at the cost of more time and perhaps more false matches.

## A suggestion we rejected, and why

The AI agent proposed zoomed-in crops to find small objects in Checkpoint 2. We committed the prediction, then
measured it: 8 of 13 against 9, and indexing 6.8 times slower. Q10 broke because it needs the person and all the
chairs in one view. We rejected it and used a larger input instead.

## Limits

- There are only 24 test queries on 4 videos, and 4 of them are absent. One query is about 4 points of accuracy.
- The cut-off is fragile: it lies between practice scores of 0.3788 and 0.3789.
- Practice and test queries share the same videos, so performance on new footage is untested.
- Checking 1 picture instead of 3 also gave 19 of 24 and would be about 3 times faster. We saw this only afterwards, so
  we did not adopt it. It is the next thing to test on new queries.
- Splitting relies on the words "before" and "after". It misses "then" or "while", and "standing before a mirror"
  would be split by mistake.
