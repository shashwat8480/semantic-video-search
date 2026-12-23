# Agent log

## Checkpoint 1
- **Instruction:** Test why Q05 returns the cyclist instead of the pedestrian.
- **Check:** Searched the same index with words removed. Dropping only "bicycle" moved the answer from
  33.5 s (cyclist) to 56.5 s (pedestrian).
- **Decision:** Report it as a known weakness and leave the baseline unchanged. We also did not switch to
  1 fps, although it scored 5 of 5, because it only skipped the misleading frame.

## Checkpoint 2
- **Instruction:** Index zoomed-in crops to find small objects, with the prediction committed first.
- **Check:** Compared both versions on all 13 queries. Crops scored 8 of 13 against 9, and broke Q10.
- **Decision:** Rejected the crops and tested a larger input instead. Chose 384x384 (10 of 13) over 512x512
  (9 of 13), knowing that one query is weak evidence.

## Checkpoint 3
- **Instruction:** Find a way to answer NOT_FOUND, choosing the rule on practice queries and not on the official ones.
- **Check:** Compared four rules. SigLIP score cut-offs rejected 1 of 4 absent queries. A second model that
  checks the top 3 moments rejected 4 of 4 and kept 14 of 16 real ones.
- **Decision:** Use the second model, although it is far slower and now wrongly rejects the fire hydrant (Q07).
- **Agent mistake caught:** in a test with a stand-in model, the agent's first version returned invalid numbers
  without any error. It now stops with a clear message.

## Checkpoint 4
- **Instruction:** Handle "before" and "after", then speed up the slowest part without losing accuracy.
- **Check:** Measured three picture widths with a rule fixed in advance. 960 pixels kept 19 of 24. 640 pixels was
  faster but let a false match through (Q20).
- **Decision:** Accepted 960, rejected 640.
- **Challenging the agent:** I questioned its choice of 2 fps, because 1 fps had scored as well. We tested both with
  the 384 model: 10 of 13 each, with 1 fps indexing in 28.7 s against 50.7 s. I kept 2 fps because short events, such
  as Q13 at under a second, could fall between samples. See `stage3/fps_check.md`.
