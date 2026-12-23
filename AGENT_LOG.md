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
