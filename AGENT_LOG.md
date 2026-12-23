# Agent log

## Checkpoint 1
- **Instruction:** Test why Q05 returns the cyclist instead of the pedestrian.
- **Check:** Searched the same index with words removed. Dropping only "bicycle" moved the answer from
  33.5 s (cyclist) to 56.5 s (pedestrian).
- **Decision:** Report it as a known weakness and leave the baseline unchanged. We also did not switch to
  1 fps, although it scored 5 of 5, because it only skipped the misleading frame.
