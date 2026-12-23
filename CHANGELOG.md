# Changelog

## Checkpoint 1
- Semantic retrieval baseline: 2 fps sampling, SigLIP 2 embeddings, saved index, cosine search.
- Contact sheet, model and sampling-rate comparison, timestamp tests.
- Exact model weights version saved with the index.

## Checkpoint 2
- Default model input is now 384x384 instead of 256x256 (10 of 13 correct, was 9 of 13).
- Tried 8 overlapping crops per frame. Rejected: 8 of 13 and 6.8 times slower indexing. Kept as `--crops`.
- Added `compare.py` for before and after, and an automated small-object test.
- Checkpoint 1 outputs moved to `stage1/`. `queries.json` now holds all 13 queries.

## Checkpoint 3
- `search` can answer `NOT_FOUND`. A second model checks the top 3 moments, with a cut-off of 0.38.
- 16 of 20 correct, was 12 of 20. A query now takes 7.7 s instead of 12 ms. `--no-verify` gives the old behaviour.
- The index now also stores small pictures of the frames, so old indexes must be built again.
- Added `calibrate.py`, `evaluate.py`, 30 practice queries and rejection tests.

## Checkpoint 4
- Questions with "before" or "after" are split and matched in order (`ordering.py`). 19 of 24 correct, was 18.
- The second model now gets pictures 960 pixels wide instead of 1280, with its own cut-off of 0.37885. Warm median
  4.89 s, was 8.08 s.
- Added `benchmark.py`, `REPORT.md` and event-order tests.
