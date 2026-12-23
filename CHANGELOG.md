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
