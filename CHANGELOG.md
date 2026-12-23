# Changelog

## Checkpoint 1
- Semantic retrieval baseline: 2 fps sampling, SigLIP 2 embeddings, saved index, cosine search.
- Contact sheet, model and sampling-rate comparison, timestamp tests.
- Exact model weights version saved with the index.

## Checkpoint 2
- Each frame is also indexed as 8 overlapping crops, so small objects are easier to find.
- Score = average of the full frame and its best crop. `--no-crops` gives the Checkpoint 1 behaviour.
- Added `compare.py` (before and after) and a small-object test.
