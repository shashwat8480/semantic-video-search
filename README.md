# Semantic video search

Type a question in plain English and get back the video and the second where it happens, or
`NOT_FOUND` when nothing in the videos matches.

**Current result:** 19 of 24 public queries correct, 4.89 s per query. The two-page summary is in
[REPORT.md](REPORT.md).

## Setup

Python 3.10 or newer. The first run downloads two models from Hugging Face (about 3 GB).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put the videos in `videos/`. This folder is ignored by Git and must stay out of the repository.

## Run

```bash
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

Other tools:

```bash
python evaluate.py --before stage4/baseline/answers.json --after answers.json --key answer_key.json --out stage4/results.md
python benchmark.py --index index --queries queries.json --out stage4/final
python calibrate.py --index index --queries queries.json --key answer_key.json --out stage4 --width 960
python compare.py --videos videos --queries queries.json --key answer_key.json --before index_baseline --after index --out stage2/final --show Q10 Q11 Q12 Q13
python contact_sheet.py --videos videos --queries queries.json --answers answers.json --out contact_sheet.jpg
python experiments.py --videos videos --queries queries.json --key answer_key.json --out stage1/results.md
python -m unittest discover tests
```

## How it works

1. **Sample:** take 2 frames per second and keep each frame's real timestamp.
2. **Encode:** SigLIP 2 turns each frame into a vector (`google/siglip2-base-patch16-384`, 384x384 input).
3. **Save:** vectors go to `index/embeddings.npy`; video IDs, times and model version go to `index/meta.json`.
   Each frame is also saved as a small picture, so searching never needs the videos.
4. **Split:** a question with "before" or "after" is split into the event we want and the other event
   (`ordering.py`). Their times decide which frames can match.
5. **Shortlist:** the question becomes a vector too, and SigLIP 2 picks the 3 closest moments.
6. **Check:** a small vision-language model (`Qwen/Qwen3.5-0.8B`) looks at each one, 960 pixels wide, and says how
   sure it is that the picture shows everything in the question. The most convincing moment is returned. If none
   reaches 0.379, the answer is `NOT_FOUND`.

`python main.py search ... --no-verify` skips steps 4 and 6. It is fast, but always answers `FOUND`.

## Design choices

- **2 frames per second:** anything visible for at least half a second is sampled at least once.
  4 fps nearly doubled indexing time without improving the Checkpoint 1 results.
- **SigLIP 2:** chosen for its stronger published text-to-image retrieval. Our five queries do not
  separate it from CLIP, and CLIP is faster per query, so this needs a larger test set.
- **Real timestamps:** times come from each frame's presentation timestamp, minus the first frame's.
  Frame number divided by fps goes wrong on variable-frame-rate video.
- **The whole frame is used:** CLIP's default centre crop would discard the left and right 22% of a
  16:9 frame. We resize the full frame instead, which squashes it slightly.
- **No vector database:** a few hundred frames need one small matrix multiplication.
- **Query cleaning:** command words such as "Find" and "Show me" are removed, for any query.

## Results (Checkpoint 4)

| | Before | After |
|---|---|---|
| All correct | 18 of 24 | **19 of 24** |
| False matches rejected | 4 of 4 | 4 of 4 |
| Genuine matches lost | 3 of 20 | 2 of 20 |
| Warm median / p95 | 8.08 s / 8.41 s | **4.89 s / 5.24 s** |
| Cold start, one query | 31.7 s | 24.8 s |

Every answer: [stage4/results.md](stage4/results.md). Timings: [before](stage4/baseline/benchmark.md),
[after](stage4/final/benchmark.md). Prediction: [stage4/PREDICTION.md](stage4/PREDICTION.md). Method, trade-offs and
failure analyses: [REPORT.md](REPORT.md).

![Answer for each query](contact_sheet.jpg)

## Results (Checkpoint 3)

20 queries over 4 videos. 16 describe something real and 4 describe something that is not there.

| | Before | After |
|---|---|---|
| False matches rejected | 0 of 4 | **4 of 4** |
| Genuine matches lost (answered `NOT_FOUND`) | 0 of 16 | 2 of 16 |
| Genuine matches with the right moment | 12 of 16 | 12 of 16 |
| **All correct** | 12 of 20 | **16 of 20** |
| Warm query time | 12 ms | 7.7 s |

Every answer: [stage3/results.md](stage3/results.md). MacBook Air M1, `mps`. Indexing took 58.13 s and the
saved pictures add about 100 MB.

![Answer for each query](stage3/contact_sheet.jpg)

### The rejection rule and how we chose it

**Why not a score cut-off?** The missing yellow helmet (Q18) scored 0.145 and the real backpack (Q06) scored
0.038. Rejecting all four false matches by score alone would also reject 12 of the 16 real ones.

**How we chose:** we wrote 30 practice queries (15 present, 15 absent), separate from the official 20. Each
cut-off was chosen on the practice queries only, then tested on the official ones.

| Rule | Separation (practice) | Absent rejected (test) | Present kept (test) | Right moment (test) |
|---|---|---|---|---|
| SigLIP score | 0.57 | 1 of 4 | 10 of 16 | 7 of 16 |
| SigLIP score minus the average | 0.50 | 1 of 4 | 5 of 16 | 5 of 16 |
| Second model, best frame only | 0.86 | 4 of 4 | 12 of 16 | 10 of 16 |
| **Second model, top 3 moments (used)** | **0.88** | **4 of 4** | **14 of 16** | **12 of 16** |

Separation is the chance that a present query scores above an absent one: 0.5 is a coin flip, 1 is perfect.
Details: [calibration_Qwen3.5-0.8B.md](stage3/calibration_Qwen3.5-0.8B.md). The prediction was committed first:
[PREDICTION.md](stage3/PREDICTION.md).

### What got better and worse

- **Fixed:** Q14, Q16, Q18 and Q20 are rejected. Q05 and Q19 now point to the right moment, because the second
  model preferred a better frame from the shortlist.
- **Broken:** Q07, the small fire hydrant, is now rejected. Q12 moved from 49.5 s to 52.5 s, just after the
  person reached for the drinks.
- **Still wrong:** Q11 was in the wrong video and is now rejected. Q13 is still the wrong moment.

### Limits of this evidence

- The test has only 4 absent queries, so 4 of 4 is encouraging and not a guarantee.
- The cut-off is fragile. It lies between two practice scores of 0.3799 and 0.3802, and two absent practice
  queries still scored above it.
- Practice and test queries use the same four videos, so this tests new questions and not new footage.
- Queries are over 600 times slower than before.

## Results (Checkpoint 2)

13 queries over 4 videos, measured on a MacBook Air M1 (2020) using its GPU (`mps`).

| Version | Correct | Indexing | Vectors on disk | Warm query |
|---|---|---|---|---|
| Baseline: 256x256 input | 9 of 13 | 28.3 s | 1.5 MB | 13.7 ms |
| 256x256 plus 8 crops per frame | 8 of 13 | 190.9 s | 13.3 MB | 14.9 ms |
| **384x384 input (used)** | **10 of 13** | 58.7 s | 1.5 MB | 13.9 ms |
| 512x512 input | 9 of 13 | 99.8 s | 1.5 MB | 14.2 ms |

Weights version: `f775b65a79762255128c981547af89addcfe0f88`. All 480 frames were indexed at 2 fps.

![Best frame for each query](stage2/contact_sheet.jpg)

**The miss we examined: Q11**, a person with green shoes bending over a bag. The baseline picked the wrong
video. At 256x256 the person is about 23 pixels wide and the shoes about 4, less than one 16x16 block.

**Change 1, crops: rejected.** We predicted that zooming in would fix Q11. It did not (first correct frame
at rank 98, was 103). Crops moved Q12 from rank 9 to 3 and Q13 from 59 to 13, but broke Q10, which needs
the person and the whole block of chairs in one view. Details:
[comparison.md](stage2/comparison.md), [comparison.jpg](stage2/comparison.jpg).

**Change 2, larger input: kept.** 384x384 keeps the whole scene and gives small things more pixels. It fixed
Q12 and broke none of the earlier queries. Indexing takes 2.1 times as long; index size and query time are
unchanged. Details: [final/comparison.md](stage2/final/comparison.md),
[final/comparison.jpg](stage2/final/comparison.jpg), [resolution.md](stage2/resolution.md).

**Why not 512x512?** It fixed Q05 and found the right video for Q11, but broke Q10 and got Q12 wrong, for
70% more indexing time than 384.

**Still wrong with 384:** Q05 and Q13 depend on time (what happened before, or the moment of getting up).
Q11 is still in the wrong video and its first correct frame fell from rank 103 to 133, so small size does not explain it.

**How sure are we?** Not very. 10 against 9 is one query, and we chose 384 using the same 13 queries.
Predictions were committed before each run: [PREDICTION.md](stage2/PREDICTION.md).

## What the score means

The score is how sure the second model is that the picture shows everything in the question, from 0 to 1. It
is the chance of "yes" against "no" as its next word. Correct answers here score about 0.4 to 0.7, so it is
not a calibrated probability of being right. With `--no-verify`, the score is SigLIP's cosine similarity,
which is only for ranking.

## Known limits of this version

- It can reject real matches with small details, such as the fire hydrant.
- Only "before" and "after" are understood. Direction, such as "walking left", is not.
- Checking three pictures takes about 5 seconds per question.
- Each frame becomes one vector, so very small objects can still be missed.

## Checkpoint 1: baseline (256x256 input, 2 videos, 5 queries)

Measured on a MacBook Air M1 (2020), using its GPU (`mps`). Full table: [stage1/results.md](stage1/results.md).

| Model | Correct at 1 / 2 / 4 fps | Indexing at 2 fps | Warm query |
|---|---|---|---|
| CLIP ViT-B/16 | 4 / 4 / 4 of 5 | 13.4 s | 6.9 ms |
| SigLIP 2 ViT-B/16 (used) | 5 / 4 / 4 of 5 | 13.6 s | 13.8 ms |

| Item | Value |
|---|---|
| Model | `google/siglip2-base-patch16-256` |
| Weights version | `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab` |
| Frames indexed | 240 (two 60 s clips at 2 fps) |
| Embeddings on disk | 720 KB (768 numbers per frame) |

![Best frame for each query](stage1/contact_sheet.jpg)

**Why we did not switch to 1 fps, which scored 5 of 5.** The wrong Q05 frame is at 33.5 s, and 1 fps
never samples it. The model did not understand the query better; the misleading frame was skipped.

**Weak result: Q05**

*"Show a pedestrian walking left across the foreground after the bus and bicycle are gone."*
returned the cyclist at 33.5 s. The pedestrian crosses the foreground from about 46 s.

**Explanation:** the model reacts to the word "bicycle" but not to "gone", so naming the bicycle pulls
the search towards frames that contain one.

**Test:** the same index was searched again with words removed (`stage1/test_q05.json`).

| Query | Answer | Correct |
|---|---|---|
| Full question | 33.5 s (cyclist) | No |
| Without "and bicycle" | 56.5 s (pedestrian) | Yes |
| Only "a pedestrian walking left across the foreground" | 52.0 s (pedestrian) | Yes |

Removing only the bicycle fixed the answer, which supports the explanation. It is one query, so it is
evidence and not proof. The baseline still has no real sense of event order.

To reproduce it: `python main.py index --model google/siglip2-base-patch16-256 --videos videos --out index_baseline`

## Answer key

`answer_key.json` holds hand-labelled time ranges for the four clips. `main.py` never reads it.

## Credits

Footage: MEVA dataset, CC BY 4.0. See [CREDIT.txt](CREDIT.txt).
Models: [SigLIP 2](https://arxiv.org/abs/2502.14786), [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) and [CLIP](https://arxiv.org/abs/2103.00020), through Hugging Face Transformers.
