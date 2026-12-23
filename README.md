# Semantic video search

Type a question in plain English and get back the video and the second where it happens.

## Setup

Python 3.10 or newer. The first run downloads the model from Hugging Face.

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
python contact_sheet.py --videos videos --queries queries.json --answers answers.json --out contact_sheet.jpg
python experiments.py --videos videos --queries queries.json --key answer_key.json --out results.md
python -m unittest discover tests
```

## How it works

1. **Sample:** take 2 frames per second and keep each frame's real timestamp.
2. **Encode:** SigLIP 2 turns each frame into a vector (`google/siglip2-base-patch16-256`).
3. **Save:** vectors go to `index/embeddings.npy`; video IDs, times and model version go to `index/meta.json`.
4. **Search:** the question becomes a vector too, and the closest frame wins. This never opens the videos.

## Design choices

- **2 frames per second:** anything visible for at least half a second is sampled at least once.
  4 fps nearly doubled indexing time without improving the results below.
- **SigLIP 2:** chosen for its stronger published text-to-image retrieval. Our five queries do not
  separate it from CLIP, and CLIP is faster per query, so this needs a larger test set.
- **Real timestamps:** times come from each frame's presentation timestamp, minus the first frame's.
  Frame number divided by fps goes wrong on variable-frame-rate video.
- **The whole frame is used:** CLIP's default centre crop would discard the left and right 22% of a
  16:9 frame. We resize the full frame instead, which squashes it slightly.
- **No vector database:** a few hundred frames need one small matrix multiplication.
- **Query cleaning:** command words such as "Find" and "Show me" are removed, for any query.

## Results

Measured on a MacBook Air M1 (2020), using its GPU (`mps`). Full table: [results.md](results.md).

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

![Best frame for each query](contact_sheet.jpg)

**Why we did not switch to 1 fps, which scored 5 of 5.** The wrong Q05 frame is at 33.5 s, and 1 fps
never samples it. The model did not understand the query better; the misleading frame was skipped.

### Weak result: Q05

*"Show a pedestrian walking left across the foreground after the bus and bicycle are gone."*
returned the cyclist at 33.5 s. The pedestrian crosses the foreground from about 46 s.

**Explanation:** the model reacts to the word "bicycle" but not to "gone", so naming the bicycle pulls
the search towards frames that contain one.

**Test:** the same index was searched again with words removed (`test_q05.json`).

| Query | Answer | Correct |
|---|---|---|
| Full question | 33.5 s (cyclist) | No |
| Without "and bicycle" | 56.5 s (pedestrian) | Yes |
| Only "a pedestrian walking left across the foreground" | 52.0 s (pedestrian) | Yes |

Removing only the bicycle fixed the answer, which supports the explanation. It is one query, so it is
evidence and not proof. The baseline still has no real sense of event order.

## What the score means

The score is the cosine similarity between the question and the frame. Higher is a better match.
It is only for ranking: it is **not** a probability, and scores from different models are not comparable.

## Known limits of this version

- It always returns an answer, even when nothing matches.
- Each frame is judged alone, so words like "after" and "walking left" are not really understood.
- Each frame becomes one vector, so small objects can be missed.

## Answer key

`answer_key.json` holds hand-labelled time ranges for these two clips. Only `experiments.py` uses it.

## Credits

Footage: MEVA dataset, CC BY 4.0. See [CREDIT.txt](CREDIT.txt).
Models: [SigLIP 2](https://arxiv.org/abs/2502.14786) and [CLIP](https://arxiv.org/abs/2103.00020), through Hugging Face Transformers.
