"""Build the index, save it, load it, and search it."""
import json
import sys
import time
from pathlib import Path

import numpy as np

from frames import list_videos, sample_frames


def build_index(videos_dir, out_dir, encoder, fps=2.0, batch_size=16):
    start = time.perf_counter()
    vectors, video_ids, times = [], [], []

    for path in list_videos(videos_dir):
        batch, count = [], 0
        try:
            for time_s, image in sample_frames(path, fps):
                batch.append(image)
                video_ids.append(path.stem)
                times.append(round(time_s, 3))
                count += 1
                if len(batch) == batch_size:
                    vectors.append(encoder.encode_images(batch))
                    batch = []
        except Exception as error:  # one damaged video should not stop the rest
            print(f"WARNING: stopped reading {path.name}: {error}", file=sys.stderr)
        if batch:
            vectors.append(encoder.encode_images(batch))
        print(f"  {path.name}: {count} frames")

    if not vectors:
        raise SystemExit("No frames could be read from any video.")
    matrix = np.concatenate(vectors)
    assert len(matrix) == len(times) == len(video_ids)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", matrix)
    size = (out_dir / "embeddings.npy").stat().st_size
    meta = {
        "model_id": encoder.model_id, "revision": encoder.revision, "device": encoder.device,
        "sample_fps": fps, "frames": len(times), "dimensions": int(matrix.shape[1]),
        "embeddings_bytes": size, "indexing_seconds": round(time.perf_counter() - start, 2),
        "video_ids": video_ids, "times_s": times,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta))
    return meta


def load_index(index_dir):
    index_dir = Path(index_dir)
    if not (index_dir / "meta.json").exists():
        raise SystemExit(f"No index in {index_dir}. Run 'python main.py index' first.")
    return np.load(index_dir / "embeddings.npy"), json.loads((index_dir / "meta.json").read_text())


def search(matrix, meta, encoder, queries):
    """Return the single best frame for each query."""
    if not queries:
        return []
    text_vectors = encoder.encode_texts([q["text"] for q in queries])
    # All vectors have length 1, so this multiplication gives cosine similarity.
    scores = text_vectors @ matrix.T  # shape: (queries, frames)
    answers = []
    for query, row in zip(queries, scores):
        best = int(row.argmax())
        answers.append({"id": query["id"], "status": "FOUND", "video_id": meta["video_ids"][best],
                        "time_s": meta["times_s"][best], "score": round(float(row[best]), 4)})
    return answers
