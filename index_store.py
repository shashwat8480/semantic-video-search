"""Build the index, save it, load it, and search it.

Each frame is stored as one or more "views": the full frame first, then its crops if they
are switched on. With no crops, the score is just the full-frame similarity.
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from crops import crop_boxes
from frames import list_videos, sample_frames


FRAME_WIDTH = 1280  # saved pictures for the second check are shrunk to this size


def build_index(videos_dir, out_dir, encoder, fps=2.0, batch_size=16, use_crops=False,
                save_frames=False):
    start = time.perf_counter()
    vectors, video_ids, times, view_counts, boxes_by_video = [], [], [], [], {}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out_dir / "frames", ignore_errors=True)
    if save_frames:
        (out_dir / "frames").mkdir()

    for path in list_videos(videos_dir):
        batch, count = [], 0
        try:
            for time_s, image in sample_frames(path, fps):
                boxes = crop_boxes(*image.size) if use_crops else []
                boxes_by_video[path.stem] = boxes
                views = [image] + [image.crop(box) for box in boxes]
                batch += views
                if save_frames:
                    small = image.copy()
                    small.thumbnail((FRAME_WIDTH, FRAME_WIDTH))
                    small.save(frame_file(out_dir, len(times)), quality=90)
                video_ids.append(path.stem)
                times.append(round(time_s, 3))
                view_counts.append(len(views))
                count += 1
                while len(batch) >= batch_size:
                    vectors.append(encoder.encode_images(batch[:batch_size]))
                    batch = batch[batch_size:]
        except Exception as error:  # one damaged video should not stop the rest
            print(f"WARNING: stopped reading {path.name}: {error}", file=sys.stderr)
        if batch:
            vectors.append(encoder.encode_images(batch))
        print(f"  {path.name}: {count} frames")

    if not vectors:
        raise SystemExit("No frames could be read from any video.")
    matrix = np.concatenate(vectors)
    assert len(times) == len(video_ids) == len(view_counts) and len(matrix) == sum(view_counts)

    np.save(out_dir / "embeddings.npy", matrix)
    size = (out_dir / "embeddings.npy").stat().st_size
    meta = {
        "model_id": encoder.model_id, "revision": encoder.revision, "device": encoder.device,
        "sample_fps": fps, "frames": len(times), "vectors": len(matrix),
        "dimensions": int(matrix.shape[1]), "embeddings_bytes": size,
        "indexing_seconds": round(time.perf_counter() - start, 2), "crop_boxes": boxes_by_video,
        "video_ids": video_ids, "times_s": times, "view_counts": view_counts,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta))
    return meta


def frame_file(index_dir, number):
    return Path(index_dir) / "frames" / f"{number:06d}.jpg"


def load_index(index_dir):
    index_dir = Path(index_dir)
    if not (index_dir / "meta.json").exists():
        raise SystemExit(f"No index in {index_dir}. Run 'python main.py index' first.")
    meta = json.loads((index_dir / "meta.json").read_text())
    # Checkpoint 1 indexes had one view per frame and did not record it.
    meta.setdefault("view_counts", [1] * len(meta["times_s"]))
    return np.load(index_dir / "embeddings.npy"), meta


def score_frames(matrix, meta, text_vectors, method="average"):
    """Return (score of every frame, best crop number of every frame).

    Vectors have length 1, so the multiplication below gives cosine similarities.
    method: "full" = full frame only, "crop" = best crop only, "average" = mean of both.
    """
    counts = np.array(meta["view_counts"])
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])  # where each frame's views begin
    similarity = text_vectors @ matrix.T  # shape: (queries, views)
    full = similarity[:, starts].copy()
    best_crop, crop_number = full.copy(), np.full(full.shape, -1)
    for views in np.unique(counts[counts > 1]):  # videos can have different crop counts
        frames = np.flatnonzero(counts == views)
        crops = similarity[:, starts[frames][:, None] + np.arange(1, views)]
        best_crop[:, frames] = crops.max(axis=2)
        crop_number[:, frames] = crops.argmax(axis=2)
    scores = {"full": full, "crop": best_crop, "average": (full + best_crop) / 2}[method]
    return scores, crop_number


def top_moments(meta, order, count, gap_s=2.0):
    """Best frames, skipping any within 2 s of one already chosen (they look the same)."""
    chosen = []
    for frame in order:
        if all(meta["video_ids"][frame] != meta["video_ids"][c]
               or abs(meta["times_s"][frame] - meta["times_s"][c]) >= gap_s for c in chosen):
            chosen.append(int(frame))
        if len(chosen) == count:
            break
    return chosen


def search(matrix, meta, encoder, queries, method="average"):
    """Return the single best frame for each query."""
    if not queries:
        return []
    scores, _ = score_frames(matrix, meta, encoder.encode_texts([q["text"] for q in queries]), method)
    answers = []
    for query, row in zip(queries, scores):
        best = int(row.argmax())
        answers.append({"id": query["id"], "status": "FOUND", "video_id": meta["video_ids"][best],
                        "time_s": meta["times_s"][best], "score": round(float(row[best]), 4)})
    return answers
