"""Compare models and sampling rates, using full frames only.

    python experiments.py --videos videos --queries queries.json --key answer_key.json --out stage1/results.md
"""
import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

from encoder import BASELINE_MODEL, CHECKPOINT_1_MODEL, Encoder
from index_store import build_index, load_index, search


def is_correct(answer, key):
    return (answer["video_id"] == key["video_id"]
            and any(start <= answer["time_s"] <= end for start, end in key["ranges"]))


def main():
    parser = argparse.ArgumentParser()
    for name in ("videos", "queries", "key", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--models", nargs="+", default=[BASELINE_MODEL, CHECKPOINT_1_MODEL])
    parser.add_argument("--fps", nargs="+", type=float, default=[1.0, 2.0, 4.0])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))

    lines = ["| Model | fps | Frames | Index (s) | Vectors (KB) | Warm query (ms) | Correct | Details |",
             "|---|---|---|---|---|---|---|---|"]
    for model_id in args.models:
        encoder = Encoder(model_id, args.device)
        with tempfile.TemporaryDirectory() as warm:  # first run is slower, so do not time it
            build_index(args.videos, warm, encoder, 0.2, use_crops=False)
        for fps in args.fps:
            with tempfile.TemporaryDirectory() as folder:
                build_index(args.videos, folder, encoder, fps, use_crops=False)
                matrix, meta = load_index(folder)
            answers = search(matrix, meta, encoder, queries)
            timings = []
            for _ in range(5):  # one query at a time, like a real user
                for q in queries:
                    start = time.perf_counter()
                    search(matrix, meta, encoder, [q])
                    timings.append((time.perf_counter() - start) * 1000)
            marks = [is_correct(a, key[a["id"]]) for a in answers]
            details = ", ".join(f"{a['id']} {'OK' if ok else 'WRONG'} {a['video_id']}@{a['time_s']:g}"
                                for a, ok in zip(answers, marks))
            lines.append(f"| {model_id} | {fps:g} | {meta['frames']} | {meta['indexing_seconds']} | "
                         f"{meta['embeddings_bytes'] / 1024:.0f} | {statistics.median(timings):.1f} | "
                         f"{sum(marks)}/{len(marks)} | {details} |")
            print(lines[-1])
    text = "\n".join([f"Device: {encoder.device}. Warm query time is the median for one query.", ""]
                     + lines) + "\n"
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
