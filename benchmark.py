"""Measure index size and search speed, and save the answers.

    python benchmark.py --index index --queries queries.json --out stage4/baseline

- Cold start: a new process that loads both models and answers one query.
- Warm: one warm-up query, then 3 passes of the full list, one query at a time.
- Nothing is cached between queries, apart from the operating system's own file cache.
"""
import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from encoder import Encoder
from index_store import frame_file, load_index, score_frames, top_moments
from verifier import CUTOFF, MAX_WIDTH, MOMENTS, Verifier, check_moments


def now():
    """Wait for the GPU to finish, then read the clock."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()
    return time.perf_counter()


def folder_mb(folder):
    return sum(f.stat().st_size for f in Path(folder).rglob("*") if f.is_file()) / 1e6


def cold_start(index, query):
    with tempfile.TemporaryDirectory() as folder:
        question = Path(folder) / "one.json"
        question.write_text(json.dumps([query]))
        start = time.perf_counter()
        subprocess.run([sys.executable, str(Path(__file__).with_name("main.py")), "search", "--index", index,
                        "--queries", str(question), "--out", str(Path(folder) / "a.json")],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return time.perf_counter() - start


def picture_model_share(verifier, picture, text):
    """How the time for one picture splits: reading the picture, and everything after it."""
    spent = {}
    vision = verifier.model.model.visual
    before = vision.register_forward_pre_hook(lambda *_: spent.update(start=now()))
    after = vision.register_forward_hook(lambda *_: spent.update(vision=now() - spent["start"]))
    start = now()
    verifier.probability(picture, text)
    total = now() - start
    before.remove()
    after.remove()
    return spent.get("vision", 0.0), total


def main():
    parser = argparse.ArgumentParser()
    for name in ("index", "queries", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--passes", type=int, default=3)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8"))

    print("Cold start...", flush=True)
    cold = cold_start(args.index, queries[0])
    matrix, meta = load_index(args.index)
    encoder, verifier = Encoder(meta["model_id"], revision=meta["revision"]), Verifier()

    def open_frame(frame):
        return Image.open(frame_file(args.index, frame)).convert("RGB")

    def answer(query):
        start = now()
        scores, _ = score_frames(matrix, meta, encoder.encode_texts([query["text"]]))
        moments = top_moments(meta, (-scores[0]).argsort(kind="stable"), MOMENTS)
        shortlisted = now()
        best = check_moments(verifier, query["text"], moments, open_frame)
        done = now()
        if best is None:
            result = {"id": query["id"], "status": "NOT_FOUND"}
        else:
            result = {"id": query["id"], "status": "FOUND", "video_id": meta["video_ids"][best[0]],
                      "time_s": meta["times_s"][best[0]], "score": round(best[1], 4)}
        return result, shortlisted - start, done - shortlisted

    answer(queries[0])  # warm-up, not timed
    shortlist, verify = [], []
    for number in range(args.passes):
        answers = []
        for query in queries:
            result, a, b = answer(query)
            answers.append(result)
            shortlist.append(a)
            verify.append(b)
        print(f"Pass {number + 1} of {args.passes} done", flush=True)
    total = np.array(shortlist) + np.array(verify)
    shares = [picture_model_share(verifier, open_frame(i * (len(meta["times_s"]) // 5)), "a person") for i in range(5)]

    frames_dir = Path(args.index) / "frames"
    rows = [("Device", verifier.device), ("Indexed frames", meta["frames"]),
            ("Index build time", f"{meta['indexing_seconds']} s"),
            ("Index size on disk", f"{folder_mb(args.index):.1f} MB (pictures {folder_mb(frames_dir):.1f} MB)"),
            ("Verifier picture width and moments", f"{MAX_WIDTH} px, {MOMENTS} moments, cut-off {CUTOFF}"),
            ("Cold start, one query", f"{cold:.1f} s"),
            ("Warm median", f"{np.median(total):.2f} s"), ("Warm p95", f"{np.percentile(total, 95):.2f} s"),
            ("Part 1, shortlist (median)", f"{statistics.median(shortlist) * 1000:.0f} ms"),
            ("Part 2, second model (median)", f"{statistics.median(verify):.2f} s"),
            ("One picture: reading it / total", f"{statistics.median(s[0] for s in shares):.2f} s / "
                                                f"{statistics.median(s[1] for s in shares):.2f} s"),
            ("Timed queries", f"{len(total)} ({args.passes} passes of {len(queries)}), one warm-up, no caching")]
    report = "\n".join(["| Measure | Value |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows]) + "\n"
    (out / "benchmark.md").write_text(report, encoding="utf-8")
    (out / "answers.json").write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
    (out / "timings.json").write_text(json.dumps([round(float(t), 4) for t in total]), encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
