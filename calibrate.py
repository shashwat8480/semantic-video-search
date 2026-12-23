"""Find a rule for answering NOT_FOUND.

Thresholds are chosen on stage3/calibration_queries.json only, then tested on the official queries.

    python calibrate.py --videos videos --index index --queries queries.json --key answer_key.json --out stage3
"""
import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from compare import is_correct, top_moments
from encoder import Encoder
from frames import frame_at, list_videos
from index_store import load_index, score_frames
from verifier import DEFAULT_VERIFIER, Verifier

SIGNALS = {
    "similarity": "SigLIP score of the best frame",
    "stand_out": "best score minus the average score of all frames",
    "verify_1": "verifier's yes-probability for the best frame",
    "verify_k": "highest yes-probability among the top moments",
}


def best_threshold(values, present):
    """The cut-off with the best average of (present kept) and (absent rejected)."""
    values, present = np.array(values), np.array(present)
    points = np.unique(values)
    cuts = np.concatenate([[points[0] - 1e-6], (points[1:] + points[:-1]) / 2])
    quality = [((values[present] >= c).mean() + (values[~present] < c).mean()) / 2 for c in cuts]
    return float(cuts[int(np.argmax(quality))])


def separation(values, present):
    """Chance that a present query beats an absent one (0.5 = useless, 1 = perfect)."""
    values, present = np.array(values), np.array(present)
    a, b = values[present][:, None], values[~present][None]
    return float((a > b).mean() + (a == b).mean() / 2)


def main():
    parser = argparse.ArgumentParser()
    for name in ("videos", "index", "queries", "key", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--calibration", default="stage3/calibration_queries.json")
    parser.add_argument("--verifier", default=DEFAULT_VERIFIER)
    parser.add_argument("--top", type=int, default=3, help="moments the verifier looks at per query")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    official = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    practice = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    rows = [{"id": q["id"], "text": q["text"], "set": "calibration", "present": q["present"]} for q in practice]
    rows += [{"id": q["id"], "text": q["text"], "set": "test", "present": not key[q["id"]].get("absent")}
             for q in official]

    matrix, meta = load_index(args.index)
    encoder = Encoder(meta["model_id"], revision=meta["revision"])
    scores, _ = score_frames(matrix, meta, encoder.encode_texts([r["text"] for r in rows]))
    del encoder  # free memory before loading the second model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    for row, s in zip(rows, scores):
        row["moments"] = top_moments(meta, (-s).argsort(kind="stable"), count=args.top)
        row["similarity"] = float(s.max())
        row["stand_out"] = float(s.max() - s.mean())

    verifier = Verifier(args.verifier)
    print(f"Verifier {verifier.model_id} (version {verifier.revision}) on {verifier.device}")
    paths = {p.stem: p for p in list_videos(args.videos)}
    images, timings = {}, []
    for number, row in enumerate(rows, 1):
        row["yes"] = []
        for f in row["moments"]:
            if f not in images:
                images[f] = frame_at(paths[meta["video_ids"][f]], meta["times_s"][f])
                images[f].thumbnail((1280, 1280))
            start = time.perf_counter()
            row["yes"].append(round(verifier.probability(images[f], row["text"]), 4))
            timings.append(time.perf_counter() - start)
        row["verify_1"], row["verify_k"] = row["yes"][0], max(row["yes"])
        row["where"] = [f"{meta['video_ids'][f]}@{meta['times_s'][f]:g}" for f in row["moments"]]
        print(f"[{number}/{len(rows)}] {row['id']} {'present' if row['present'] else 'ABSENT '} "
              f"sim {row['similarity']:.3f}  yes {row['yes']}  {row['where']}", flush=True)

    train = [r for r in rows if r["set"] == "calibration"]
    test = [r for r in rows if r["set"] == "test"]
    there, absent = [r for r in test if r["present"]], [r for r in test if not r["present"]]
    lines = ["# Choosing a rejection rule", "",
             f"Verifier: {verifier.model_id}, version {verifier.revision}, {verifier.device}, "
             f"{statistics.median(timings):.2f} s per picture, {args.top} pictures per query.", "",
             f"Cut-offs chosen on {len(train)} practice queries. Tested on the {len(test)} official ones.", "",
             "| Signal | Separation (practice) | Cut-off | Absent rejected (test) | Present kept (test) "
             "| Kept and right moment (test) |", "|---|---|---|---|---|---|"]
    for name, meaning in SIGNALS.items():
        cut = best_threshold([r[name] for r in train], [r["present"] for r in train])
        kept = [r for r in there if r[name] >= cut]
        # With verify_k the verifier also picks the moment; otherwise SigLIP's best frame is used.
        right = sum(is_correct(meta, r["moments"][int(np.argmax(r["yes"])) if name == "verify_k" else 0],
                               key[r["id"]]) for r in kept)
        lines.append(f"| {name}: {meaning} | "
                     f"{separation([r[name] for r in train], [r['present'] for r in train]):.2f} | {cut:.3f} | "
                     f"{sum(r[name] < cut for r in absent)} of {len(absent)} | {len(kept)} of {len(there)} | "
                     f"{right} of {len(there)} |")
    report = "\n".join(lines) + "\n"
    tag = args.verifier.split("/")[-1]
    (out / f"calibration_{tag}.md").write_text(report, encoding="utf-8")
    (out / f"signals_{tag}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
