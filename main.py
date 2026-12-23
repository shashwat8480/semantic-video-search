"""Search a folder of videos with plain-English questions.

    python main.py index  --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from encoder import DEFAULT_MODEL, Encoder
from index_store import build_index, load_index, search


def run_index(args):
    encoder = Encoder(args.model, args.device)
    print(f"Model {encoder.model_id} (version {encoder.revision}) on {encoder.device}")
    meta = build_index(args.videos, args.out, encoder, args.fps, args.batch_size,
                       use_crops=args.crops)
    print(f"Indexed {meta['frames']} frames ({meta['vectors']} vectors) in {meta['indexing_seconds']} s "
          f"({meta['embeddings_bytes'] / 1024:.0f} KB) -> {args.out}")


def run_search(args):
    matrix, meta = load_index(args.index)
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    # The query must use exactly the model that built the index.
    encoder = Encoder(meta["model_id"], args.device, meta["revision"])
    if queries:
        search(matrix, meta, encoder, queries[:1])  # warm-up, not timed
    answers, timings = [], []
    for query in queries:  # one at a time, like a real user
        start = time.perf_counter()
        answers += search(matrix, meta, encoder, [query])
        timings.append((time.perf_counter() - start) * 1000)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
    for a in answers:
        print(f"{a['id']}: {a['video_id']} at {a['time_s']} s (score {a['score']})")
    if timings:
        print(f"Warm latency: {statistics.median(timings):.1f} ms per query (median)")
    print(f"Saved {args.out}")


def main():
    parser = argparse.ArgumentParser(description="Semantic video search")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("index", help="read the videos once and save the index")
    p.add_argument("--videos", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=float, default=2.0, help="frames sampled per second")
    p.add_argument("--crops", action="store_true",
                   help="also index 8 zoomed-in crops per frame (slower, did not help in our tests)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="auto")
    p.set_defaults(run=run_index)

    p = commands.add_parser("search", help="answer questions from the saved index")
    p.add_argument("--index", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto")
    p.set_defaults(run=run_search)

    args = parser.parse_args()
    if getattr(args, "fps", 1) <= 0:
        parser.error("--fps must be greater than 0")
    args.run(args)


if __name__ == "__main__":
    main()
