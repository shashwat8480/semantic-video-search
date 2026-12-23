"""Search a folder of videos with plain-English questions.

    python main.py index  --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from PIL import Image

from encoder import DEFAULT_MODEL, Encoder
from index_store import (build_index, frame_file, load_index, score_frames, search,
                         top_moments)


def run_index(args):
    encoder = Encoder(args.model, args.device)
    print(f"Model {encoder.model_id} (version {encoder.revision}) on {encoder.device}")
    meta = build_index(args.videos, args.out, encoder, args.fps, args.batch_size,
                       use_crops=args.crops, save_frames=True)
    print(f"Indexed {meta['frames']} frames ({meta['vectors']} vectors) in {meta['indexing_seconds']} s "
          f"({meta['embeddings_bytes'] / 1024:.0f} KB) -> {args.out}")


def run_search(args):
    matrix, meta = load_index(args.index)
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    # The query must use exactly the model that built the index.
    encoder = Encoder(meta["model_id"], args.device, meta["revision"])
    if queries:
        search(matrix, meta, encoder, queries[:1])  # warm-up, not timed

    if args.no_verify:  # Checkpoint 2 behaviour: always answer FOUND
        answers, timings = [], []
        for query in queries:  # one at a time, like a real user
            start = time.perf_counter()
            answers += search(matrix, meta, encoder, [query])
            timings.append(time.perf_counter() - start)
    else:
        answers, timings = search_and_verify(args, matrix, meta, encoder, queries)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
    if timings:
        print(f"Warm latency: {statistics.median(timings) * 1000:.1f} ms per query (median)")
    print(f"Saved {args.out}")


def search_and_verify(args, matrix, meta, encoder, queries):
    """Step 1: SigLIP picks the best moments. Step 2: a second model accepts or rejects them."""
    from verifier import MOMENTS, Verifier, check_moments  # loaded only when needed

    if not frame_file(args.index, len(meta["times_s"]) - 1).exists():
        raise SystemExit("This index has no saved frames. Build it again with 'python main.py index'.")

    shortlists, timings = [], []
    for query in queries:
        start = time.perf_counter()
        scores, _ = score_frames(matrix, meta, encoder.encode_texts([query["text"]]))
        shortlists.append(top_moments(meta, (-scores[0]).argsort(kind="stable"), MOMENTS))
        timings.append(time.perf_counter() - start)

    verifier = Verifier(device=args.device)
    print(f"Verifier {verifier.model_id} (version {verifier.revision}) on {verifier.device}")
    if queries:  # warm-up, not timed
        verifier.probability(Image.open(frame_file(args.index, 0)).convert("RGB"), "a room")
    answers = []
    for i, (query, moments) in enumerate(zip(queries, shortlists)):
        start = time.perf_counter()
        best = check_moments(verifier, query["text"], moments,
                             lambda f: Image.open(frame_file(args.index, f)).convert("RGB"))
        timings[i] += time.perf_counter() - start
        if best is None:
            answers.append({"id": query["id"], "status": "NOT_FOUND"})
            print(f"{query['id']}: NOT_FOUND")
        else:
            frame, yes = best
            answers.append({"id": query["id"], "status": "FOUND", "video_id": meta["video_ids"][frame],
                            "time_s": meta["times_s"][frame], "score": round(yes, 4)})
            print(f"{query['id']}: {meta['video_ids'][frame]} at {meta['times_s'][frame]} s (yes {yes:.3f})")
    return answers, timings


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
    p.add_argument("--no-verify", action="store_true",
                   help="skip the second check and always answer FOUND (fast, Checkpoint 2)")
    p.add_argument("--device", default="auto")
    p.set_defaults(run=run_search)

    args = parser.parse_args()
    if getattr(args, "fps", 1) <= 0:
        parser.error("--fps must be greater than 0")
    args.run(args)


if __name__ == "__main__":
    main()
