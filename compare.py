"""Compare two indexes on the same queries: accuracy, ranks, cost and a picture.

    python compare.py --videos videos --queries queries.json --key answer_key.json \
        --before index_baseline --after index --out stage2/final --show Q11 Q12 Q13
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from encoder import Encoder
from frames import frame_at, list_videos
from index_store import load_index, score_frames, search

WIDTH, HEIGHT, BAR, TOP = 480, 270, 34, 3


def is_correct(meta, frame, key):
    return (meta["video_ids"][frame] == key.get("video_id")
            and any(a <= meta["times_s"][frame] <= b for a, b in key["ranges"]))


def top_moments(meta, order, gap_s=2.0, count=TOP):
    """Best frames, skipping any within 2 s of one already chosen (they look the same)."""
    chosen = []
    for frame in order:
        if all(meta["video_ids"][frame] != meta["video_ids"][c]
               or abs(meta["times_s"][frame] - meta["times_s"][c]) >= gap_s for c in chosen):
            chosen.append(int(frame))
        if len(chosen) == count:
            break
    return chosen


def main():
    parser = argparse.ArgumentParser()
    for name in ("videos", "queries", "key", "before", "after", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--show", nargs="*", default=[], help="query IDs to put in the picture")
    args = parser.parse_args()

    queries = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    indexes = {"Before": load_index(args.before), "After": load_index(args.after)}
    # Each index is searched with the model that built it.
    encoders = {name: Encoder(meta["model_id"], revision=meta["revision"])
                for name, (_, meta) in indexes.items()}
    texts = {name: e.encode_texts([q["text"] for q in queries]) for name, e in encoders.items()}

    # 1. The best answer, and the rank of the first correct frame, for every query.
    results = {}
    for name, (matrix, meta) in indexes.items():
        scores, crops = score_frames(matrix, meta, texts[name])
        for q, row, crop in zip(queries, scores, crops):
            order = (-row).argsort(kind="stable")
            rank = next((i + 1 for i, f in enumerate(order) if is_correct(meta, f, key[q["id"]])), None)
            results[name, q["id"]] = (order, rank, row, crop)
    lines = ["# Before and after", "",
             "Rank = position of the first correct frame. 1 means the answer is right.", "",
             "| Query | Before | Rank | After | Rank | Change |", "|---|---|---|---|---|---|"]
    for q in queries:
        cells, ranks = [], []
        for name in indexes:
            meta, (order, rank, _, _) = indexes[name][1], results[name, q["id"]]
            cells += [f"{meta['video_ids'][order[0]]} @ {meta['times_s'][order[0]]:g} s", str(rank)]
            ranks.append(rank or 10 ** 9)
        change = ("fixed" if ranks[1] == 1 < ranks[0] else "BROKEN" if ranks[0] == 1 < ranks[1]
                  else "better" if ranks[1] < ranks[0] else "worse" if ranks[1] > ranks[0] else "same")
        lines.append(f"| {q['id']} | {' | '.join(cells)} | {change} |")
    totals = [sum(results[n, q["id"]][1] == 1 for q in queries) for n in indexes]
    lines += ["", f"**Correct: {totals[0]} of {len(queries)} before, {totals[1]} of {len(queries)} after.**"]

    # 2. Cost.
    lines += ["", "## Cost", "", f"Device: {encoders['After'].device}", "",
              "| | Model | Frames | Vectors | Indexing (s) | Vectors on disk (MB) | Warm query (ms) |",
              "|---|---|---|---|---|---|---|"]
    for name, (matrix, meta) in indexes.items():
        encoder = encoders[name]
        search(matrix, meta, encoder, queries[:1])  # warm-up
        timings = []
        for q in queries * 3:
            start = time.perf_counter()
            search(matrix, meta, encoder, [q])
            timings.append((time.perf_counter() - start) * 1000)
        lines.append(f"| {name} | {meta['model_id']} | {meta['frames']} | {len(matrix)} | {meta['indexing_seconds']} | "
                     f"{matrix.nbytes / 1e6:.1f} | {statistics.median(timings):.1f} |")

    # 3. Other ways to combine the views, on the same index (only if it has crops).
    matrix, meta = indexes["After"]
    if len(matrix) > meta["frames"]:
        lines += ["", "## Ways to combine the scores (After index)", "", "| Method | Correct | Wrong |",
                  "|---|---|---|"]
        for method in ("full", "crop", "average"):
            scores, _ = score_frames(matrix, meta, texts["After"], method)
            wrong = [q["id"] for q, row in zip(queries, scores)
                     if not is_correct(meta, int(row.argmax()), key[q["id"]])]
            lines.append(f"| {method}{' (used)' if method == 'average' else ''} | "
                         f"{len(queries) - len(wrong)} of {len(queries)} | {', '.join(wrong) or 'none'} |")
    report = "\n".join(lines) + "\n"
    (out / "comparison.md").write_text(report, encoding="utf-8")
    print(report)

    # 4. Picture: top 3 moments before and after. Yellow box = best crop.
    shown = [q for q in queries if q["id"] in args.show]
    if not shown:
        return
    paths = {p.stem: p for p in list_videos(args.videos)}
    font = ImageFont.load_default(17)
    block = BAR + 2 * (HEIGHT + BAR)
    sheet = Image.new("RGB", (WIDTH * TOP, block * len(shown)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, q in enumerate(shown):
        y = i * block
        draw.rectangle((0, y, sheet.width, y + BAR), fill="#222222")
        draw.text((8, y + 7), f"{q['id']}: {q['text']}"[:150], fill="white", font=font)
        for r, name in enumerate(indexes):
            meta, (order, _, row, crop) = indexes[name][1], results[name, q["id"]]
            top = y + BAR + r * (HEIGHT + BAR)
            for c, f in enumerate(top_moments(meta, order)):
                video, time_s = meta["video_ids"][f], meta["times_s"][f]
                image = frame_at(paths[video], time_s)
                if crop[f] >= 0:
                    box = meta["crop_boxes"][video][crop[f]]
                    ImageDraw.Draw(image).rectangle(box, outline="yellow", width=8)
                sheet.paste(image.resize((WIDTH, HEIGHT)), (c * WIDTH, top))
                ok = is_correct(meta, f, key[q["id"]])
                draw.text((c * WIDTH + 8, top + HEIGHT + 6),
                          f"{name} #{c + 1}  {video} @ {time_s:.1f} s  {row[f]:.3f}  {'CORRECT' if ok else 'wrong'}",
                          fill="#0a7a2f" if ok else "#b00020", font=font)
    sheet.save(out / "comparison.jpg", quality=88)
    print(f"Saved {out / 'comparison.md'} and {out / 'comparison.jpg'}")


if __name__ == "__main__":
    main()
