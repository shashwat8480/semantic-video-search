"""Compare two answer files with the answer key, including NOT_FOUND answers.

    python evaluate.py --before stage3/baseline_answers.json --after answers.json --key answer_key.json --out stage3/results.md
"""
import argparse
import json
from pathlib import Path


def judge(answer, key):
    """One of: right, wrong moment, false match, rejected, lost."""
    found = answer["status"] == "FOUND"
    if key.get("absent"):
        return "false match" if found else "rejected"
    if not found:
        return "lost"
    inside = answer["video_id"] == key["video_id"] and any(
        start <= answer["time_s"] <= end for start, end in key["ranges"])
    return "right" if inside else "wrong moment"


def show(answer):
    return f"{answer['video_id']} @ {answer['time_s']:g} s" if answer["status"] == "FOUND" else "NOT_FOUND"


def main():
    parser = argparse.ArgumentParser()
    for name in ("before", "after", "key", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    before, after = ({a["id"]: a for a in json.loads(Path(p).read_text(encoding="utf-8"))}
                     for p in (args.before, args.after))
    results = {name: {i: judge(a, key[i]) for i, a in answers.items()}
               for name, answers in (("Before", before), ("After", after))}
    absent = [i for i in after if key[i].get("absent")]
    present = [i for i in after if not key[i].get("absent")]

    lines = ["# Before and after", "", "| | Before | After |", "|---|---|---|"]
    def count(label, ids, good):
        cells = [f"{sum(results[n][i] in good for i in ids)} of {len(ids)}" for n in results]
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    count("False matches rejected", absent, {"rejected"})
    count("Genuine matches lost (answered NOT_FOUND)", present, {"lost"})
    count("Genuine matches with the right moment", present, {"right"})
    count("**All correct**", absent + present, {"right", "rejected"})
    lines += ["", "| Query | Before | | After | |", "|---|---|---|---|---|"]
    lines += [f"| {i} | {show(before[i])} | {results['Before'][i]} | {show(after[i])} | {results['After'][i]} |"
              for i in after]
    report = "\n".join(lines) + "\n"
    Path(args.out).write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
