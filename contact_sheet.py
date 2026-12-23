"""Make one image showing the chosen frame for every query.

    python contact_sheet.py --videos videos --queries queries.json --answers answers.json --out contact_sheet.jpg
"""
import argparse
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from frames import frame_at, list_videos

WIDTH, HEIGHT, CAPTION, COLUMNS = 640, 360, 84, 2


def main():
    parser = argparse.ArgumentParser()
    for name in ("videos", "queries", "answers", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()

    paths = {p.stem: p for p in list_videos(args.videos)}
    text = {q["id"]: q["text"] for q in json.loads(Path(args.queries).read_text(encoding="utf-8"))}
    answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
    rows = (len(answers) + COLUMNS - 1) // COLUMNS
    sheet = Image.new("RGB", (WIDTH * COLUMNS, (HEIGHT + CAPTION) * rows), "white")
    draw = ImageDraw.Draw(sheet)
    big, small = ImageFont.load_default(22), ImageFont.load_default(17)

    for i, a in enumerate(answers):
        x, y = (i % COLUMNS) * WIDTH, (i // COLUMNS) * (HEIGHT + CAPTION)
        caption = "\n".join(textwrap.wrap(text.get(a["id"], ""), 74)[:2])
        draw.text((x + 10, y + HEIGHT + 34), caption, fill="#444444", font=small)
        if a["status"] != "FOUND":
            draw.rectangle((x + 4, y + 4, x + WIDTH - 4, y + HEIGHT - 4), fill="#eeeeee")
            draw.text((x + WIDTH // 2, y + HEIGHT // 2), "NOT FOUND", fill="#b00020", font=big, anchor="mm")
            draw.text((x + 10, y + HEIGHT + 4), a["id"], fill="black", font=big)
            continue
        frame = frame_at(paths[a["video_id"]], a["time_s"])  # read again from the video
        frame.thumbnail((WIDTH, HEIGHT))
        sheet.paste(frame, (x + (WIDTH - frame.width) // 2, y))
        draw.text((x + 10, y + HEIGHT + 4), f"{a['id']}   {a['video_id']} @ {a['time_s']:.2f} s   "
                  f"score {a['score']:.3f}", fill="black", font=big)
    sheet.save(args.out, quality=88)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
