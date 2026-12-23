"""Test a guess about why a result is weak: does zooming in raise the score?

    python diagnose.py --index index --video videos/V2.mp4 --time 33.5 \
        --box 560 520 1040 880 --query "someone riding a bicycle between parked cars"

--box is left top right bottom, in pixels of the original frame.
"""
import argparse

from encoder import Encoder
from frames import frame_at
from index_store import load_index, score_frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--time", type=float, required=True)
    parser.add_argument("--box", type=int, nargs=4, required=True)
    parser.add_argument("--query", required=True)
    args = parser.parse_args()

    matrix, meta = load_index(args.index)
    encoder = Encoder(meta["model_id"], revision=meta["revision"])
    text = encoder.encode_texts([args.query])[0]
    frame = frame_at(args.video, args.time)
    full, crop = encoder.encode_images([frame, frame.crop(tuple(args.box))]) @ text
    scores = score_frames(matrix, meta, text[None], "full")[0][0]  # full frames only
    best = int(scores.argmax())
    print(f"Full frame at {args.time:g} s : {full:.4f}  (rank {(scores > full + 1e-5).sum() + 1} of {len(scores)})")
    print(f"Zoomed-in crop        : {crop:.4f}  (rank {(scores > crop).sum() + 1} of {len(scores)})")
    print(f"Best frame in index   : {scores[best]:.4f}  ({meta['video_ids'][best]} at {meta['times_s'][best]} s)")


if __name__ == "__main__":
    main()
