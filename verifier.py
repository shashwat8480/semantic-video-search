"""Ask a small vision-language model whether a frame really shows what the query describes.

SigLIP compares one vector per picture with one vector per sentence, so "a red bicycle beside the
pink bench" still scores well on a picture with only the bench. This model reads both together.
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # use the CPU for anything a Mac GPU lacks

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from encoder import COMMAND, pick_device, weights_version

DEFAULT_VERIFIER = "Qwen/Qwen3.5-0.8B"
CUTOFF = 0.37885  # chosen on the 30 practice queries, for this picture width (see stage4)
MOMENTS = 3  # how many of SigLIP's best moments are checked per query
MAX_WIDTH = 960  # pictures are shrunk to this width to save time (was 1280 in Checkpoint 3)

QUESTION = ('Description: "{text}"\n'
            "Does this picture clearly show everything in the description, including the right objects, "
            "colours, actions and places? If any part is missing or different, the answer is no. "
            "Answer with one word: yes or no.")


class Verifier:
    def __init__(self, model_id=DEFAULT_VERIFIER, device="auto", revision=None, width=MAX_WIDTH):
        self.width = width  # smaller pictures are faster but lose detail
        self.model_id, self.device = model_id, pick_device(device)
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, dtype=dtype).to(self.device).eval()
        self.revision = weights_version(model_id, revision)
        self.yes = self._token_ids("yes", "Yes", " yes", " Yes")
        self.no = self._token_ids("no", "No", " no", " No")
        if not self.yes or not self.no or set(self.yes) & set(self.no):
            raise SystemExit(f"{model_id}: could not find separate word pieces for yes and no.")

    def _token_ids(self, *words):
        ids = {tuple(self.processor.tokenizer.encode(w, add_special_tokens=False)) for w in words}
        return sorted({i[0] for i in ids if len(i) == 1})

    @torch.inference_mode()
    def probability(self, image, text):
        """How sure the model is of "yes" rather than "no", from 0 to 1."""
        if image.width > self.width:
            image = image.resize((self.width, round(image.height * self.width / image.width)))
        text = COMMAND.sub("", text).strip().rstrip(".")
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": QUESTION.format(text=text)}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True,
                                                    tokenize=False, enable_thinking=False)
        if prompt.rstrip().endswith("<think>"):  # close the thinking part, so the answer comes next
            prompt = prompt.rstrip() + "\n\n</think>\n\n"
        inputs = self.processor(text=[prompt], images=[image], return_tensors="pt").to(self.device)
        # One forward pass: read the scores of the next word instead of writing an answer.
        logits = self.model(**inputs, logits_to_keep=1).logits[0, -1].float()
        yes, no = logits[self.yes].logsumexp(0), logits[self.no].logsumexp(0)
        answer = float(torch.sigmoid(yes - no))
        if answer != answer:  # NaN is the only number not equal to itself
            raise RuntimeError(f"{self.model_id} returned an invalid number on {self.device}.")
        return answer


def check_moments(verifier, text, moments, open_frame, cutoff=CUTOFF):
    """Return (frame number, yes-probability) of the most convincing moment, or None to reject."""
    answers = [(verifier.probability(open_frame(frame), text), frame) for frame in moments]
    if not answers:
        return None
    best = max(answers, key=lambda a: a[0])  # on a tie, SigLIP's higher-ranked moment wins
    return (best[1], best[0]) if best[0] >= cutoff else None


def main():
    """Quick check: python verifier.py --video videos/V1.mp4 --time 26 --text "an ATM" "a giraffe" """
    import argparse
    import time

    from frames import frame_at

    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--time", type=float, required=True)
    parser.add_argument("--text", nargs="+", required=True)
    parser.add_argument("--model", default=DEFAULT_VERIFIER)
    parser.add_argument("--width", type=int, default=MAX_WIDTH)
    parser.add_argument("--box", type=int, nargs=4, help="zoom in: left top right bottom, in video pixels")
    args = parser.parse_args()
    verifier, image = Verifier(args.model, width=args.width), frame_at(args.video, args.time)
    if args.box:
        image = image.crop(tuple(args.box))
    print(f"{verifier.model_id} (version {verifier.revision}) on {verifier.device}")
    for text in args.text:
        start = time.perf_counter()
        answer = verifier.probability(image, text)
        print(f"  yes {answer:5.1%}   {time.perf_counter() - start:4.1f} s   {text}")


if __name__ == "__main__":
    main()
