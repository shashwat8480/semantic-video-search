"""Handle questions about the order of events, such as "the bus passing, before the cyclist appears".

One picture cannot show what came before or after it. So we split the question into the event we
want and the other event, score both on every frame, and use the times to combine them.
"""
import re

import numpy as np

from encoder import COMMAND
from index_store import score_frames, top_moments

# "After X, show Y" and "Before X, show Y"
LEADING = re.compile(r"^\s*(before|after)\s+(?P<other>.+?),\s*(?P<wanted>.+)$", re.IGNORECASE)
# "Y before X" and "Y, after X". The greedy first part means the last before/after is used.
MIDDLE = re.compile(r"^(?P<wanted>.+)[\s,]+(before|after)\s+(?P<other>.+)$", re.IGNORECASE)
MIN_GAP_S = 0.5  # the two events must be at least this far apart


def split_question(text):
    """Return (wanted event, "before" / "after" / None, other event)."""
    text = COMMAND.sub("", text).strip().rstrip(".?!")
    match = LEADING.match(text) or MIDDLE.match(text)
    if match:
        wanted = COMMAND.sub("", match["wanted"]).strip(" ,")
        other = match["other"].strip(" ,")
        if len(wanted.split()) >= 2 and len(other.split()) >= 2:
            relation = next(g for g in match.groups() if g.lower() in ("before", "after"))
            return wanted, relation.lower(), other
    return text, None, None


def combine_in_order(wanted, other, relation, video_ids, times):
    """Score each frame for the wanted event, given the best other event on the correct side of it.

    "after":  frame score = (wanted now + best other EARLIER in the same video) / 2
    "before": frame score = (wanted now + best other LATER in the same video) / 2
    Frames with nothing on that side get minus infinity, so they are never chosen.
    """
    result = np.full(len(wanted), -np.inf)
    video_ids, times = np.array(video_ids), np.array(times, dtype=float)
    for video in np.unique(video_ids):
        frames = np.flatnonzero(video_ids == video)
        for f in frames:
            gap = times[f] - times[frames] if relation == "after" else times[frames] - times[f]
            side = frames[gap >= MIN_GAP_S - 1e-6]
            if len(side):
                result[f] = (wanted[f] + other[side].max()) / 2
    return result


def shortlist(matrix, meta, encoder, text, count):
    """Return (text to check, best moments, score of every frame)."""
    wanted, relation, other = split_question(text)
    vectors = encoder.encode_texts([wanted] if relation is None else [wanted, other])
    scores, _ = score_frames(matrix, meta, vectors)
    final = scores[0]
    if relation:
        ordered = combine_in_order(scores[0], scores[1], relation, meta["video_ids"], meta["times_s"])
        if np.isfinite(ordered).any():
            final = ordered
    order = [f for f in (-final).argsort(kind="stable") if np.isfinite(final[f])]
    return wanted, top_moments(meta, order, count), final
