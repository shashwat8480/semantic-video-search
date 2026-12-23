"""Overlapping square crops, so small things look bigger to the model."""
import math

CROP_SIZE = 0.6   # crop side, as a share of the frame's shorter side
MAX_STEP = 2 / 3  # distance between crops, as a share of the crop side


def _starts(length, side):
    """Evenly spaced start positions that cover `length` from edge to edge."""
    # The small tolerance stops 1072-pixel video from getting an extra row by rounding.
    count = max(1, math.ceil((length - side) / (side * MAX_STEP) - 0.05) + 1)
    if count == 1:
        return [0]
    return [round(i * (length - side) / (count - 1)) for i in range(count)]


def crop_boxes(width, height):
    """(left, top, right, bottom) of every crop. 1920x1080 gives 4 x 2 = 8 crops."""
    side = round(CROP_SIZE * min(width, height))
    return [(x, y, x + side, y + side)
            for y in _starts(height, side) for x in _starts(width, side)]
