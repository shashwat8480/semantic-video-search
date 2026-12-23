"""Timestamp tests on small generated videos. Run: python -m unittest discover tests"""
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from encoder import clean_query
from frames import frame_at, sample_frames


def make_video(path, times_ms):
    """Each frame's brightness encodes its position, so we can tell frames apart."""
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 64, 64, "yuv420p"
        codec.time_base = Fraction(1, 1000)
        for i, ms in enumerate(times_ms):
            frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), 20 + i * 5, np.uint8), "rgb24")
            frame.pts, frame.time_base = ms, Fraction(1, 1000)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())


def position(image):
    return round((np.asarray(image).mean() - 20) / 5)


class FrameTests(unittest.TestCase):
    def check(self, times_ms, fps, expected_ms):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.mp4"
            make_video(path, times_ms)
            got = [(round(t * 1000), position(im)) for t, im in sample_frames(path, fps)]
            self.assertEqual([ms for ms, _ in got], expected_ms)
            start = times_ms[0]
            for ms, pos in got:  # the picture must be the one shown at that time
                self.assertEqual(times_ms[pos] - start, ms)
                self.assertEqual(position(frame_at(path, ms / 1000)), pos)

    def test_constant_frame_rate(self):
        self.check(list(range(0, 2000, 100)), 2, [0, 500, 1000, 1500])

    def test_variable_frame_rate(self):
        self.check([0, 100, 200, 900, 1000, 1100, 1700, 2600], 2, [0, 900, 1000, 1700, 2600])

    def test_command_words_removed(self):
        self.assertEqual(clean_query("Show me a white bus."), "a white bus")
        self.assertEqual(clean_query("Findings on a desk"), "findings on a desk")


if __name__ == "__main__":
    unittest.main()
