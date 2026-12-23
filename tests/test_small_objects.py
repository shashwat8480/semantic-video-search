"""Small-object tests. They use a simple stand-in model, so nothing is downloaded."""
import sys
import tempfile
import unittest
from pathlib import Path

import av
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crops import crop_boxes
from encoder import DEFAULT_MODEL
from index_store import build_index, load_index, search


class RedDetector:
    """Shrinks each image to a square and averages 16x16 blocks, like the real model's input.
    Its score for any query is the redness of the reddest block."""
    model_id, revision, device = "stand-in", None, "cpu"

    def __init__(self, input_size=256):
        self.size = input_size

    def encode_images(self, images):
        vectors = []
        for image in images:
            small = np.asarray(image.resize((self.size, self.size), Image.BOX), dtype=np.float32) / 255
            blocks = small.reshape(self.size // 16, 16, self.size // 16, 16, 3).mean(axis=(1, 3))
            red = np.clip(blocks[..., 0] - blocks[..., 1:].mean(-1), 0, 1).max()
            vectors.append([red, np.sqrt(1 - red ** 2)])
        return np.array(vectors, dtype=np.float32)

    def encode_texts(self, texts):
        return np.array([[1.0, 0.0]] * len(texts), dtype=np.float32)


def make_video(path):
    """2 s of grey. First second: a faint red wall. Second: a tiny, bright red object."""
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=10)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 1920, 1080, "yuv420p"
        for i in range(20):
            picture = np.full((1080, 1920, 3), 128, np.uint8)
            if i < 10:
                picture[:, :960] = (151, 123, 123)
            else:
                picture[500:545, 100:122] = (230, 20, 20)  # about the size of the fire hydrant
            out.mux(stream.encode(av.VideoFrame.from_ndarray(picture, "rgb24")))
        out.mux(stream.encode())


class SmallObjectTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.videos = Path(self.folder.name) / "videos"
        self.videos.mkdir()
        make_video(self.videos / "V9.mp4")

    def find(self, input_size, use_crops=False):
        index, model = Path(self.folder.name) / "index", RedDetector(input_size)
        build_index(self.videos, index, model, use_crops=use_crops)
        return search(*load_index(index), model, [{"id": "q", "text": "red"}])[0]["time_s"]

    def test_larger_input_finds_the_tiny_object(self):
        self.assertLess(self.find(256), 1.0)  # Checkpoint 1 size: fooled by the wall
        self.assertGreaterEqual(self.find(384), 1.0)  # Checkpoint 2 size: finds the object

    def test_crops_also_find_the_tiny_object(self):
        self.assertGreaterEqual(self.find(256, use_crops=True), 1.0)

    def test_default_model_uses_the_larger_input(self):
        self.assertTrue(DEFAULT_MODEL.endswith("-384"))

    def test_crops_cover_the_frame_and_overlap(self):
        for width, height in [(1920, 1080), (1920, 1072), (1080, 1920), (640, 480), (500, 500)]:
            boxes = crop_boxes(width, height)
            self.assertLessEqual(len(boxes), 8)
            side = boxes[0][2] - boxes[0][0]
            size = side // 4  # anything this big must fit completely inside some crop
            for x in range(0, width - size + 1, 20):
                for y in range(0, height - size + 1, 20):
                    self.assertTrue(any(l <= x and t <= y and x + size <= r and y + size <= b
                                        for l, t, r, b in boxes), (width, height, x, y))


if __name__ == "__main__":
    unittest.main()
