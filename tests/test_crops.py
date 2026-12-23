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
from index_store import build_index, load_index, search


class RedDetector:
    """Shrinks each image to 256x256 and averages 16x16 blocks, like the real model's input.
    Its score for any query is the redness of the reddest block."""
    model_id, revision, device = "stand-in", None, "cpu"

    def encode_images(self, images):
        vectors = []
        for image in images:
            small = np.asarray(image.resize((256, 256), Image.BOX), dtype=np.float32) / 255
            blocks = small.reshape(16, 16, 16, 16, 3).mean(axis=(1, 3))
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
                picture[500:545, 150:172] = (230, 20, 20)  # about the size of the fire hydrant
            out.mux(stream.encode(av.VideoFrame.from_ndarray(picture, "rgb24")))
        out.mux(stream.encode())


class CropTests(unittest.TestCase):
    def test_tiny_object_is_found_only_with_crops(self):
        with tempfile.TemporaryDirectory() as folder:
            videos = Path(folder) / "videos"
            videos.mkdir()
            make_video(videos / "V9.mp4")
            found = {}
            for use_crops in (False, True):
                build_index(videos, Path(folder) / "index", RedDetector(), use_crops=use_crops)
                matrix, meta = load_index(Path(folder) / "index")
                found[use_crops] = search(matrix, meta, RedDetector(), [{"id": "q", "text": "red"}])[0]
        self.assertLess(found[False]["time_s"], 1.0)  # full frame only: fooled by the wall
        self.assertGreaterEqual(found[True]["time_s"], 1.0)  # with crops: finds the object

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
