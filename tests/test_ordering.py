"""Before/after tests. No model is needed."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ordering import combine_in_order, split_question


class OrderingTests(unittest.TestCase):
    def test_before_in_the_middle(self):
        self.assertEqual(split_question("Show the bus crossing the road, before the cyclist appears."),
                         ("the bus crossing the road", "before", "the cyclist appears"))

    def test_after_at_the_start(self):
        self.assertEqual(split_question("After closing the door, show the man sitting down."),
                         ("the man sitting down", "after", "closing the door"))

    def test_questions_without_order_are_unchanged(self):
        self.assertEqual(split_question("Find a red bicycle beside a pink bench."),
                         ("a red bicycle beside a pink bench", None, None))
        self.assertEqual(split_question("Show an after-school club.")[1], None)

    def test_the_wanted_event_must_be_on_the_correct_side(self):
        # The wanted event happens at 1 s and 4 s. The other event happens at 3 s.
        wanted = np.array([0.1, 0.9, 0.1, 0.1, 0.8, 0.1])
        other = np.array([0.0, 0.0, 0.0, 0.9, 0.0, 0.0])
        videos, times = ["V1"] * 6, [0, 1, 2, 3, 4, 5]
        self.assertEqual(combine_in_order(wanted, other, "before", videos, times).argmax(), 1)
        self.assertEqual(combine_in_order(wanted, other, "after", videos, times).argmax(), 4)

    def test_events_in_different_videos_are_not_combined(self):
        wanted, other = np.array([0.0, 0.9, 0.2, 0.5]), np.array([0.0, 0.0, 0.9, 0.0])
        scores = combine_in_order(wanted, other, "after", ["V1", "V1", "V2", "V2"], [0, 1, 0, 1])
        self.assertEqual(scores.argmax(), 3)
        self.assertTrue(np.isinf(scores[0]) and np.isinf(scores[2]))  # nothing comes earlier


if __name__ == "__main__":
    unittest.main()
