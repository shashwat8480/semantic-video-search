"""NOT_FOUND tests. They use a stand-in for the second model, so nothing is downloaded."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import judge
from verifier import check_moments


class FixedAnswers:
    """Pretends each frame number has a known yes-probability."""
    def __init__(self, answers):
        self.answers = answers

    def probability(self, frame, text):
        return self.answers[frame]


def check(answers, cutoff=0.38):
    return check_moments(FixedAnswers(answers), "a red bicycle", list(answers), lambda f: f, cutoff)


class RejectionTests(unittest.TestCase):
    def test_rejects_when_no_moment_is_convincing(self):
        self.assertIsNone(check({7: 0.27, 9: 0.29, 11: 0.29}))

    def test_keeps_the_most_convincing_moment_not_the_first(self):
        self.assertEqual(check({7: 0.44, 9: 0.44, 11: 0.56}), (11, 0.56))

    def test_no_moments_means_not_found(self):
        self.assertIsNone(check({}))

    def test_judging(self):
        here, gone = {"video_id": "V1", "ranges": [[5, 8]]}, {"absent": True}
        found = {"id": "q", "status": "FOUND", "video_id": "V1", "time_s": 6.0, "score": 0.5}
        missing = {"id": "q", "status": "NOT_FOUND"}
        self.assertEqual([judge(found, here), judge(missing, here), judge(found, gone), judge(missing, gone)],
                         ["right", "lost", "false match", "rejected"])


if __name__ == "__main__":
    unittest.main()
