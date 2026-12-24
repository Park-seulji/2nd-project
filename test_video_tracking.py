import unittest
from unittest.mock import patch

import cv2
import numpy as np

from face_matching import match_person, merge_people
from video_tracking import FaceTracker, predict_box


class FaceTests(unittest.TestCase):
    def test_crossfade_drops_old_positions(self):
        tracker = FaceTracker(24, {}, set())
        old = (8, 8, 40, 40)
        new = (92, 8, 124, 40)
        frame = np.zeros((90, 160, 3), np.uint8)
        frame[:, :80] = 180
        with patch("video_tracking.detect") as detect:
            detect.return_value = [old]
            tracker.step(frame)
            detect.return_value = [new]
            for i in range(1, 11):
                masks = tracker.step(cv2.addWeighted(frame, 1-i/10, 180-frame, i/10, 0))
                self.assertIn(new, masks)
            self.assertNotIn(old, masks)

    def test_continuous_confirmation(self):
        tracker = FaceTracker(24, {}, {1})
        boxes = [(2, 2, 32, 32)]
        for pid, masked in [(1, True), (1, True), (1, False), (None, True),
                            (1, True), (2, True), (1, True)]:
            self.assertEqual(bool(tracker.update(boxes, [pid])), masked)

    def test_missing_unknown(self):
        tracker = FaceTracker(24, {}, set())
        boxes = [(2, 2, 32, 32)]
        tracker.update(boxes, [None])
        for _ in range(18):
            self.assertEqual(tracker.update([], []), boxes)
        self.assertEqual(tracker.update([], []), [])

    def test_duplicate_id_and_overlap(self):
        tracker = FaceTracker(24, {}, {1, 2})
        for _ in range(5):
            boxes = [(0, 0, 32, 32), (45, 0, 77, 32)]
            self.assertEqual(tracker.update(boxes, [1, 1]), boxes)
        for _ in range(5):
            boxes = [(0, 0, 32, 32), (14, 0, 46, 32)]
            masks = tracker.update(boxes, [1, 2])
            self.assertTrue(all(b in masks for b in boxes))

    def test_one_strong_sample_is_not_enough(self):
        good = np.array([1., 0.])
        other = np.array([0., 1.])
        people = {1: {"features": [good, other, other]}}
        self.assertIsNone(match_person(good, people))
        self.assertIsNone(match_person(None, people))
        self.assertIsNone(match_person(np.array([np.nan, 1.]), people))

    def test_missing_selected_face_is_masked_immediately(self):
        tracker = FaceTracker(24, {}, {1})
        boxes = [(2, 2, 32, 32)]
        for _ in range(3):
            masks = tracker.update(boxes, [1])
        self.assertEqual(masks, [])
        self.assertEqual(tracker.update([], []), boxes)
        self.assertEqual(tracker.update(boxes, [1]), boxes)

    def test_optical_flow(self):
        frame = np.zeros((160, 160), np.uint8)
        frame[40:100, 40:100] = np.random.default_rng(7).integers(0, 256, (60, 60))
        shifted = cv2.warpAffine(frame, np.float32([[1, 0, 6], [0, 1, 3]]), (160, 160))
        self.assertEqual(predict_box(frame, shifted, (40, 40, 100, 100)), (46, 43, 106, 103))

    def test_merge_and_ambiguity(self):
        sample = np.array([1., 0.])
        people = {i: dict(features=[sample, sample], seen={n}, best_area=1)
                  for i, n in enumerate([1, 2, 2], 1)}
        merge_people(people)
        self.assertEqual(set(people), {1, 3})
        self.assertEqual(people[1]["seen"], {1, 2})
        self.assertIsNone(match_person(sample, people))


if __name__ == "__main__":
    unittest.main()
