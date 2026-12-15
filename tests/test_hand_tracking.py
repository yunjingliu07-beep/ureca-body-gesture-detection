"""Check the source-rate hand buffers independently of MediaPipe inference."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from classroom_behaviour.hand_tracking import HandTracker


def points(x):
    return [SimpleNamespace(x=x, y=0.5, z=0.01) for _ in range(21)]


class HandTrackingTests(unittest.TestCase):
    def test_duplicate_model_sides_stay_separate_and_missing_frames_clear_buffers(self):
        tracker = HandTracker(Path("hands.task"))
        tracker.landmarker = Mock()
        handedness = [SimpleNamespace(category_name="Left", score=0.9)]
        tracker.landmarker.detect_for_video.side_effect = [
            SimpleNamespace(hand_landmarks=[points(0.2), points(0.8)],
                            hand_world_landmarks=[points(0.02), points(0.08)],
                            handedness=[handedness, handedness]),
            SimpleNamespace(hand_landmarks=[], hand_world_landmarks=[], handedness=[]),
        ]
        observations = tracker.measure(None, 0, 1920, 1080)
        np.testing.assert_array_equal(observations["hand_detected"], [True, True])
        np.testing.assert_array_equal(observations["handedness"], ["Left", "Left"])
        np.testing.assert_allclose(observations["hands"][:, 0, 0], [0.2, 0.8])
        np.testing.assert_allclose(tracker.world[:, 0, 0], [0.02, 0.08])

        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        with patch("classroom_behaviour.hand_tracking.cv2.putText") as put_text:
            tracker.draw(image, {"right": 1})
        self.assertEqual(put_text.call_args.args[1], "Right")
        self.assertEqual(len(tracker.hand_points), 2)

        missing = tracker.measure(None, 33, 1920, 1080)
        np.testing.assert_array_equal(missing["hand_detected"], [False, False])
        np.testing.assert_array_equal(missing["handedness"], ["", ""])
        self.assertTrue(np.isnan(missing["hands"]).all())
        self.assertTrue(np.isnan(missing["handedness_scores"]).all())
        self.assertTrue(np.isnan(tracker.world).all())
        self.assertEqual(tracker.hand_points, [])

    def test_disabled_tracker_returns_no_observations(self):
        with HandTracker(None) as tracker:
            self.assertEqual(tracker.measure(None, 0, 1920, 1080), {})
            self.assertEqual(tracker.hand_points, [])


if __name__ == "__main__":
    unittest.main()
