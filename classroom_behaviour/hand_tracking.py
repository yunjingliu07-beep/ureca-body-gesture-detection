"""Source-rate hand landmarks for the teacher crop."""

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarksConnections


def in_frame_points(landmarks, width, height):
    return {
        index: (round(point.x * (width - 1)), round(point.y * (height - 1)))
        for index, point in enumerate(landmarks)
        if np.isfinite([point.x, point.y]).all() and 0 <= point.x < 1 and 0 <= point.y < 1
    }


class HandTracker:
    """Reuse one frame of buffers and keep detector slots local to each frame."""

    def __init__(self, model_path):
        self.model_path = model_path
        self.landmarker = None
        self.coordinates = np.full((2, 21, 3), np.nan, dtype=np.float32)
        self.world = np.full_like(self.coordinates, np.nan)
        self.detected = np.zeros(2, dtype=bool)
        self.handedness = np.full(2, "", dtype="U8")
        self.scores = np.full(2, np.nan, dtype=np.float32)
        self.hand_points = []

    def __enter__(self):
        if self.model_path is not None:
            vision = mp.tasks.vision
            self.landmarker = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(
                        model_asset_path=str(self.model_path),
                        delegate=mp.tasks.BaseOptions.Delegate.CPU,
                    ),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                )
            )
        return self

    def __exit__(self, *_):
        if self.landmarker is not None:
            self.landmarker.close()

    def measure(self, image, timestamp_ms, width, height):
        """Expose current detections until the next call overwrites the buffers."""
        if self.landmarker is None:
            return {}
        self.coordinates.fill(np.nan)
        self.world.fill(np.nan)
        self.detected.fill(False)
        self.handedness.fill("")
        self.scores.fill(np.nan)
        self.hand_points.clear()

        result = self.landmarker.detect_for_video(image, timestamp_ms)
        for slot, landmarks in enumerate(result.hand_landmarks):
            self.detected[slot] = True
            self.coordinates[slot] = [[p.x, p.y, p.z] for p in landmarks]
            if slot < len(result.hand_world_landmarks):
                self.world[slot] = [[p.x, p.y, p.z] for p in result.hand_world_landmarks[slot]]
            if slot < len(result.handedness) and result.handedness[slot]:
                category = max(result.handedness[slot], key=lambda item: item.score)
                self.handedness[slot] = category.category_name
                self.scores[slot] = category.score
            self.hand_points.append((str(self.handedness[slot]), in_frame_points(landmarks, width, height)))

        return {"hands": self.coordinates, "hand_detected": self.detected,
                "handedness": self.handedness, "handedness_scores": self.scores}

    def draw(self, image, side_slots=None):
        hands = self.hand_points if side_slots is None else (
            (side.title(), self.hand_points[slot][1]) for side, slot in side_slots.items())
        for label, points in hands:
            color = (255, 100, 255) if label == "Left" else (0, 160, 255)
            for edge in HandLandmarksConnections.HAND_CONNECTIONS:
                if edge.start in points and edge.end in points:
                    cv2.line(image, points[edge.start], points[edge.end], color, 2, cv2.LINE_AA)
            for point in points.values():
                cv2.circle(image, point, 2, color, -1, cv2.LINE_AA)
            if label and 0 in points:
                cv2.putText(image, label, points[0], cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
