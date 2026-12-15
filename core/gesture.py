import cv2
import mediapipe as mp
import time
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class GestureDetector:
    def __init__(self):
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path="assets/models/hand_landmarker.task"
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6
        )

        self.detector = vision.HandLandmarker.create_from_options(
            options
        )

        self.start_time = time.monotonic()
        self.last_timestamp = -1

        self.connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17)
        ]

    def detect(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = int(
            (time.monotonic() - self.start_time) * 1000
        )

        timestamp = max(timestamp, self.last_timestamp + 1)
        self.last_timestamp = timestamp

        return self.detector.detect_for_video(
            mp_image,
            timestamp
        )

    def draw(self, frame, result):
        height, width = frame.shape[:2]

        for hand in result.hand_landmarks:
            points = []

            for landmark in hand:
                x = int(landmark.x * width)
                y = int(landmark.y * height)
                points.append((x, y))

            for start, end in self.connections:
                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (255, 255, 255),
                    2
                )

            for point in points:
                cv2.circle(
                    frame,
                    point,
                    4,
                    (0, 255, 0),
                    -1
                )

        return frame
    def finger_extended(self, hand, mcp, pip, tip):
        a = np.array([
            hand[mcp].x,
            hand[mcp].y,
            hand[mcp].z
        ])

        b = np.array([
            hand[pip].x,
            hand[pip].y,
            hand[pip].z
        ])

        c = np.array([
            hand[tip].x,
            hand[tip].y,
            hand[tip].z
        ])

        ba = a - b
        bc = c - b

        denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

        if denominator < 1e-6:
            return False

        cosine = np.dot(ba, bc) / denominator

        angle = np.degrees(
            np.arccos(np.clip(cosine, -1.0, 1.0))
        )

        return angle > 160

    def classify(self, result):
        if len(result.hand_landmarks) != 1:
            return "NONE"

        hand = result.hand_landmarks[0]

        index = self.finger_extended(hand, 5, 6, 8)
        middle = self.finger_extended(hand, 9, 10, 12)
        ring = self.finger_extended(hand, 13, 14, 16)
        pinky = self.finger_extended(hand, 17, 18, 20)

        fingers = [index, middle, ring, pinky]

        if fingers == [True, True, False, False]:
            return "SHUNPO"

        if fingers == [True, True, True, False]:
            return "GENJUTSU"

        if fingers == [True, True, True, True]:
            return "REAPPEAR"

        return "NONE"

    def close(self):
        self.detector.close()