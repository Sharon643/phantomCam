import cv2
import mediapipe as mp
import numpy as np
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class PersonSegmenter:
    def __init__(self):
        options = vision.ImageSegmenterOptions(
            base_options=python.BaseOptions(
                model_asset_path=(
                    "assets/models/selfie_segmenter.tflite"
                )
            ),
            running_mode=vision.RunningMode.VIDEO,
            output_category_mask=False,
            output_confidence_masks=True
        )

        self.segmenter = (
            vision.ImageSegmenter.create_from_options(options)
        )

        self.start_time = time.monotonic()
        self.last_timestamp = -1

    def segment(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(
            (time.monotonic() - self.start_time) * 1000
        )

        timestamp = max(
            timestamp, self.last_timestamp + 1
        )

        self.last_timestamp = timestamp

        result = self.segmenter.segment_for_video(
            mp_image,
            timestamp
        )

        mask = result.confidence_masks[0].numpy_view().copy()

        mask = cv2.resize(
            mask,
            (frame.shape[1], frame.shape[0])
        )

        return np.clip(mask, 0, 1)

    def close(self):
        self.segmenter.close()