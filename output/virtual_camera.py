import cv2
import pyvirtualcam

from config import FRAME_WIDTH, FRAME_HEIGHT, FPS


class VirtualCamera:
    def __init__(self):
        self.camera = None
        self.enabled = False

    def start(self):
        if self.enabled:
            return True

        try:
            self.camera = pyvirtualcam.Camera(
                width=FRAME_WIDTH,
                height=FRAME_HEIGHT,
                fps=FPS,
                fmt=pyvirtualcam.PixelFormat.BGR,
                backend="obs"
            )

            self.enabled = True

            print(
                f"Virtual camera started: "
                f"{self.camera.device}"
            )

            return True

        except Exception as error:
            print(f"Virtual camera error: {error}")
            return False

    def send(self, frame):
        if not self.enabled:
            return

        if frame.shape[:2] != (FRAME_HEIGHT, FRAME_WIDTH):
            frame = cv2.resize(
                frame,
                (FRAME_WIDTH, FRAME_HEIGHT)
            )

        # Unmirror the outgoing video
        frame = cv2.flip(frame, 1)

        self.camera.send(frame)

    def stop(self):
        if self.camera is not None:
            self.camera.close()
            self.camera = None

        self.enabled = False

        print("Virtual camera stopped")