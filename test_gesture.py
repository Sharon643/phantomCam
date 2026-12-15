import cv2

from core.camera import Camera
from core.gesture import GestureDetector
from core.gesture_controller import GestureController


def main():
    camera = Camera()
    detector = GestureDetector()
    controller = GestureController()

    last_ability = "NONE"

    try:
        while True:
            frame = camera.read()

            if frame is None:
                break

            result = detector.detect(frame)
            gesture = detector.classify(result)

            activated = controller.update(gesture)

            if activated:
                last_ability = activated
                print(f"ABILITY ACTIVATED: {activated}")

            preview = detector.draw(frame.copy(), result)

            cv2.putText(
                preview,
                f"Gesture: {gesture}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                preview,
                f"Last ability: {last_ability}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.imshow("PhantomCam - Gesture Test", preview)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()