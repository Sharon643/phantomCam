import cv2

from core.camera import Camera
from core.background import BackgroundManager
from core.gesture import GestureDetector
from core.gesture_controller import GestureController
from core.segmentation import PersonSegmenter
from effects.engine import EffectsEngine
from output.virtual_camera import VirtualCamera


def main():
    camera = Camera()
    background = BackgroundManager()
    detector = GestureDetector()
    controller = GestureController()
    segmenter = PersonSegmenter()
    effects = EffectsEngine()
    virtual_camera = VirtualCamera()
    virtual_camera.start()

    print("PhantomCam initialized")
    print("B - Capture background")
    print("V - View background")
    print("R - Force reappearance")
    print("C - Toggle virtual camera")
    print("M - Toggle virtual microphone")
    print("Q - Quit")

    try:
        while True:
            frame = camera.read()

            if frame is None:
                break

            # Update background capture
            if background.update(frame):
                print("Background captured successfully")

            # Detect gestures from original camera feed
            result = detector.detect(frame)
            gesture = detector.classify(result)

            activated = controller.update(gesture)

            mask = None

            # Handle ability activation
            if activated and background.is_ready():

                should_disappear = (
                    activated in ("SHUNPO", "GENJUTSU")
                    and not effects.invisible
                    and not effects.reappear.active
                )

                should_reappear = (
                    activated == "REAPPEAR"
                    and effects.invisible
                    and not effects.reappear.active
                )

                if should_disappear or should_reappear:
                    mask = segmenter.segment(frame)

                    effects.trigger(
                        activated,
                        frame=frame,
                        mask=mask
                    )

                    print(f"Ability activated: {activated}")

            # Live segmentation during reappearance
            if effects.reappear.active and mask is None:
                mask = segmenter.segment(frame)

            # Render active effects
            output = effects.render(
                frame,
                mask,
                background.get_background()
            )
            # Send clean processed feed to virtual camera
            virtual_camera.send(output)

            # Separate preview from clean output
            preview = output.copy()

            # Determine current animation state
            if effects.reappear.active:
                status = "REAPPEARING"
                status_color = (0, 165, 255)

            elif effects.shunpo.active:
                status = "SHUNPO"
                status_color = (255, 200, 0)

            elif effects.genjutsu.active:
                status = "GENJUTSU"
                status_color = (180, 0, 255)

            elif effects.invisible:
                status = "INVISIBLE"
                status_color = (0, 255, 255)

            else:
                status = "VISIBLE"
                status_color = (0, 255, 0)

            # Display detected gesture
            cv2.putText(
                preview,
                f"Gesture: {gesture}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            # Display current status
            cv2.putText(
                preview,
                f"Status: {status}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                status_color,
                2
            )

            # Display preview window
            cv2.imshow("PhantomCam", preview)

            # Keyboard controls
            key = cv2.waitKey(1) & 0xFF

            if key == ord("b"):
                effects.reset()
                effects.audio.stop_all()
                background.start_capture()
                print("Capturing background...")

            elif key == ord("v"):
                if background.is_ready():
                    cv2.imshow(
                        "Captured Background",
                        background.get_background()
                    )

            elif key == ord("r"):
                effects.reset()
                effects.audio.stop_all()
                print("Effects reset")

            elif key == ord("c"):
                if virtual_camera.enabled:
                    virtual_camera.stop()
                else:
                    virtual_camera.start()

            elif key == ord("m"):
                if effects.mixer.enabled:
                    effects.mixer.stop()
                else:
                    effects.mixer.start()

            elif key == ord("q"):
                break

    finally:
        effects.close()
        camera.release()
        detector.close()
        segmenter.close()
        virtual_camera.stop()
        cv2.destroyAllWindows()

        print("PhantomCam closed")


if __name__ == "__main__":
    main()