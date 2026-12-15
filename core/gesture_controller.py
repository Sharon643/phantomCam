import time


class GestureController:
    def __init__(self, hold_duration=0.3, cooldown=2.0):
        self.hold_duration = hold_duration
        self.cooldown = cooldown

        self.current_gesture = "NONE"
        self.gesture_start = 0
        self.last_activation = float("-inf")
        self.activated = False

    def update(self, gesture):
        now = time.monotonic()

        if gesture != self.current_gesture:
            self.current_gesture = gesture
            self.gesture_start = now
            self.activated = False

        if gesture == "NONE":
            return None

        if self.activated:
            return None

        if now - self.last_activation < self.cooldown:
            return None

        if now - self.gesture_start < self.hold_duration:
            return None

        self.last_activation = now
        self.activated = True

        return gesture