import math
import random


class CrowParticle:
    def __init__(self, x, y):
        self.x = float(x)
        self.y = float(y)

        self.direction = random.choice([-1, 1])

        # Simulated depth
        self.depth = random.uniform(0.5, 1.5)
        self.depth_velocity = random.uniform(-0.3, 0.8)

        # Flight movement
        self.vx = random.uniform(150, 450) * self.direction
        self.vy = random.uniform(-300, -60)

        self.base_size = random.uniform(45, 100)

        # Wing animation
        self.flap_speed = random.uniform(2.0, 3.5)
        self.phase = random.uniform(0, 2)

        # Flight variation
        self.wave_speed = random.uniform(3, 6)
        self.wave_amplitude = random.uniform(10, 30)

        self.age = 0
        self.delay = random.uniform(0, 0.5)

    def update(self, dt):
        previous_age = self.age
        self.age += dt

        if self.age < self.delay:
            return

        dt = self.age - max(previous_age, self.delay)

        flight_age = self.age - self.delay

        self.depth += self.depth_velocity * dt
        self.depth = max(0.2, min(self.depth, 3.0))

        self.x += self.vx * self.depth * dt

        wave = math.sin(
            flight_age * self.wave_speed + self.phase
        ) * self.wave_amplitude

        self.y += (self.vy + wave) * self.depth * dt

        self.vy -= 20 * dt

    def draw(self, frame, sprite):
        if self.age < self.delay:
            return

        size = self.base_size * self.depth

        opacity = min(
            1.0,
            (self.age - self.delay) * 10
        )

        sprite.draw(
            canvas=frame,
            x=self.x,
            y=self.y,
            size=size,
            age=self.age - self.delay + self.phase,
            direction=self.direction,
            flap_speed=self.flap_speed,
            opacity=opacity
        )