
import math
import pygame

from config import (
    ROBOT_RADIUS,
    ROBOT_COLOR,
    ROBOT_SPEED,
    ROTATION_SPEED
)


class Robot:

    def __init__(self, x, y):
        self.x = float(x)
        self.y = float(y)

        # Robot orientation in degrees
        self.angle = 0.0

        self.radius = ROBOT_RADIUS

    def get_position(self):
        return self.x, self.y

    def get_direction(self):
        angle_rad = math.radians(self.angle)

        dx = math.cos(angle_rad)
        dy = math.sin(angle_rad)

        return dx, dy

    def move(self, forward=0, turn=0, walls=None):

        old_x = self.x
        old_y = self.y

        # Rotate robot
        self.angle += turn * ROTATION_SPEED
        self.angle %= 360

        # Calculate movement
        dx, dy = self.get_direction()

        new_x = self.x + dx * forward * ROBOT_SPEED
        new_y = self.y + dy * forward * ROBOT_SPEED

        # Collision detection
        if walls is None:
            self.x = new_x
            self.y = new_y
        else:
            if not self.check_collision(new_x, self.y, walls):
                self.x = new_x

            if not self.check_collision(self.x, new_y, walls):
                self.y = new_y

        return self.x != old_x or self.y != old_y

    def check_collision(self, x, y, walls):

        robot_rect = pygame.Rect(
            int(x - self.radius),
            int(y - self.radius),
            self.radius * 2,
            self.radius * 2
        )

        for wall in walls:
            if robot_rect.colliderect(wall):
                return True

        return False

    def draw(self, screen):

        pygame.draw.circle(
            screen,
            ROBOT_COLOR,
            (int(self.x), int(self.y)),
            self.radius
        )

        dx, dy = self.get_direction()

        end_x = self.x + dx * 25
        end_y = self.y + dy * 25

        pygame.draw.line(
            screen,
            (255, 255, 255),
            (int(self.x), int(self.y)),
            (int(end_x), int(end_y)),
            3
        )
