
import math
import pygame


class LiDAR:

    def __init__(self, number_of_rays=8, max_range=200, step=2):

        self.number_of_rays = number_of_rays
        self.max_range = max_range
        self.step = step

        self.readings = []

    def scan(self, robot, walls):

        self.readings = []

        for i in range(self.number_of_rays):

            # Calculate ray direction relative to robot orientation
            angle = robot.angle + (i * 360 / self.number_of_rays)
            angle_rad = math.radians(angle)

            dx = math.cos(angle_rad)
            dy = math.sin(angle_rad)

            distance = self.max_range

            # Move along the ray until an obstacle is detected
            for d in range(0, self.max_range + 1, self.step):

                x = robot.x + dx * d
                y = robot.y + dy * d

                hit = False

                for wall in walls:
                    if wall.collidepoint(int(x), int(y)):
                        hit = True
                        break

                if hit:
                    distance = d
                    break

            self.readings.append(distance)

        return self.readings

    def get_normalized_readings(self):

        return [
            distance / self.max_range
            for distance in self.readings
        ]

    def draw(self, screen, robot):

        for i, distance in enumerate(self.readings):

            angle = robot.angle + (
                i * 360 / self.number_of_rays
            )

            angle_rad = math.radians(angle)

            dx = math.cos(angle_rad)
            dy = math.sin(angle_rad)

            end_x = robot.x + dx * distance
            end_y = robot.y + dy * distance

            # Draw sensor ray
            pygame.draw.line(
                screen,
                (255, 210, 40),
                (int(robot.x), int(robot.y)),
                (int(end_x), int(end_y)),
                2
            )

            # Draw detection point
            pygame.draw.circle(
                screen,
                (255, 70, 70),
                (int(end_x), int(end_y)),
                3
            )
