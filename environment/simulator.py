
import pygame
import math

from config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    BACKGROUND_COLOR,
    WALL_COLOR,
    GOAL_COLOR,
    TEXT_COLOR,
    GOAL_RADIUS
)

from robot.robot import Robot
from robot.lidar import LiDAR


class Simulator:

    def __init__(self):

        pygame.init()

        self.screen = pygame.display.set_mode(
            (SCREEN_WIDTH, SCREEN_HEIGHT)
        )

        pygame.display.set_caption(
            "Autonomous Robot Navigation Simulator"
        )

        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 18)

        self.robot = Robot(80, 80)

        self.goal = (900, 600)

        self.walls = self.create_maze()

        # Initialize virtual LiDAR
        self.lidar = LiDAR(
            number_of_rays=8,
            max_range=200,
            step=2
        )

        self.running = True
        self.reached_goal = False

    def create_maze(self):

        walls = []

        # Outer boundaries
        walls.append(pygame.Rect(0, 0, SCREEN_WIDTH, 20))
        walls.append(pygame.Rect(0, 0, 20, SCREEN_HEIGHT))
        walls.append(pygame.Rect(
            0, SCREEN_HEIGHT - 20,
            SCREEN_WIDTH, 20
        ))
        walls.append(pygame.Rect(
            SCREEN_WIDTH - 20, 0,
            20, SCREEN_HEIGHT
        ))

        # Internal obstacles
        walls.append(pygame.Rect(200, 20, 25, 420))
        walls.append(pygame.Rect(200, 480, 25, 200))

        walls.append(pygame.Rect(400, 150, 25, 530))
        walls.append(pygame.Rect(600, 20, 25, 420))
        walls.append(pygame.Rect(800, 280, 25, 400))

        walls.append(pygame.Rect(300, 250, 100, 25))
        walls.append(pygame.Rect(500, 500, 100, 25))
        walls.append(pygame.Rect(700, 180, 100, 25))

        return walls

    def handle_input(self):

        keys = pygame.key.get_pressed()

        forward = 0
        turn = 0

        if keys[pygame.K_UP] or keys[pygame.K_w]:
            forward = 1

        if keys[pygame.K_DOWN] or keys[pygame.K_s]:
            forward = -1

        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            turn = -1

        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            turn = 1

        self.robot.move(
            forward,
            turn,
            self.walls
        )

    def check_goal(self):

        distance = math.dist(
            self.robot.get_position(),
            self.goal
        )

        if distance < GOAL_RADIUS + self.robot.radius:
            self.reached_goal = True

    def draw_text(self, text, position):

        rendered = self.font.render(
            text,
            True,
            TEXT_COLOR
        )

        self.screen.blit(rendered, position)

    def draw(self):

        self.screen.fill(BACKGROUND_COLOR)

        # Draw walls
        for wall in self.walls:
            pygame.draw.rect(
                self.screen,
                WALL_COLOR,
                wall
            )

        # Draw goal
        pygame.draw.circle(
            self.screen,
            GOAL_COLOR,
            self.goal,
            GOAL_RADIUS
        )

        # Draw LiDAR rays
        self.lidar.draw(
            self.screen,
            self.robot
        )

        # Draw robot
        self.robot.draw(self.screen)

        # Status information
        status = (
            "GOAL REACHED!"
            if self.reached_goal
            else "NAVIGATING"
        )

        self.draw_text(status, (30, 25))

        self.draw_text(
            "W/S: Move | A/D: Rotate | ESC: Exit",
            (30, 50)
        )

        # Display LiDAR measurements
        self.draw_text(
            "LiDAR readings:",
            (30, 85)
        )

        for i, distance in enumerate(self.lidar.readings):

            self.draw_text(
                f"Ray {i + 1}: {distance:.0f} px",
                (30, 110 + i * 22)
            )

        pygame.display.flip()

    def run(self):

        while self.running:

            for event in pygame.event.get():

                if event.type == pygame.QUIT:
                    self.running = False

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.running = False

            if not self.reached_goal:

                self.handle_input()
                self.check_goal()

            # Update LiDAR measurements
            self.lidar.scan(
                self.robot,
                self.walls
            )

            self.draw()

            self.clock.tick(60)

        pygame.quit()
