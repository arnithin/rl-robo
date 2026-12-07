
import math
from collections import deque

import numpy as np
import pygame

from config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    BACKGROUND_COLOR,
    WALL_COLOR,
    ROBOT_COLOR,
    GOAL_COLOR,
    TEXT_COLOR,
    ROBOT_RADIUS,
    ROBOT_SPEED,
    ROTATION_SPEED,
    GOAL_RADIUS
)


class _RobotState:

    def __init__(self, x, y):
        self.x = float(x)
        self.y = float(y)
        self.angle = 0.0


class RobotNavigationEnv:

    def __init__(self, render_mode=False):

        self.width = SCREEN_WIDTH
        self.height = SCREEN_HEIGHT

        self.render_mode = render_mode

        self.robot_radius = ROBOT_RADIUS
        self.robot_speed = ROBOT_SPEED

        self.rotation_speed = min(
            abs(float(ROTATION_SPEED)),
            0.15
        )

        self.goal_radius = GOAL_RADIUS
        self.max_episode_steps = 1500

        self.num_rays = 16
        self.lidar_range = 200
        self.lidar_step = 1

        self.stuck_threshold = 40
        self.stuck_steps = 0

        self.start_position = (80, 80)
        self.goal_position = (900, 600)

        self.screen = None
        self.clock = None
        self.font = None
        self.running = True

        if self.render_mode:

            pygame.init()

            self.screen = pygame.display.set_mode(
                (self.width, self.height)
            )

            pygame.display.set_caption(
                "RL Autonomous Robot Navigation"
            )

            self.clock = pygame.time.Clock()

            self.font = pygame.font.Font(
                None,
                24
            )

        # MAZE WALLS

        self.walls = [

            pygame.Rect(0, 0, self.width, 20),

            pygame.Rect(0, 0, 20, self.height),

            pygame.Rect(
                self.width - 20,
                0,
                20,
                self.height
            ),

            pygame.Rect(
                0,
                self.height - 20,
                self.width,
                20
            ),

            pygame.Rect(200, 20, 25, 420),
            pygame.Rect(200, 480, 25, 200),
            pygame.Rect(400, 150, 25, 530),
            pygame.Rect(600, 20, 25, 420),
            pygame.Rect(800, 280, 25, 400),

            pygame.Rect(300, 250, 100, 25),
            pygame.Rect(500, 500, 100, 25),
            pygame.Rect(700, 180, 100, 25)
        ]

        self.base_walls = [wall.copy() for wall in self.walls]

        # Small blocks used to create varied but connected training layouts.
        self.layout_obstacles = [
            pygame.Rect(300, 90, 35, 35),
            pygame.Rect(300, 560, 35, 35),
            pygame.Rect(500, 80, 35, 35),
            pygame.Rect(500, 350, 35, 35),
            pygame.Rect(700, 550, 35, 35),
            pygame.Rect(850, 100, 35, 35),
            pygame.Rect(850, 500, 35, 35),
            pygame.Rect(100, 350, 35, 35)
        ]

        # PATH DISTANCE FIELD

        self.path_grid_size = 5

        self.grid_min_x = 20
        self.grid_min_y = 20

        self.grid_max_x = self.width - 20
        self.grid_max_y = self.height - 20

        self.grid_columns = (
            (self.grid_max_x - self.grid_min_x)
            // self.path_grid_size
        ) + 1

        self.grid_rows = (
            (self.grid_max_y - self.grid_min_y)
            // self.path_grid_size
        ) + 1

        self.path_distance_field = None
        self.max_path_distance = 1.0

        self._build_path_distance_field()

        # ROBOT INITIALIZATION

        self.robot = _RobotState(
            self.start_position[0],
            self.start_position[1]
        )

        self.step_count = 0

        self.previous_distance = (
            self._distance_to_goal()
        )

        self.previous_path_distance = (
            self._get_path_distance(
                self.robot.x,
                self.robot.y
            )
        )

        self.previous_linear_action = 0.0
        self.previous_angular_action = 0.0

    # EUCLIDEAN DISTANCE

    def _distance_to_goal(self):

        dx = self.goal_position[0] - self.robot.x
        dy = self.goal_position[1] - self.robot.y

        return math.sqrt(dx * dx + dy * dy)

    # RELATIVE GOAL ANGLE

    def _relative_goal_angle(self):

        dx = self.goal_position[0] - self.robot.x
        dy = self.goal_position[1] - self.robot.y

        goal_angle = math.atan2(dy, dx)

        relative_angle = (
            goal_angle - self.robot.angle
        )

        return (
            relative_angle + math.pi
        ) % (2 * math.pi) - math.pi

    # COLLISION DETECTION

    def _check_collision(self, x, y):

        for wall in self.walls:

            closest_x = max(
                wall.left,
                min(x, wall.right)
            )

            closest_y = max(
                wall.top,
                min(y, wall.bottom)
            )

            distance_x = x - closest_x
            distance_y = y - closest_y

            distance_squared = (
                distance_x * distance_x
                + distance_y * distance_y
            )

            if distance_squared < (
                self.robot_radius * self.robot_radius
            ):

                return True

        return False

    # BUILD PATH DISTANCE FIELD

    def _build_path_distance_field(
        self,
        validate_start=True,
        verbose=True
    ):

        self.path_distance_field = np.full(
            (
                self.grid_rows,
                self.grid_columns
            ),
            np.inf,
            dtype=np.float32
        )

        goal_column = round(
            (
                self.goal_position[0]
                - self.grid_min_x
            ) / self.path_grid_size
        )

        goal_row = round(
            (
                self.goal_position[1]
                - self.grid_min_y
            ) / self.path_grid_size
        )

        if self._check_collision(
            self.goal_position[0],
            self.goal_position[1]
        ):

            raise ValueError(
                "Goal position is inside an obstacle."
            )

        queue = deque()

        self.path_distance_field[
            goal_row,
            goal_column
        ] = 0.0

        queue.append(
            (goal_row, goal_column)
        )

        directions = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1)
        ]

        while queue:

            current_row, current_column = queue.popleft()

            current_distance = (
                self.path_distance_field[
                    current_row,
                    current_column
                ]
            )

            for row_change, column_change in directions:

                next_row = current_row + row_change
                next_column = current_column + column_change

                if not (
                    0 <= next_row < self.grid_rows
                    and
                    0 <= next_column < self.grid_columns
                ):
                    continue

                if np.isfinite(
                    self.path_distance_field[
                        next_row,
                        next_column
                    ]
                ):
                    continue

                next_x = (
                    self.grid_min_x
                    + next_column * self.path_grid_size
                )

                next_y = (
                    self.grid_min_y
                    + next_row * self.path_grid_size
                )

                if self._check_collision(next_x, next_y):
                    continue

                self.path_distance_field[
                    next_row,
                    next_column
                ] = (
                    current_distance + self.path_grid_size
                )

                queue.append(
                    (next_row, next_column)
                )

        finite_values = self.path_distance_field[
            np.isfinite(self.path_distance_field)
        ]

        if len(finite_values) == 0:
            raise RuntimeError(
                "Path distance field contains no reachable cells."
            )

        self.max_path_distance = max(
            float(np.max(finite_values)),
            1.0
        )

        if validate_start:
            start_distance = self._get_path_distance(
                self.start_position[0],
                self.start_position[1]
            )

            if not np.isfinite(start_distance):
                raise RuntimeError(
                    "No collision-free grid route exists "
                    "between the start and goal."
                )

            if verbose:
                print("Obstacle-aware path field initialized.")
                print(
                    f"Estimated start-to-goal path distance: "
                    f"{start_distance:.2f}"
                )

    def _randomize_task(
        self,
        seed,
        randomize_layout=True,
        max_layout_obstacles=4
    ):
        """Choose a reachable start/goal pair and optional obstacle layout."""

        rng = np.random.default_rng(seed)
        goal_candidates = [
            (x, y)
            for x in range(60, self.width - 40, 20)
            for y in range(60, self.height - 40, 20)
        ]

        for _ in range(30):
            self.walls = [wall.copy() for wall in self.base_walls]

            obstacle_limit = min(
                max(int(max_layout_obstacles), 0),
                len(self.layout_obstacles)
            )

            if randomize_layout and obstacle_limit > 0:
                obstacle_count = int(
                    rng.integers(1, obstacle_limit + 1)
                )
                obstacle_indices = rng.choice(
                    len(self.layout_obstacles),
                    size=obstacle_count,
                    replace=False
                )
                self.walls.extend(
                    self.layout_obstacles[int(index)].copy()
                    for index in obstacle_indices
                )

            valid_goals = [
                point
                for point in goal_candidates
                if not self._check_collision(*point)
            ]

            if not valid_goals:
                continue

            goal_index = int(rng.integers(len(valid_goals)))
            self.goal_position = valid_goals[goal_index]

            self._build_path_distance_field(
                validate_start=False,
                verbose=False
            )

            rows, columns = np.where(
                np.isfinite(self.path_distance_field)
                & (self.path_distance_field >= 250.0)
            )

            if len(rows) == 0:
                continue

            start_index = int(rng.integers(len(rows)))
            row = int(rows[start_index])
            column = int(columns[start_index])
            self.start_position = (
                self.grid_min_x + column * self.path_grid_size,
                self.grid_min_y + row * self.path_grid_size
            )

            if not self._check_collision(*self.start_position):
                return

        raise RuntimeError(
            "Could not sample a reachable random navigation task."
        )

    # GRID COORDINATES

    def _get_grid_coordinates(self, x, y):

        column = round(
            (x - self.grid_min_x)
            / self.path_grid_size
        )

        row = round(
            (y - self.grid_min_y)
            / self.path_grid_size
        )

        column = int(
            np.clip(
                column,
                0,
                self.grid_columns - 1
            )
        )

        row = int(
            np.clip(
                row,
                0,
                self.grid_rows - 1
            )
        )

        return row, column

    # GET PATH DISTANCE

    def _get_path_distance(self, x, y):

        row, column = self._get_grid_coordinates(x, y)

        return float(
            self.path_distance_field[row, column]
        )

    # OBSTACLE-AWARE PATH DIRECTION

    def _get_path_direction_angle(self):

        row, column = self._get_grid_coordinates(
            self.robot.x,
            self.robot.y
        )

        current_distance = (
            self.path_distance_field[row, column]
        )

        best_candidate = None
        best_distance = float("inf")
        best_goal_distance = float("inf")

        directions = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1)
        ]

        if np.isfinite(current_distance):

            for row_change, column_change in directions:

                next_row = row + row_change
                next_column = column + column_change

                if not (
                    0 <= next_row < self.grid_rows
                    and
                    0 <= next_column < self.grid_columns
                ):
                    continue

                candidate_distance = float(
                    self.path_distance_field[
                        next_row,
                        next_column
                    ]
                )

                if not np.isfinite(candidate_distance):
                    continue

                if candidate_distance >= current_distance:
                    continue

                candidate_x = (
                    self.grid_min_x
                    + next_column * self.path_grid_size
                )

                candidate_y = (
                    self.grid_min_y
                    + next_row * self.path_grid_size
                )

                goal_distance = math.hypot(
                    self.goal_position[0] - candidate_x,
                    self.goal_position[1] - candidate_y
                )

                if (
                    candidate_distance < best_distance
                    or
                    (
                        candidate_distance == best_distance
                        and goal_distance < best_goal_distance
                    )
                ):

                    best_distance = candidate_distance
                    best_goal_distance = goal_distance

                    best_candidate = (
                        candidate_x,
                        candidate_y
                    )

        if best_candidate is not None:

            target_x, target_y = best_candidate

            dx = target_x - self.robot.x
            dy = target_y - self.robot.y

            if math.hypot(dx, dy) > 0.001:
                return math.atan2(dy, dx)

        dx = (
            self.goal_position[0] - self.robot.x
        )

        dy = (
            self.goal_position[1] - self.robot.y
        )

        return math.atan2(dy, dx)

    # LIDAR

    def _cast_ray(self, ray_angle):

        for distance in range(
            0,
            self.lidar_range + 1,
            self.lidar_step
        ):

            ray_x = (
                self.robot.x
                + math.cos(ray_angle) * distance
            )

            ray_y = (
                self.robot.y
                + math.sin(ray_angle) * distance
            )

            for wall in self.walls:

                if wall.collidepoint(
                    int(round(ray_x)),
                    int(round(ray_y))
                ):

                    return max(
                        0,
                        distance - self.robot_radius
                    )

        return float(self.lidar_range)

    def _get_lidar_readings(self):

        readings = []

        for i in range(self.num_rays):

            relative_ray_angle = (
                2 * math.pi * i / self.num_rays
            )

            ray_angle = (
                self.robot.angle
                + relative_ray_angle
            )

            distance = self._cast_ray(ray_angle)

            readings.append(
                distance / self.lidar_range
            )

        return readings

    # 21-DIMENSIONAL STATE

    def _get_state(self):

        lidar_readings = self._get_lidar_readings()

        distance_to_goal = self._distance_to_goal()

        max_distance = math.sqrt(
            self.width ** 2 + self.height ** 2
        )

        normalized_goal_distance = (
            distance_to_goal / max_distance
        )

        relative_goal_angle = self._relative_goal_angle()

        goal_sin = math.sin(relative_goal_angle)
        goal_cos = math.cos(relative_goal_angle)

        state = (
            lidar_readings
            + [
                normalized_goal_distance,
                goal_sin,
                goal_cos,
                self.previous_linear_action,
                self.previous_angular_action
            ]
        )

        state = np.asarray(
            state,
            dtype=np.float32
        )

        if state.shape != (21,):
            raise RuntimeError(
                f"Expected state shape (21,), got {state.shape}"
            )

        return state

    # RESET

    def reset(self, seed=None, options=None):

        options = options or {}

        if options.get("randomize_task", False):
            self._randomize_task(
                seed=seed,
                randomize_layout=options.get(
                    "randomize_layout",
                    True
                ),
                max_layout_obstacles=options.get(
                    "max_layout_obstacles",
                    len(self.layout_obstacles)
                )
            )

        self.robot = _RobotState(
            self.start_position[0],
            self.start_position[1]
        )

        self.step_count = 0
        self.stuck_steps = 0
        self.running = True

        self.previous_linear_action = 0.0
        self.previous_angular_action = 0.0

        self.previous_distance = self._distance_to_goal()

        self.previous_path_distance = (
            self._get_path_distance(
                self.robot.x,
                self.robot.y
            )
        )

        state = self._get_state()

        info = {
            "collision": False,
            "goal_reached": False,
            "distance_to_goal": self.previous_distance,
            "path_distance_to_goal": self.previous_path_distance,
            "start_position": tuple(self.start_position),
            "goal_position": tuple(self.goal_position),
            "layout_obstacle_count": (
                len(self.walls) - len(self.base_walls)
            ),
            "step_count": self.step_count,
            "stuck": False,
            "stuck_steps": self.stuck_steps,
            "robot_x": self.robot.x,
            "robot_y": self.robot.y
        }

        return state, info

    # STEP

    def step(self, action):

        action = np.asarray(
            action,
            dtype=np.float32
        )

        if action.shape != (2,):
            raise ValueError(
                "Action must contain exactly two values: "
                "[linear_action, angular_action]."
            )

        if not np.all(np.isfinite(action)):
            raise ValueError(
                "Action contains invalid numeric values."
            )

        action = np.clip(action, -1.0, 1.0)

        linear_action = float(action[0])
        angular_action = float(action[1])

        self.step_count += 1

        previous_x = self.robot.x
        previous_y = self.robot.y

        self.robot.angle += (
            angular_action * self.rotation_speed
        )

        self.robot.angle %= (2 * math.pi)

        movement = linear_action * self.robot_speed

        movement_x = (
            math.cos(self.robot.angle) * movement
        )

        movement_y = (
            math.sin(self.robot.angle) * movement
        )

        collision = False

        new_x = self.robot.x + movement_x

        if not self._check_collision(
            new_x,
            self.robot.y
        ):

            self.robot.x = new_x

        else:

            collision = True

        new_y = self.robot.y + movement_y

        if not self._check_collision(
            self.robot.x,
            new_y
        ):

            self.robot.y = new_y

        else:

            collision = True

        self.previous_linear_action = linear_action
        self.previous_angular_action = angular_action

        displacement = math.sqrt(
            (self.robot.x - previous_x) ** 2
            + (self.robot.y - previous_y) ** 2
        )

        if displacement < 0.2:
            self.stuck_steps += 1
        else:
            self.stuck_steps = 0

        stuck = (
            self.stuck_steps >= self.stuck_threshold
        )

        current_distance = self._distance_to_goal()

        current_path_distance = (
            self._get_path_distance(
                self.robot.x,
                self.robot.y
            )
        )

        if (
            np.isfinite(current_path_distance)
            and
            np.isfinite(self.previous_path_distance)
        ):

            path_progress = (
                self.previous_path_distance
                - current_path_distance
            )

            reward = (
                2.0 * path_progress
            ) - 0.02

        else:

            path_progress = 0.0
            reward = -0.02

        if collision:
            reward -= 2.5

        goal_reached = (
            current_distance <= self.goal_radius
        )

        terminated = False

        if goal_reached:
            reward += 150.0
            terminated = True

        truncated = (
            self.step_count >= self.max_episode_steps
        )

        self.previous_distance = current_distance

        self.previous_path_distance = (
            current_path_distance
        )

        next_state = self._get_state()

        info = {
            "collision": collision,
            "goal_reached": goal_reached,
            "distance_to_goal": current_distance,
            "path_distance_to_goal": current_path_distance,
            "path_progress": path_progress,
            "step_count": self.step_count,
            "stuck": stuck,
            "stuck_steps": self.stuck_steps,
            "robot_x": self.robot.x,
            "robot_y": self.robot.y
        }

        if self.render_mode:
            self.render()

        return (
            next_state,
            float(reward),
            terminated,
            truncated,
            info
        )

    # RENDER

    def render(self):

        if not self.render_mode:
            return

        if self.screen is None:
            return

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                self.running = False

        self.screen.fill(BACKGROUND_COLOR)

        for wall in self.walls:

            pygame.draw.rect(
                self.screen,
                WALL_COLOR,
                wall
            )

        pygame.draw.circle(
            self.screen,
            GOAL_COLOR,
            self.goal_position,
            self.goal_radius
        )

        for i in range(self.num_rays):

            ray_angle = (
                self.robot.angle
                + 2 * math.pi * i / self.num_rays
            )

            distance = self._cast_ray(ray_angle)

            end_x = (
                self.robot.x
                + math.cos(ray_angle) * distance
            )

            end_y = (
                self.robot.y
                + math.sin(ray_angle) * distance
            )

            pygame.draw.line(
                self.screen,
                (80, 200, 220),
                (
                    int(self.robot.x),
                    int(self.robot.y)
                ),
                (
                    int(end_x),
                    int(end_y)
                ),
                1
            )

        pygame.draw.circle(
            self.screen,
            ROBOT_COLOR,
            (
                int(self.robot.x),
                int(self.robot.y)
            ),
            self.robot_radius
        )

        heading_x = (
            self.robot.x
            + math.cos(self.robot.angle) * self.robot_radius
        )

        heading_y = (
            self.robot.y
            + math.sin(self.robot.angle) * self.robot_radius
        )

        pygame.draw.line(
            self.screen,
            (255, 255, 255),
            (
                int(self.robot.x),
                int(self.robot.y)
            ),
            (
                int(heading_x),
                int(heading_y)
            ),
            3
        )

        distance_text = self.font.render(
            f"Goal Distance: {self._distance_to_goal():.1f}",
            True,
            TEXT_COLOR
        )

        path_text = self.font.render(
            f"Path Distance: {self._get_path_distance(self.robot.x, self.robot.y):.1f}",
            True,
            TEXT_COLOR
        )

        step_text = self.font.render(
            f"Steps: {self.step_count}",
            True,
            TEXT_COLOR
        )

        stuck_text = self.font.render(
            f"Stuck Steps: {self.stuck_steps}",
            True,
            TEXT_COLOR
        )

        self.screen.blit(distance_text, (30, 30))
        self.screen.blit(path_text, (30, 60))
        self.screen.blit(step_text, (30, 90))
        self.screen.blit(stuck_text, (30, 120))

        pygame.display.flip()

        self.clock.tick(60)

    # CLOSE

    def close(self):

        self.running = False

        if self.render_mode:

            pygame.quit()

            self.screen = None
            self.clock = None
            self.font = None
