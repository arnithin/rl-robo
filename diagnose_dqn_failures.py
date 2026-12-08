"""Replay failed evaluation routes and log DQN actions and movement."""

import argparse
import csv
import json
import os
from collections import Counter

import numpy as np
import torch

from agents.dqn_agent import DQNAgent
from environment.rl_environment import RobotNavigationEnv


STATE_DIM = 21
ACTION_DIM = 9
BATCH_SIZE = 64
DEFAULT_CHECKPOINT = (
    "checkpoints/dqn_path_v5_curriculum/dqn_best.pth"
)
DEFAULT_EVALUATION = (
    "results/dqn_path_v5_curriculum_evaluation.csv"
)
DEFAULT_STEP_OUTPUT = (
    "results/dqn_path_v5_curriculum_failure_q_steps.csv"
)
DEFAULT_SUMMARY_OUTPUT = (
    "results/dqn_path_v5_curriculum_failure_q_summary.csv"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Replay failed routes from an evaluation CSV and record "
            "the DQN's actions, progress, collisions, and stuck steps."
        )
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help="DQN checkpoint to replay."
    )
    parser.add_argument(
        "--evaluation-csv",
        default=DEFAULT_EVALUATION,
        help="Evaluation CSV whose route seeds/layouts should be replayed."
    )
    parser.add_argument(
        "--routes",
        default=None,
        help=(
            "Comma-separated failed episode numbers. By default, replay "
            "a near miss, the highest-collision failure, and a hard-route "
            "failure from the evaluation CSV."
        )
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=900000,
        help="Base seed used by the original evaluation."
    )
    parser.add_argument(
        "--steps-output",
        default=DEFAULT_STEP_OUTPUT,
        help="CSV path for detailed per-step diagnostics."
    )
    parser.add_argument(
        "--summary-output",
        default=DEFAULT_SUMMARY_OUTPUT,
        help="CSV path for one summary row per replayed route."
    )
    return parser.parse_args()


def read_evaluation(path):
    with open(path, newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def choose_routes(rows, requested_routes):
    failed = [
        row for row in rows
        if row.get("goal_reached", "").strip().lower() != "true"
    ]

    if requested_routes:
        requested = [
            int(value.strip())
            for value in requested_routes.split(",")
            if value.strip()
        ]
        by_episode = {int(row["episode"]): row for row in rows}
        missing = [episode for episode in requested if episode not in by_episode]
        if missing:
            raise ValueError(
                f"Episode(s) not present in evaluation CSV: {missing}"
            )
        successes = [
            episode for episode in requested
            if by_episode[episode].get("goal_reached", "")
            .strip().lower() == "true"
        ]
        if successes:
            raise ValueError(
                f"Requested episode(s) already succeeded: {successes}"
            )
        return [by_episode[episode] for episode in requested]

    if not failed:
        raise ValueError("The evaluation CSV contains no failed routes.")

    selected = []

    def add_best(candidates, key):
        for row in sorted(candidates, key=key):
            if row not in selected:
                selected.append(row)
                return

    # A near miss can reveal whether the robot approaches but fails to stop
    # inside the goal radius.
    add_best(failed, lambda row: float(row["final_distance"]))

    # A high-collision route helps reveal repeated wall contact or bad turns.
    add_best(
        failed,
        lambda row: -int(row["collisions"])
    )

    # A route from the highest difficulty cap shows how obstacle layouts
    # affect the policy, including when collision count is low.
    hardest_cap = max(
        int(row.get("difficulty_obstacle_cap", 0))
        for row in failed
    )
    hardest = [
        row for row in failed
        if int(row.get("difficulty_obstacle_cap", 0)) == hardest_cap
    ]
    add_best(hardest, lambda row: float(row["final_distance"]))

    return selected


def verify_recreated_route(env, source_row, route_episode):
    expected_start = (
        float(source_row["start_x"]),
        float(source_row["start_y"])
    )
    expected_goal = (
        float(source_row["goal_x"]),
        float(source_row["goal_y"])
    )
    actual_start = tuple(float(value) for value in env.start_position)
    actual_goal = tuple(float(value) for value in env.goal_position)
    expected_obstacles = int(source_row["layout_obstacle_count"])
    actual_obstacles = len(env.walls) - len(env.base_walls)

    if (
        actual_start != expected_start
        or actual_goal != expected_goal
        or actual_obstacles != expected_obstacles
    ):
        raise RuntimeError(
            f"Route {route_episode} could not be recreated exactly. "
            f"Expected start/goal/extra-obstacles {expected_start}/"
            f"{expected_goal}/{expected_obstacles}; got "
            f"{actual_start}/{actual_goal}/{actual_obstacles}. "
            "Check that --seed and the code version match the original run."
        )


def main():
    args = parse_args()

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not os.path.isfile(args.evaluation_csv):
        raise FileNotFoundError(
            f"Evaluation CSV not found: {args.evaluation_csv}"
        )

    evaluation_rows = read_evaluation(args.evaluation_csv)
    selected_routes = choose_routes(evaluation_rows, args.routes)

    for output_path in (args.steps_output, args.summary_output):
        directory = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(directory, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(
        "Routes to replay: "
        + ", ".join(row["episode"] for row in selected_routes)
    )

    agent = DQNAgent(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        batch_size=BATCH_SIZE
    )
    agent.load(args.checkpoint, load_replay=False)
    agent.policy_network.eval()

    env = RobotNavigationEnv()
    step_rows = []
    summary_rows = []

    try:
        for route_row in selected_routes:
            episode = int(route_row["episode"])
            obstacle_cap = int(route_row["difficulty_obstacle_cap"])
            route_seed = args.seed + episode

            state, reset_info = env.reset(
                seed=route_seed,
                options={
                    "randomize_task": True,
                    "randomize_layout": obstacle_cap > 0,
                    "max_layout_obstacles": obstacle_cap
                }
            )
            verify_recreated_route(env, route_row, episode)

            state = np.asarray(state, dtype=np.float32)
            initial_distance = float(reset_info["distance_to_goal"])
            initial_path_distance = float(
                reset_info["path_distance_to_goal"]
            )
            action_counts = Counter()
            collisions = 0
            stuck_flagged_steps = 0
            zero_displacement_steps = 0
            longest_action_streak = 0
            current_action_streak = 0
            previous_action = None
            previous_x = float(reset_info["robot_x"])
            previous_y = float(reset_info["robot_y"])
            terminated = False
            truncated = False
            info = reset_info
            episode_reward = 0.0
            steps_for_route = []

            while not (terminated or truncated):
                state_tensor = torch.as_tensor(
                    state,
                    dtype=torch.float32,
                    device=next(agent.policy_network.parameters()).device
                ).unsqueeze(0)
                with torch.inference_mode():
                    q_values = (
                        agent.policy_network(state_tensor)
                        .squeeze(0)
                        .cpu()
                        .numpy()
                    )
                action_index = int(np.argmax(q_values))
                sorted_q_values = np.sort(q_values)
                q_gap = float(
                    sorted_q_values[-1] - sorted_q_values[-2]
                )
                action = agent.action_to_movement(action_index)
                next_state, reward, terminated, truncated, info = env.step(
                    action
                )
                state = np.asarray(next_state, dtype=np.float32)

                x = float(info["robot_x"])
                y = float(info["robot_y"])
                displacement = float(
                    np.hypot(x - previous_x, y - previous_y)
                )
                collision = bool(info.get("collision", False))
                collisions += int(collision)
                stuck_flagged_steps += int(bool(info.get("stuck", False)))
                zero_displacement_steps += int(displacement < 0.2)
                action_counts[action_index] += 1

                if action_index == previous_action:
                    current_action_streak += 1
                else:
                    previous_action = action_index
                    current_action_streak = 1
                longest_action_streak = max(
                    longest_action_streak,
                    current_action_streak
                )

                row = {
                    "episode": episode,
                    "route_seed": route_seed,
                    "difficulty_obstacle_cap": obstacle_cap,
                    "layout_obstacle_count": (
                        len(env.walls) - len(env.base_walls)
                    ),
                    "step": int(info.get("step_count", len(steps_for_route) + 1)),
                    "action_index": action_index,
                    "chosen_action_q": float(q_values[action_index]),
                    "best_vs_second_q_gap": q_gap,
                    "action_linear": float(action[0]),
                    "action_angular": float(action[1]),
                    "robot_x": x,
                    "robot_y": y,
                    "distance_to_goal": float(
                        info["distance_to_goal"]
                    ),
                    "path_distance_to_goal": float(
                        info["path_distance_to_goal"]
                    ),
                    "path_progress": float(info.get("path_progress", 0.0)),
                    "reward": float(reward),
                    "collision": collision,
                    "collision_count_total": collisions,
                    "displacement": displacement,
                    "stuck": bool(info.get("stuck", False)),
                    "stuck_steps": int(info.get("stuck_steps", 0)),
                    "same_action_streak": current_action_streak
                }
                row.update({
                    f"q_value_action_{index}": float(value)
                    for index, value in enumerate(q_values)
                })
                step_rows.append(row)
                steps_for_route.append(row)

                episode_reward += float(reward)
                previous_x, previous_y = x, y

                if terminated or truncated:
                    break

            final_distance = float(info["distance_to_goal"])
            final_path_distance = float(
                info["path_distance_to_goal"]
            )
            success = bool(info.get("goal_reached", False))
            final_steps = len(steps_for_route)
            tail = steps_for_route[-100:]
            final_100_path_progress = (
                float(tail[0]["path_distance_to_goal"])
                - final_path_distance
                if tail else 0.0
            )

            summary_rows.append({
                "episode": episode,
                "route_seed": route_seed,
                "difficulty_obstacle_cap": obstacle_cap,
                "layout_obstacle_count": (
                    len(env.walls) - len(env.base_walls)
                ),
                "start_x": env.start_position[0],
                "start_y": env.start_position[1],
                "goal_x": env.goal_position[0],
                "goal_y": env.goal_position[1],
                "initial_distance": initial_distance,
                "initial_path_distance": initial_path_distance,
                "steps": final_steps,
                "goal_reached": success,
                "terminated": terminated,
                "truncated": truncated,
                "total_reward": episode_reward,
                "collisions": collisions,
                "zero_displacement_steps": zero_displacement_steps,
                "stuck_flagged_steps": stuck_flagged_steps,
                "longest_same_action_streak": longest_action_streak,
                "final_distance": final_distance,
                "final_path_distance": final_path_distance,
                "path_progress_last_100_steps": final_100_path_progress,
                "action_counts": json.dumps(dict(sorted(action_counts.items())))
            })

            print(
                f"Route {episode}: success={success}, steps={final_steps}, "
                f"collisions={collisions}, zero-move={zero_displacement_steps}, "
                f"final distance={final_distance:.1f}, "
                f"final path distance={final_path_distance:.1f}"
            )

    finally:
        if hasattr(env, "close"):
            env.close()

    if step_rows:
        with open(
            args.steps_output,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(step_rows[0]))
            writer.writeheader()
            writer.writerows(step_rows)

    if summary_rows:
        with open(
            args.summary_output,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)

    print(f"Step diagnostics saved to: {args.steps_output}")
    print(f"Route summaries saved to: {args.summary_output}")


if __name__ == "__main__":
    main()
