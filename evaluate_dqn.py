
import argparse
import os
import csv
import numpy as np
import torch

from agents.dqn_agent import DQNAgent
from environment.rl_environment import RobotNavigationEnv


# ============================================================
# EVALUATION CONFIGURATION
# ============================================================

# Each episode gets a reproducible, newly sampled route and obstacle layout.
EPISODES = 30
EVALUATION_SEED = 900000
MAX_STEPS = 1500
DIFFICULTY_CAPS = (0, 2, 4)
EPISODES_PER_DIFFICULTY = EPISODES // len(DIFFICULTY_CAPS)

STATE_DIM = 21
ACTION_DIM = 9
BATCH_SIZE = 64

CHECKPOINT_PATH = (
    "checkpoints/dqn_path_v5_curriculum/dqn_best.pth"
)

CSV_PATH = (
    "results/dqn_path_v5_curriculum_evaluation.csv"
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_reset_state(reset_result):
    """Handle both standard and Gymnasium reset formats."""
    if isinstance(reset_result, tuple):
        return reset_result[0]

    return reset_result


def get_final_distance(info):
    """Read final Euclidean distance from environment info."""
    for key in (
        "final_distance",
        "distance_to_goal",
        "goal_distance"
    ):
        if key in info and info[key] is not None:
            return float(info[key])

    return None


def get_final_path_distance(info):
    """Read final obstacle-aware path distance from info."""
    for key in (
        "final_path_distance",
        "path_distance",
        "path_distance_to_goal"
    ):
        if key in info and info[key] is not None:
            return float(info[key])

    return None


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Greedy-evaluate a DQN checkpoint on reproducible "
            "held-out routes."
        )
    )
    parser.add_argument(
        "--checkpoint",
        default=CHECKPOINT_PATH,
        help="Path to dqn_best.pth (default: v5 curriculum checkpoint)."
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=EPISODES,
        help="Number of evaluation routes; defaults to 30."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=EVALUATION_SEED,
        help="Base seed for reproducible route generation."
    )
    parser.add_argument(
        "--output",
        default=CSV_PATH,
        help="Where to write route-level evaluation results."
    )
    return parser.parse_args()


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    args = parse_args()

    if args.episodes <= 0:
        raise ValueError("--episodes must be a positive integer.")

    episodes_per_difficulty = max(
        args.episodes // len(DIFFICULTY_CAPS),
        1
    )

    print("\n============================================")
    print(" DQN GREEDY EVALUATION")
    print("============================================")

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}\n"
            "A training CSV contains metrics, not model weights. "
            "Copy dqn_best.pth onto this computer, then pass its path "
            "with --checkpoint."
        )

    output_directory = os.path.dirname(
        os.path.abspath(args.output)
    )
    os.makedirs(output_directory, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    device_name = (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else "CPU (CUDA unavailable)"
    )
    print(f"Device: {device_name}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Episodes: {args.episodes}")
    print(f"Maximum steps: {MAX_STEPS}")
    print("Exploration: DISABLED")
    print("Training: DISABLED")

    # --------------------------------------------------------
    # LOAD TRAINED DQN
    # --------------------------------------------------------

    agent = DQNAgent(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        batch_size=BATCH_SIZE
    )

    agent.load(
        args.checkpoint,
        load_replay=False
    )

    print("\nDQN checkpoint loaded successfully.")

    # --------------------------------------------------------
    # CREATE ENVIRONMENT
    # --------------------------------------------------------

    env = RobotNavigationEnv()

    results = []

    total_successes = 0
    total_collisions = 0

    try:

        for episode in range(1, args.episodes + 1):

            difficulty_index = min(
                (episode - 1) // episodes_per_difficulty,
                len(DIFFICULTY_CAPS) - 1
            )
            obstacle_cap = DIFFICULTY_CAPS[difficulty_index]

            reset_result = env.reset(
                seed=args.seed + episode,
                options={
                    "randomize_task": True,
                    "randomize_layout": obstacle_cap > 0,
                    "max_layout_obstacles": obstacle_cap
                }
            )
            state = get_reset_state(reset_result)

            state = np.asarray(state, dtype=np.float32)

            if state.shape != (STATE_DIM,):
                raise ValueError(
                    f"Expected state shape ({STATE_DIM},), "
                    f"received {state.shape}"
                )

            episode_reward = 0.0
            episode_steps = 0
            episode_collisions = 0

            terminated = False
            truncated = False

            final_info = {}

            while not (terminated or truncated):

                # Greedy action selection: no exploration.
                action_index = agent.select_action(
                    state,
                    evaluate=True
                )

                action = agent.action_to_movement(
                    action_index
                )

                step_result = env.step(action)

                if len(step_result) == 5:

                    (
                        next_state,
                        reward,
                        terminated,
                        truncated,
                        info
                    ) = step_result

                elif len(step_result) == 4:

                    (
                        next_state,
                        reward,
                        done,
                        info
                    ) = step_result

                    terminated = done
                    truncated = False

                else:
                    raise ValueError(
                        "Unexpected environment step() return format."
                    )

                state = np.asarray(
                    next_state,
                    dtype=np.float32
                )

                if state.shape != (STATE_DIM,):
                    raise ValueError(
                        f"Expected next state shape ({STATE_DIM},), "
                        f"received {state.shape}"
                    )

                episode_reward += float(reward)
                episode_steps += 1

                final_info = info or {}

                if "collisions" in final_info:
                    episode_collisions = int(
                        final_info["collisions"]
                    )

                elif final_info.get("collision", False):
                    episode_collisions += 1

                if episode_steps >= MAX_STEPS:
                    if not terminated:
                        truncated = True

            # ------------------------------------------------
            # EPISODE RESULTS
            # ------------------------------------------------

            goal_reached = bool(
                final_info.get(
                    "goal_reached",
                    terminated and not truncated
                )
            )

            final_distance = get_final_distance(
                final_info
            )

            final_path_distance = get_final_path_distance(
                final_info
            )

            if goal_reached:
                total_successes += 1

            total_collisions += episode_collisions

            result = {
                "episode": episode,
                "start_x": env.start_position[0],
                "start_y": env.start_position[1],
                "goal_x": env.goal_position[0],
                "goal_y": env.goal_position[1],
                "layout_obstacle_count": (
                    len(env.walls) - len(env.base_walls)
                ),
                "difficulty_obstacle_cap": obstacle_cap,
                "reward": episode_reward,
                "steps": episode_steps,
                "collisions": episode_collisions,
                "goal_reached": goal_reached,
                "final_distance": final_distance,
                "final_path_distance": final_path_distance,
                "terminated": terminated,
                "truncated": truncated
            }

            results.append(result)

            print(
                f"Episode {episode:02d}/{args.episodes} | "
                f"Start: {env.start_position} | "
                f"Goal: {env.goal_position} | "
                f"Reward: {episode_reward:.2f} | "
                f"Steps: {episode_steps} | "
                f"Collisions: {episode_collisions} | "
                f"Goal: {goal_reached} | "
                f"Final distance: {final_distance}"
            )

    finally:

        if hasattr(env, "close"):
            env.close()

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    fieldnames = [
        "episode",
        "start_x",
        "start_y",
        "goal_x",
        "goal_y",
        "layout_obstacle_count",
        "difficulty_obstacle_cap",
        "reward",
        "steps",
        "collisions",
        "goal_reached",
        "final_distance",
        "final_path_distance",
        "terminated",
        "truncated"
    ]

    with open(
        args.output,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    success_rate = (
        total_successes / args.episodes
    ) * 100

    average_steps = np.mean([
        row["steps"] for row in results
    ])

    average_collisions = np.mean([
        row["collisions"] for row in results
    ])

    print("\n============================================")
    print(" GREEDY EVALUATION SUMMARY")
    print("============================================")

    print(f"Total episodes: {args.episodes}")
    print(f"Successful episodes: {total_successes}")
    print(f"Failed episodes: {args.episodes - total_successes}")
    print(f"Success rate: {success_rate:.2f}%")
    print(f"Average steps: {average_steps:.2f}")
    print(f"Average collisions: {average_collisions:.2f}")
    print(f"Total collisions: {total_collisions}")

    print("\nSuccess by difficulty")
    for obstacle_cap in DIFFICULTY_CAPS:
        difficulty_rows = [
            row for row in results
            if row["difficulty_obstacle_cap"] == obstacle_cap
        ]
        difficulty_successes = sum(
            row["goal_reached"] for row in difficulty_rows
        )
        difficulty_rate = (
            100.0 * difficulty_successes / len(difficulty_rows)
            if difficulty_rows else 0.0
        )
        print(
            f"Max extra obstacles {obstacle_cap}: "
            f"{difficulty_successes}/{len(difficulty_rows)} "
            f"({difficulty_rate:.1f}%)"
        )

    print("--------------------------------------------")
    print(f"Results saved to: {args.output}")
    print("Evaluation completed.")
    print("============================================")


if __name__ == "__main__":
    main()
