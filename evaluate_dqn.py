
import os
import csv
import numpy as np
import torch

from agents.dqn_agent import DQNAgent
from environment.rl_environment import RobotNavigationEnv


# ============================================================
# EVALUATION CONFIGURATION
# ============================================================

EPISODES = 30
MAX_STEPS = 1500

STATE_DIM = 21
ACTION_DIM = 9
BATCH_SIZE = 64

CHECKPOINT_PATH = (
    "checkpoints/dqn_path_v2_21d/dqn_best.pth"
)

CSV_PATH = (
    "results/dqn_path_v2_21d_evaluation.csv"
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
        "path_distance"
    ):
        if key in info and info[key] is not None:
            return float(info[key])

    return None


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("\n============================================")
    print(" DQN GREEDY EVALUATION")
    print("============================================")

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}\n"
            "Train the 21D DQN model first."
        )

    os.makedirs("results", exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Episodes: {EPISODES}")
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
        CHECKPOINT_PATH,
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

        for episode in range(1, EPISODES + 1):

            reset_result = env.reset()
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
                f"Episode {episode:02d}/{EPISODES} | "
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
        CSV_PATH,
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
        total_successes / EPISODES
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

    print(f"Total episodes: {EPISODES}")
    print(f"Successful episodes: {total_successes}")
    print(f"Failed episodes: {EPISODES - total_successes}")
    print(f"Success rate: {success_rate:.2f}%")
    print(f"Average steps: {average_steps:.2f}")
    print(f"Average collisions: {average_collisions:.2f}")
    print(f"Total collisions: {total_collisions}")

    print("--------------------------------------------")
    print(f"Results saved to: {CSV_PATH}")
    print("Evaluation completed.")
    print("============================================")


if __name__ == "__main__":
    main()
