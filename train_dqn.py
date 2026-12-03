
import os
import random
import csv

import numpy as np
import torch

from environment.rl_environment import RobotNavigationEnv
from agents.dqn_agent import DQNAgent


# ==================================================
# TRAINING CONFIGURATION
# ==================================================

EPISODES = 300
MAX_STEPS = 1500
SAVE_INTERVAL = 25

STATE_DIM = 21
ACTION_DIM = 9
BATCH_SIZE = 64

LEARNING_RATE = 0.00025
GAMMA = 0.99
EPSILON = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.99
TARGET_UPDATE_FREQUENCY = 2000
REPLAY_CAPACITY = 100000

SEED = 42

# Separate 21-dimensional experiment.
# Existing Episode 52 experiment is preserved.
CHECKPOINT_DIR = "checkpoints/dqn_path_v2_21d"
RESULTS_DIR = "results"

CSV_FILE = os.path.join(
    RESULTS_DIR,
    "dqn_path_v2_21d.csv"
)

LATEST_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR,
    "dqn_latest.pth"
)

BEST_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR,
    "dqn_best.pth"
)


# ==================================================
# REPRODUCIBILITY
# ==================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==================================================
# DIRECTORY SETUP
# ==================================================

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ==================================================
# CSV FUNCTIONS
# ==================================================

FIELDNAMES = [
    "episode",
    "reward",
    "steps",
    "collisions",
    "goal_reached",
    "final_distance",
    "final_path_distance",
    "terminated",
    "truncated",
    "average_loss",
    "epsilon"
]


def parse_bool(value):
    return str(value).strip().lower() in (
        "true", "1", "yes"
    )


def load_training_results():

    records = []

    if not os.path.exists(CSV_FILE):
        return records

    with open(
        CSV_FILE,
        mode="r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            if not row.get("episode"):
                continue

            records.append({
                "episode": int(row["episode"]),
                "reward": float(row["reward"]),
                "steps": int(row["steps"]),
                "collisions": int(row["collisions"]),
                "goal_reached": parse_bool(row["goal_reached"]),
                "final_distance": float(row["final_distance"]),
                "final_path_distance": float(
                    row["final_path_distance"]
                ),
                "terminated": parse_bool(row["terminated"]),
                "truncated": parse_bool(row["truncated"]),
                "average_loss": float(row["average_loss"]),
                "epsilon": float(row["epsilon"])
            })

    records.sort(key=lambda item: item["episode"])
    return records


def save_training_results(records):

    with open(
        CSV_FILE,
        mode="w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES
        )

        writer.writeheader()
        writer.writerows(records)


# ==================================================
# CHECKPOINT PERFORMANCE
# ==================================================

def get_checkpoint_score(
    goal_reached,
    final_path_distance,
    collisions,
    episode_reward
):

    path_score = (
        -float(final_path_distance)
        if np.isfinite(final_path_distance)
        else float("-inf")
    )

    return (
        int(goal_reached),
        path_score,
        -int(collisions),
        float(episode_reward)
    )


def get_best_record(records):

    if not records:
        return None

    return max(
        get_checkpoint_score(
            record["goal_reached"],
            record["final_path_distance"],
            record["collisions"],
            record["reward"]
        )
        for record in records
    )


# ==================================================
# ENVIRONMENT AND AGENT
# ==================================================

env = RobotNavigationEnv(render_mode=False)

agent = DQNAgent(
    state_dim=STATE_DIM,
    action_dim=ACTION_DIM,
    gamma=GAMMA,
    learning_rate=LEARNING_RATE,
    batch_size=BATCH_SIZE,
    epsilon=EPSILON,
    epsilon_min=EPSILON_MIN,
    epsilon_decay=EPSILON_DECAY,
    target_update_frequency=TARGET_UPDATE_FREQUENCY,
    replay_capacity=REPLAY_CAPACITY
)


# ==================================================
# VERIFY ENVIRONMENT DIMENSION
# ==================================================

try:

    test_state, test_info = env.reset()

    if test_state.shape != (STATE_DIM,):
        raise ValueError(
            f"Expected state shape ({STATE_DIM},), "
            f"received {test_state.shape}"
        )

    print("\nEnvironment verification successful.")
    print(f"State dimension: {len(test_state)}")
    print(f"Action dimension: {ACTION_DIM}")

except Exception:
    env.close()
    raise


# ==================================================
# RESTORE OR START EXPERIMENT
# ==================================================

training_records = load_training_results()

if os.path.exists(LATEST_CHECKPOINT):

    print("\nResuming 21D DQN experiment...")

    checkpoint = agent.load(LATEST_CHECKPOINT)

    csv_last_episode = max(
        (record["episode"] for record in training_records),
        default=0
    )

    checkpoint_episode = int(
        checkpoint.get(
            "completed_episode",
            csv_last_episode
        )
    )

    training_records = [
        record for record in training_records
        if record["episode"] <= checkpoint_episode
    ]

    completed_episode = checkpoint_episode

    print("21D checkpoint loaded.")
    print(f"Completed episodes: {completed_episode}")
    print(f"Restored epsilon: {agent.epsilon:.6f}")

else:

    if training_records:
        env.close()
        raise FileNotFoundError(
            "Training CSV exists but latest checkpoint is missing. "
            "Stopping to protect experiment results."
        )

    completed_episode = 0

    print("\nStarting a fresh 21D DQN experiment.")
    print("No previous 24D checkpoint will be loaded.")


print("\nExperiment configuration")
print("------------------------------------------")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Gamma: {GAMMA}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Epsilon decay: {EPSILON_DECAY}")
print(f"Target update frequency: {TARGET_UPDATE_FREQUENCY}")
print(f"Replay capacity: {REPLAY_CAPACITY}")
print(f"State dimension: {STATE_DIM}")
print(f"Action dimension: {ACTION_DIM}")
print(f"Checkpoint directory: {CHECKPOINT_DIR}")
print(f"Results CSV: {CSV_FILE}")


start_episode = completed_episode + 1
best_performance = get_best_record(training_records)

best_reward = max(
    (record["reward"] for record in training_records),
    default=float("-inf")
)

last_completed_episode = completed_episode


# ==================================================
# TRAINING
# ==================================================

try:

    for episode in range(start_episode, EPISODES + 1):

        state, info = env.reset()

        if state.shape != (STATE_DIM,):
            raise ValueError(
                f"Invalid state shape: {state.shape}"
            )

        episode_reward = 0.0
        episode_collisions = 0
        losses = []

        goal_reached = False

        final_distance = info["distance_to_goal"]

        final_path_distance = info.get(
            "path_distance_to_goal",
            float("inf")
        )

        episode_steps = 0
        episode_terminated = False
        episode_truncated = False

        for step in range(1, MAX_STEPS + 1):

            action_index = agent.select_action(state)
            action = agent.action_to_movement(action_index)

            (
                next_state,
                reward,
                terminated,
                truncated,
                info
            ) = env.step(action)

            if next_state.shape != (STATE_DIM,):
                raise ValueError(
                    f"Invalid next-state shape: {next_state.shape}"
                )

            # Preserve existing terminal handling.
            done_for_buffer = terminated

            agent.remember(
                state,
                action_index,
                reward,
                next_state,
                done_for_buffer
            )

            loss = agent.train_step()

            if loss is not None:
                losses.append(loss)

            state = next_state
            episode_reward += float(reward)

            if info["collision"]:
                episode_collisions += 1

            final_distance = info["distance_to_goal"]

            final_path_distance = info.get(
                "path_distance_to_goal",
                final_path_distance
            )

            if info["goal_reached"]:
                goal_reached = True

            episode_steps = step
            episode_terminated = terminated
            episode_truncated = truncated

            if terminated or truncated:
                break

        agent.end_episode()

        average_loss = (
            float(np.mean(losses))
            if losses else 0.0
        )

        record = {
            "episode": episode,
            "reward": episode_reward,
            "steps": episode_steps,
            "collisions": episode_collisions,
            "goal_reached": goal_reached,
            "final_distance": final_distance,
            "final_path_distance": final_path_distance,
            "terminated": episode_terminated,
            "truncated": episode_truncated,
            "average_loss": average_loss,
            "epsilon": agent.epsilon
        }

        training_records.append(record)
        last_completed_episode = episode

        print(
            f"Episode {episode}/{EPISODES} | "
            f"Reward: {episode_reward:.2f} | "
            f"Steps: {episode_steps} | "
            f"Collisions: {episode_collisions} | "
            f"Goal: {goal_reached} | "
            f"Distance: {final_distance:.2f} | "
            f"Path Distance: {final_path_distance:.2f} | "
            f"Loss: {average_loss:.4f} | "
            f"Epsilon: {agent.epsilon:.4f}"
        )

        # ------------------------------------------
        # SAVE BEST CHECKPOINT
        # ------------------------------------------

        current_performance = get_checkpoint_score(
            goal_reached,
            final_path_distance,
            episode_collisions,
            episode_reward
        )

        if (
            best_performance is None
            or current_performance > best_performance
        ):

            best_performance = current_performance
            best_reward = episode_reward

            agent.save(
                BEST_CHECKPOINT,
                extra_data={
                    "completed_episode": episode
                }
            )

            print("Best checkpoint updated.")

        # ------------------------------------------
        # SAVE PERIODIC CHECKPOINT
        # ------------------------------------------

        if episode % SAVE_INTERVAL == 0:

            periodic_path = os.path.join(
                CHECKPOINT_DIR,
                f"dqn_episode_{episode}.pth"
            )

            agent.save(
                periodic_path,
                extra_data={
                    "completed_episode": episode
                }
            )

        # ------------------------------------------
        # SAVE LATEST CHECKPOINT
        # ------------------------------------------

        agent.save(
            LATEST_CHECKPOINT,
            extra_data={
                "completed_episode": episode
            }
        )

        # ------------------------------------------
        # SAVE RESULTS
        # ------------------------------------------

        save_training_results(training_records)

        print("Checkpoint and results saved.")


finally:

    save_training_results(training_records)

    if last_completed_episode > 0:

        agent.save(
            os.path.join(
                CHECKPOINT_DIR,
                "dqn_final.pth"
            ),
            extra_data={
                "completed_episode": last_completed_episode
            }
        )

    env.close()


# ==================================================
# TRAINING SUMMARY
# ==================================================

successful_episodes = sum(
    record["goal_reached"]
    for record in training_records
)

total_episodes = len(training_records)

success_rate = (
    successful_episodes / total_episodes * 100
    if total_episodes else 0.0
)

print("\nDQN experiment finished.")
print("------------------------------------------")
print(f"Total recorded episodes: {total_episodes}")
print(f"Last completed episode: {last_completed_episode}")
print(f"Successful episodes: {successful_episodes}")
print(f"Training success rate: {success_rate:.2f}%")
print(f"Best episode reward: {best_reward:.2f}")
print(f"Final epsilon: {agent.epsilon:.4f}")
print(f"Checkpoint directory: {CHECKPOINT_DIR}")
print(f"Results CSV: {CSV_FILE}")

if last_completed_episode >= EPISODES:
    print("All requested episodes completed.")
else:
    print("Training stopped before reaching the target episode.")
