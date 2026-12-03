
import os
import random
import csv

import numpy as np
import torch

from environment.rl_environment import RobotNavigationEnv
from agents.td3_agent import TD3Agent


# --------------------------------------------------
# TRAINING CONFIGURATION
# --------------------------------------------------

EPISODES = 300
MAX_STEPS = 1500

WARMUP_STEPS = 1000
SAVE_INTERVAL = 25

STATE_DIM = 21
ACTION_DIM = 2
BATCH_SIZE = 64

SEED = 42

# Separate experiment for the 21-dimensional state.
# Previous 24-dimensional experiment remains untouched.
CHECKPOINT_DIR = "checkpoints/td3_path_v2_21d"

RESULTS_DIR = "results"

CSV_FILE = os.path.join(
    RESULTS_DIR,
    "td3_path_v2_21d.csv"
)


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# --------------------------------------------------
# DIRECTORY SETUP
# --------------------------------------------------

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# --------------------------------------------------
# ENVIRONMENT AND AGENT
# --------------------------------------------------

env = RobotNavigationEnv(render_mode=False)

agent = TD3Agent(
    state_dim=STATE_DIM,
    action_dim=ACTION_DIM,
    batch_size=BATCH_SIZE
)


# --------------------------------------------------
# VERIFY ENVIRONMENT STATE DIMENSION
# --------------------------------------------------

try:

    test_state, test_info = env.reset()

    if test_state.shape != (STATE_DIM,):
        raise ValueError(
            f"Environment state dimension mismatch. "
            f"Expected {STATE_DIM}, received {test_state.shape}"
        )

    print("\nEnvironment verification successful.")
    print(f"State dimension: {len(test_state)}")
    print(f"Action dimension: {ACTION_DIM}")

except Exception:
    env.close()
    raise


# --------------------------------------------------
# TRAINING VARIABLES
# --------------------------------------------------

total_steps = 0

best_reward = float("-inf")
best_performance = None

training_records = []


# --------------------------------------------------
# TRAINING LOOP
# --------------------------------------------------

print("\nStarting TD3 Training - Obstacle-Aware Path Reward")
print("---------------------------------------------------")
print(f"Experiment: TD3 Path V2 - 21D State")
print(f"Episodes: {EPISODES}")
print(f"Maximum Steps: {MAX_STEPS}")
print(f"Warmup Steps: {WARMUP_STEPS}")
print(f"Checkpoint Directory: {CHECKPOINT_DIR}")


try:

    for episode in range(1, EPISODES + 1):

        state, info = env.reset()

        if state.shape != (STATE_DIM,):
            raise ValueError(
                f"Invalid state shape: {state.shape}"
            )

        episode_reward = 0.0
        episode_collisions = 0

        critic1_losses = []
        critic2_losses = []
        actor_losses = []

        goal_reached = False
        terminated = False
        truncated = False

        final_distance = info["distance_to_goal"]

        final_path_distance = info.get(
            "path_distance_to_goal",
            float("inf")
        )

        # ------------------------------------------
        # EPISODE STEPS
        # ------------------------------------------

        for step in range(1, MAX_STEPS + 1):

            # Random exploration during warmup.
            if total_steps < WARMUP_STEPS:

                action = np.random.uniform(
                    -1.0,
                    1.0,
                    size=ACTION_DIM
                ).astype(np.float32)

            else:

                action = agent.select_action(
                    state,
                    explore=True
                )

            # Execute action.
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

            # Store only true terminal status.
            done_for_buffer = terminated

            # Episode ends on either condition.
            episode_finished = terminated or truncated

            # Store experience.
            agent.remember(
                state,
                action,
                reward,
                next_state,
                done_for_buffer
            )

            # --------------------------------------
            # TRAIN AGENT
            # --------------------------------------

            if total_steps >= WARMUP_STEPS:

                losses = agent.train_step()

                if losses is not None:

                    critic1_losses.append(
                        losses["critic1_loss"]
                    )

                    critic2_losses.append(
                        losses["critic2_loss"]
                    )

                    if losses["actor_loss"] is not None:

                        actor_losses.append(
                            losses["actor_loss"]
                        )

            # --------------------------------------
            # UPDATE EPISODE INFORMATION
            # --------------------------------------

            state = next_state

            episode_reward += float(reward)
            total_steps += 1

            if info["collision"]:
                episode_collisions += 1

            final_distance = info["distance_to_goal"]

            final_path_distance = info.get(
                "path_distance_to_goal",
                final_path_distance
            )

            if info["goal_reached"]:
                goal_reached = True

            if episode_finished:
                break

        # ------------------------------------------
        # EPISODE STATISTICS
        # ------------------------------------------

        average_critic1_loss = (
            float(np.mean(critic1_losses))
            if critic1_losses else 0.0
        )

        average_critic2_loss = (
            float(np.mean(critic2_losses))
            if critic2_losses else 0.0
        )

        average_actor_loss = (
            float(np.mean(actor_losses))
            if actor_losses else 0.0
        )

        record = {
            "episode": episode,
            "reward": episode_reward,
            "steps": step,
            "collisions": episode_collisions,
            "goal_reached": goal_reached,
            "final_distance": final_distance,
            "final_path_distance": final_path_distance,
            "terminated": terminated,
            "truncated": truncated,
            "critic1_loss": average_critic1_loss,
            "critic2_loss": average_critic2_loss,
            "actor_loss": average_actor_loss,
            "total_steps": total_steps
        }

        training_records.append(record)

        # ------------------------------------------
        # PRINT RESULTS
        # ------------------------------------------

        print(
            f"Episode {episode}/{EPISODES} | "
            f"Reward: {episode_reward:.2f} | "
            f"Steps: {step} | "
            f"Collisions: {episode_collisions} | "
            f"Goal: {goal_reached} | "
            f"Distance: {final_distance:.2f} | "
            f"Path Distance: {final_path_distance:.2f}"
        )

        # ------------------------------------------
        # SAVE BEST CHECKPOINT
        # ------------------------------------------

        current_performance = (
            int(goal_reached),
            -final_path_distance,
            -episode_collisions,
            episode_reward
        )

        if (
            best_performance is None
            or current_performance > best_performance
        ):

            best_performance = current_performance
            best_reward = episode_reward

            agent.save(
                os.path.join(
                    CHECKPOINT_DIR,
                    "td3_best.pth"
                )
            )

            print(
                f"  Best checkpoint updated "
                f"(Goal: {goal_reached}, "
                f"Path Distance: {final_path_distance:.2f}, "
                f"Collisions: {episode_collisions})"
            )

        # ------------------------------------------
        # SAVE PERIODIC CHECKPOINT
        # ------------------------------------------

        if episode % SAVE_INTERVAL == 0:

            agent.save(
                os.path.join(
                    CHECKPOINT_DIR,
                    f"td3_episode_{episode}.pth"
                )
            )

        # ------------------------------------------
        # SAVE LATEST CHECKPOINT
        # ------------------------------------------

        agent.save(
            os.path.join(
                CHECKPOINT_DIR,
                "td3_latest.pth"
            )
        )

        # ------------------------------------------
        # SAVE TRAINING RESULTS
        # ------------------------------------------

        if episode % 10 == 0:

            with open(
                CSV_FILE,
                mode="w",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=training_records[0].keys()
                )

                writer.writeheader()
                writer.writerows(training_records)

    # --------------------------------------------------
    # SAVE FINAL MODEL
    # --------------------------------------------------

    agent.save(
        os.path.join(
            CHECKPOINT_DIR,
            "td3_final.pth"
        )
    )

    # --------------------------------------------------
    # SAVE FINAL TRAINING RESULTS
    # --------------------------------------------------

    if training_records:

        with open(
            CSV_FILE,
            mode="w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=training_records[0].keys()
            )

            writer.writeheader()
            writer.writerows(training_records)

    # --------------------------------------------------
    # TRAINING SUMMARY
    # --------------------------------------------------

    successful_episodes = sum(
        1 for record in training_records
        if record["goal_reached"]
    )

    success_rate = (
        successful_episodes / len(training_records)
    ) * 100

    print("\n========== TD3 TRAINING SUMMARY ==========")

    print(f"Total Episodes: {len(training_records)}")
    print(f"Successful Episodes: {successful_episodes}")
    print(f"Success Rate: {success_rate:.2f}%")
    print(f"Best Episode Reward: {best_reward:.2f}")
    print(f"Total Environment Steps: {total_steps}")

    print(f"Checkpoint Folder: {CHECKPOINT_DIR}")
    print(f"Training Results: {CSV_FILE}")

    print("==========================================")

finally:

    env.close()
