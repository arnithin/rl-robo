
import os
import csv
import numpy as np

from environment.rl_environment import RobotNavigationEnv
from agents.td3_agent import TD3Agent


# --------------------------------------------------
# EVALUATION CONFIGURATION
# --------------------------------------------------

STATE_DIM = 21
ACTION_DIM = 2

CHECKPOINT_PATH = "checkpoints/td3_path_v2_21d/td3_best.pth"

EVALUATION_EPISODES = 30
MAX_STEPS = 1500

RESULTS_PATH = "results/td3_path_v2_21d_evaluation.csv"


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    env = RobotNavigationEnv(render_mode=False)

    agent = TD3Agent(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM
    )

    try:

        print("\n============================================")
        print("       TD3 MODEL EVALUATION")
        print("============================================")

        # --------------------------------------------------
        # LOAD TRAINED MODEL
        # --------------------------------------------------

        print("\nLoading trained TD3 model...")

        if not os.path.exists(CHECKPOINT_PATH):
            raise FileNotFoundError(
                f"Checkpoint not found: {CHECKPOINT_PATH}"
            )

        agent.load(CHECKPOINT_PATH)

        print("Model loaded successfully.")
        print(f"State dimension: {STATE_DIM}")
        print(f"Action dimension: {ACTION_DIM}")
        print(f"Evaluation episodes: {EVALUATION_EPISODES}")
        print("Exploration noise: Disabled")

        # --------------------------------------------------
        # PREPARE RESULTS DIRECTORY
        # --------------------------------------------------

        os.makedirs(
            os.path.dirname(RESULTS_PATH),
            exist_ok=True
        )

        evaluation_results = []
        successful_episodes = 0

        # --------------------------------------------------
        # RUN EVALUATION EPISODES
        # --------------------------------------------------

        for episode in range(1, EVALUATION_EPISODES + 1):

            state, info = env.reset()

            if state.shape != (STATE_DIM,):
                raise ValueError(
                    f"Expected state shape ({STATE_DIM},), "
                    f"but received {state.shape}"
                )

            total_reward = 0.0
            collisions = 0
            goal_reached = False

            final_distance = float("inf")
            final_path_distance = float("inf")

            episode_steps = 0

            for step in range(MAX_STEPS):

                # Deterministic action without exploration noise
                action = agent.select_action(
                    state,
                    explore=False
                )

                (
                    next_state,
                    reward,
                    terminated,
                    truncated,
                    info
                ) = env.step(action)

                state = next_state

                total_reward += float(reward)

                if info.get("collision", False):
                    collisions += 1

                if info.get("goal_reached", False):
                    goal_reached = True

                final_distance = info.get(
                    "distance_to_goal",
                    float("inf")
                )

                final_path_distance = info.get(
                    "path_distance_to_goal",
                    float("inf")
                )

                episode_steps = step + 1

                if terminated or truncated:
                    break

            if goal_reached:
                successful_episodes += 1

            evaluation_results.append({
                "episode": episode,
                "reward": total_reward,
                "steps": episode_steps,
                "collisions": collisions,
                "goal_reached": goal_reached,
                "final_distance": final_distance,
                "final_path_distance": final_path_distance
            })

            print(
                f"Episode {episode:02d}/{EVALUATION_EPISODES} | "
                f"Reward: {total_reward:.2f} | "
                f"Steps: {episode_steps} | "
                f"Collisions: {collisions} | "
                f"Goal: {goal_reached} | "
                f"Final Distance: {final_distance:.2f} | "
                f"Path Distance: {final_path_distance:.2f}"
            )

        # --------------------------------------------------
        # SAVE EVALUATION RESULTS
        # --------------------------------------------------

        fieldnames = [
            "episode",
            "reward",
            "steps",
            "collisions",
            "goal_reached",
            "final_distance",
            "final_path_distance"
        ]

        with open(
            RESULTS_PATH,
            mode="w",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(evaluation_results)

        # --------------------------------------------------
        # CALCULATE SUMMARY
        # --------------------------------------------------

        rewards = [
            result["reward"]
            for result in evaluation_results
        ]

        steps = [
            result["steps"]
            for result in evaluation_results
        ]

        collisions = [
            result["collisions"]
            for result in evaluation_results
        ]

        distances = [
            result["final_distance"]
            for result in evaluation_results
        ]

        path_distances = [
            result["final_path_distance"]
            for result in evaluation_results
        ]

        success_rate = (
            successful_episodes / EVALUATION_EPISODES
        ) * 100

        print("\n========== TD3 EVALUATION SUMMARY ==========")

        print(
            f"Successful Episodes: "
            f"{successful_episodes}/{EVALUATION_EPISODES}"
        )

        print(f"Success Rate: {success_rate:.2f}%")
        print(f"Average Reward: {np.mean(rewards):.2f}")
        print(f"Average Steps: {np.mean(steps):.2f}")
        print(f"Average Collisions: {np.mean(collisions):.2f}")
        print(f"Average Final Distance: {np.mean(distances):.2f}")
        print(f"Average Final Path Distance: {np.mean(path_distances):.2f}")

        print("============================================")

        print(
            f"\nEvaluation results saved to: "
            f"{RESULTS_PATH}"
        )

    finally:
        env.close()


if __name__ == "__main__":
    main()
