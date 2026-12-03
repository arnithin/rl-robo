
import numpy as np
import torch

from environment.rl_environment import RobotNavigationEnv
from agents.td3_agent import TD3Agent
from agents.dqn_agent import DQNAgent


STATE_DIM = 21
TD3_ACTION_DIM = 2
DQN_ACTION_DIM = 9


def main():

    print("\n========== INTEGRATION TEST ==========\n")

    # --------------------------------------
    # 1. Initialize environment
    # --------------------------------------

    print("1. Initializing environment...")

    env = RobotNavigationEnv(
        render_mode=False
    )

    state, info = env.reset()

    assert state.shape == (STATE_DIM,), (
        f"Expected state shape (21,), got {state.shape}"
    )

    print("   PASS: Environment state dimension =", len(state))

    # --------------------------------------
    # 2. Initialize TD3
    # --------------------------------------

    print("\n2. Initializing TD3 agent...")

    td3 = TD3Agent(
        state_dim=STATE_DIM,
        action_dim=TD3_ACTION_DIM,
        batch_size=4
    )

    td3_action = td3.select_action(
        state,
        explore=True
    )

    assert td3_action.shape == (TD3_ACTION_DIM,)
    assert np.all(td3_action >= -1.0)
    assert np.all(td3_action <= 1.0)

    print("   PASS: TD3 produces two valid continuous actions")

    # --------------------------------------
    # 3. Initialize DQN
    # --------------------------------------

    print("\n3. Initializing DQN agent...")

    dqn = DQNAgent(
        state_dim=STATE_DIM,
        action_dim=DQN_ACTION_DIM,
        batch_size=4
    )

    dqn_action_index = dqn.select_action(
        state
    )

    assert 0 <= dqn_action_index < DQN_ACTION_DIM

    dqn_action = dqn.get_continuous_action(
        dqn_action_index
    )

    assert dqn_action.shape == (2,)

    print("   PASS: DQN produces a valid discrete action")
    print("   DQN action index:", dqn_action_index)
    print("   Environment action:", dqn_action)

    # --------------------------------------
    # 4. Test environment interaction
    # --------------------------------------

    print("\n4. Testing environment interaction...")

    for step in range(10):

        action = td3.select_action(
            state,
            explore=True
        )

        next_state, reward, terminated, truncated, info = (
            env.step(action)
        )

        assert next_state.shape == (STATE_DIM,)

        td3.remember(
            state,
            action,
            reward,
            next_state,
            terminated or truncated
        )

        dqn.remember(
            state,
            dqn_action_index,
            reward,
            next_state,
            terminated or truncated
        )

        state = next_state

        if terminated or truncated:
            break

    print("   PASS: Environment interaction completed")
    print("   TD3 replay buffer size:", len(td3.replay_buffer))
    print("   DQN replay buffer size:", len(dqn.replay_buffer))

    # --------------------------------------
    # 5. Fill replay buffers
    # --------------------------------------

    print("\n5. Filling replay buffers...")

    while (
        len(td3.replay_buffer) < 4
        or len(dqn.replay_buffer) < 4
    ):

        random_action = np.random.uniform(
            -1.0,
            1.0,
            size=2
        ).astype(np.float32)

        next_state, reward, terminated, truncated, info = (
            env.step(random_action)
        )

        done = terminated or truncated

        td3.remember(
            state,
            random_action,
            reward,
            next_state,
            done
        )

        dqn.remember(
            state,
            dqn_action_index,
            reward,
            next_state,
            done
        )

        state = next_state

        if done:
            state, info = env.reset()

    print("   PASS: Both replay buffers contain sufficient experiences")

    # --------------------------------------
    # 6. Test TD3 training
    # --------------------------------------

    print("\n6. Testing TD3 training step...")

    td3_losses = td3.train_step()

    assert td3_losses is not None
    assert "critic1_loss" in td3_losses
    assert "critic2_loss" in td3_losses

    print("   PASS: TD3 training step completed")
    print("   Critic 1 loss:", td3_losses["critic1_loss"])
    print("   Critic 2 loss:", td3_losses["critic2_loss"])

    # --------------------------------------
    # 7. Test DQN training
    # --------------------------------------

    print("\n7. Testing DQN training step...")

    dqn_loss = dqn.train_step()

    assert dqn_loss is not None

    print("   PASS: DQN training step completed")
    print("   DQN loss:", dqn_loss)

    # --------------------------------------
    # 8. Check environment information
    # --------------------------------------

    print("\n8. Checking environment information...")

    required_keys = [
        "collision",
        "goal_reached",
        "distance_to_goal",
        "step_count",
        "stuck",
        "stuck_steps",
        "robot_x",
        "robot_y"
    ]

    for key in required_keys:
        assert key in info, f"Missing environment information: {key}"

    print("   PASS: Required environment information is available")

    # --------------------------------------
    # 9. Final result
    # --------------------------------------

    env.close()

    print("\n========== TEST COMPLETED ==========")
    print("All integration checks passed.")
    print("You can proceed to the next testing stage.")


if __name__ == "__main__":
    main()
