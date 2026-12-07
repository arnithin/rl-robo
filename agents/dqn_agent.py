
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from collections import deque


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==================================================
# DQN NETWORK
# ==================================================

class DQNetwork(nn.Module):

    def __init__(self, state_dim, action_dim):
        super(DQNetwork, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, state):
        return self.network(state)


# ==================================================
# REPLAY BUFFER
# ==================================================

class ReplayBuffer:

    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):

        self.buffer.append((
            np.asarray(state, dtype=np.float32),
            int(action),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            float(done)
        ))

    def sample(self, batch_size):

        batch = random.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32)
        )

    def __len__(self):
        return len(self.buffer)

    def state_dict(self):
        return list(self.buffer)

    def load_state_dict(self, state):
        self.buffer = deque(state, maxlen=self.buffer.maxlen)


# ==================================================
# DQN AGENT
# ==================================================

class DQNAgent:

    def __init__(
        self,
        state_dim=21,
        action_dim=9,
        gamma=0.99,
        learning_rate=0.00025,
        batch_size=64,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.99,
        target_update_frequency=2000,
        replay_capacity=100000
    ):

        self.state_dim = state_dim
        self.action_dim = action_dim

        self.gamma = gamma
        self.batch_size = batch_size

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.target_update_frequency = target_update_frequency
        self.train_steps = 0

        self.policy_network = DQNetwork(
            state_dim,
            action_dim
        ).to(DEVICE)

        self.target_network = DQNetwork(
            state_dim,
            action_dim
        ).to(DEVICE)

        self.target_network.load_state_dict(
            self.policy_network.state_dict()
        )

        self.target_network.eval()

        self.optimizer = optim.Adam(
            self.policy_network.parameters(),
            lr=learning_rate
        )

        # Huber loss for more robust TD-error handling.
        self.loss_function = nn.SmoothL1Loss()

        self.replay_buffer = ReplayBuffer(
            replay_capacity
        )

    # --------------------------------------------------
    # STATE VALIDATION
    # --------------------------------------------------

    def validate_state(self, state):

        state = np.asarray(
            state,
            dtype=np.float32
        )

        if state.shape != (self.state_dim,):
            raise ValueError(
                f"Expected state shape ({self.state_dim},), "
                f"received {state.shape}"
            )

        return state

    # --------------------------------------------------
    # ACTION MAPPING
    # --------------------------------------------------

    def action_to_movement(self, action_index):

        if not 0 <= int(action_index) < self.action_dim:
            raise ValueError(
                f"Invalid action index: {action_index}"
            )

        actions = [
            [-1.0, -1.0],
            [-1.0,  0.0],
            [-1.0,  1.0],
            [ 0.0, -1.0],
            [ 0.0,  0.0],
            [ 0.0,  1.0],
            [ 1.0, -1.0],
            [ 1.0,  0.0],
            [ 1.0,  1.0]
        ]

        return np.asarray(
            actions[int(action_index)],
            dtype=np.float32
        )

    # --------------------------------------------------
    # SELECT ACTION
    # --------------------------------------------------

    def select_action(self, state, evaluate=False):

        state = self.validate_state(state)

        if (
            not evaluate
            and random.random() < self.epsilon
        ):
            return random.randrange(self.action_dim)

        state_tensor = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=DEVICE
        ).unsqueeze(0)

        with torch.no_grad():

            q_values = self.policy_network(state_tensor)

            action = torch.argmax(
                q_values,
                dim=1
            ).item()

        return action

    # --------------------------------------------------
    # STORE TRANSITION
    # --------------------------------------------------

    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        state = self.validate_state(state)
        next_state = self.validate_state(next_state)

        if not 0 <= int(action) < self.action_dim:
            raise ValueError(
                f"Invalid action index: {action}"
            )

        self.replay_buffer.add(
            state,
            action,
            reward,
            next_state,
            done
        )

    # --------------------------------------------------
    # TRAIN AGENT
    # --------------------------------------------------

    def train_step(self):

        if len(self.replay_buffer) < self.batch_size:
            return None

        (
            states,
            actions,
            rewards,
            next_states,
            dones
        ) = self.replay_buffer.sample(
            self.batch_size
        )

        states = torch.as_tensor(
            states,
            dtype=torch.float32,
            device=DEVICE
        )

        actions = torch.as_tensor(
            actions,
            dtype=torch.long,
            device=DEVICE
        ).unsqueeze(1)

        rewards = torch.as_tensor(
            rewards,
            dtype=torch.float32,
            device=DEVICE
        ).unsqueeze(1)

        next_states = torch.as_tensor(
            next_states,
            dtype=torch.float32,
            device=DEVICE
        )

        dones = torch.as_tensor(
            dones,
            dtype=torch.float32,
            device=DEVICE
        ).unsqueeze(1)

        # Current Q-values.
        current_q_values = self.policy_network(
            states
        ).gather(
            1,
            actions
        )

        # DQN target calculation.
        with torch.no_grad():

            next_q_values = self.target_network(
                next_states
            ).max(
                dim=1,
                keepdim=True
            )[0]

            target_q_values = (
                rewards
                + (1.0 - dones)
                * self.gamma
                * next_q_values
            )

        # Calculate loss.
        loss = self.loss_function(
            current_q_values,
            target_q_values
        )

        self.optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.policy_network.parameters(),
            max_norm=1.0
        )

        self.optimizer.step()

        self.train_steps += 1

        # Periodic target-network update.
        if (
            self.train_steps
            % self.target_update_frequency == 0
        ):

            self.target_network.load_state_dict(
                self.policy_network.state_dict()
            )

        return float(loss.item())

    # --------------------------------------------------
    # END EPISODE
    # --------------------------------------------------

    def end_episode(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    # --------------------------------------------------
    # SAVE CHECKPOINT
    # --------------------------------------------------

    def save(self, path, extra_data=None):

        checkpoint = {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,

            "policy_network": (
                self.policy_network.state_dict()
            ),

            "target_network": (
                self.target_network.state_dict()
            ),

            "optimizer": self.optimizer.state_dict(),

            "epsilon": self.epsilon,
            "train_steps": self.train_steps,

            "replay_buffer": (
                self.replay_buffer.state_dict()
            ),

            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state()
        }

        if extra_data is not None:
            checkpoint.update(extra_data)

        torch.save(checkpoint, path)

    # --------------------------------------------------
    # LOAD CHECKPOINT
    # --------------------------------------------------

    def load(self, path, load_replay=True):

        checkpoint = torch.load(
            path,
            map_location=DEVICE,
            weights_only=False
        )

        if checkpoint.get("state_dim") != self.state_dim:
            raise ValueError(
                "Checkpoint state dimension mismatch: "
                f"{checkpoint.get('state_dim')} vs "
                f"{self.state_dim}"
            )

        if checkpoint.get("action_dim") != self.action_dim:
            raise ValueError(
                "Checkpoint action dimension mismatch: "
                f"{checkpoint.get('action_dim')} vs "
                f"{self.action_dim}"
            )

        self.policy_network.load_state_dict(
            checkpoint["policy_network"]
        )

        self.target_network.load_state_dict(
            checkpoint["target_network"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        self.epsilon = checkpoint["epsilon"]
        self.train_steps = checkpoint["train_steps"]

        if load_replay and "replay_buffer" in checkpoint:

            self.replay_buffer.load_state_dict(
                checkpoint["replay_buffer"]
            )

        if "python_rng_state" in checkpoint:
            random.setstate(
                checkpoint["python_rng_state"]
            )

        if "numpy_rng_state" in checkpoint:
            np.random.set_state(
                checkpoint["numpy_rng_state"]
            )

        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(
                checkpoint["torch_rng_state"]
            )

        return checkpoint
