
import random
from collections import deque

import numpy as np


class ReplayBuffer:
    """
    Stores experiences for reinforcement learning.

    Each experience contains:
    state, action, reward, next_state, done
    """

    def __init__(self, capacity=100000):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        experience = (
            np.asarray(state, dtype=np.float32),
            int(action) if np.isscalar(action) else
            np.asarray(action, dtype=np.float32),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            float(done)
        )

        self.buffer.append(experience)

    def sample(self, batch_size):
        if len(self.buffer) < batch_size:
            raise ValueError("Not enough experiences in replay buffer.")

        batch = random.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions),
            np.asarray(rewards, dtype=np.float32).reshape(-1, 1),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32).reshape(-1, 1)
        )

    def __len__(self):
        return len(self.buffer)

    def clear(self):
        self.buffer.clear()

    def state_dict(self):
        """Return replay-buffer contents for checkpointing."""
        return {
            "capacity": self.capacity,
            "buffer": list(self.buffer)
        }

    def load_state_dict(self, state):
        """Restore replay-buffer contents from a checkpoint."""
        self.capacity = int(state.get("capacity", self.capacity))
        self.buffer = deque(
            state.get("buffer", []),
            maxlen=self.capacity
        )
