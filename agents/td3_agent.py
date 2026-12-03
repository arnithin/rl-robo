
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from agents.replay_buffer import ReplayBuffer


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action=1.0):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
            nn.Tanh()
        )

        self.max_action = max_action

    def forward(self, state):
        return self.network(state) * self.max_action


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, state, action):
        combined = torch.cat([state, action], dim=1)
        return self.network(combined)


class TD3Agent:
    def __init__(
        self,
        state_dim=24,
        action_dim=2,
        max_action=1.0,
        gamma=0.99,
        tau=0.005,
        batch_size=64,
        buffer_capacity=100000,
        learning_rate=0.0003,
        exploration_noise=0.1,
        policy_noise=0.2,
        noise_clip=0.5,
        policy_frequency=2
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action

        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size

        self.exploration_noise = exploration_noise
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_frequency = policy_frequency

        self.device = DEVICE

        # Actor networks
        self.actor = Actor(
            state_dim,
            action_dim,
            max_action
        ).to(self.device)

        self.actor_target = copy.deepcopy(
            self.actor
        ).to(self.device)

        self.actor_optimizer = optim.Adam(
            self.actor.parameters(),
            lr=learning_rate
        )

        # Twin critic networks
        self.critic1 = Critic(
            state_dim,
            action_dim
        ).to(self.device)

        self.critic2 = Critic(
            state_dim,
            action_dim
        ).to(self.device)

        self.critic1_target = copy.deepcopy(
            self.critic1
        ).to(self.device)

        self.critic2_target = copy.deepcopy(
            self.critic2
        ).to(self.device)

        self.critic1_optimizer = optim.Adam(
            self.critic1.parameters(),
            lr=learning_rate
        )

        self.critic2_optimizer = optim.Adam(
            self.critic2.parameters(),
            lr=learning_rate
        )

        # Experience replay
        self.replay_buffer = ReplayBuffer(
            capacity=buffer_capacity
        )

        self.total_it = 0

    def select_action(self, state, explore=True):
        state = np.asarray(
            state,
            dtype=np.float32
        )

        if state.shape != (self.state_dim,):
            raise ValueError(
                f"Expected state shape ({self.state_dim},), "
                f"but received {state.shape}"
            )

        state_tensor = torch.FloatTensor(
            state
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action = self.actor(
                state_tensor
            ).cpu().numpy().flatten()

        if explore:
            noise = np.random.normal(
                0,
                self.exploration_noise,
                size=self.action_dim
            )

            action = action + noise

        return np.clip(
            action,
            -self.max_action,
            self.max_action
        ).astype(np.float32)

    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):
        self.replay_buffer.add(
            state,
            action,
            reward,
            next_state,
            done
        )

    def soft_update(self, target, source):
        for target_parameter, source_parameter in zip(
            target.parameters(),
            source.parameters()
        ):
            target_parameter.data.copy_(
                self.tau * source_parameter.data
                + (1.0 - self.tau) * target_parameter.data
            )

    def train_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        self.total_it += 1

        (
            states,
            actions,
            rewards,
            next_states,
            dones
        ) = self.replay_buffer.sample(
            self.batch_size
        )

        states = torch.FloatTensor(
            states
        ).to(self.device)

        actions = torch.FloatTensor(
            actions
        ).to(self.device)

        rewards = torch.FloatTensor(
            rewards
        ).to(self.device)

        next_states = torch.FloatTensor(
            next_states
        ).to(self.device)

        dones = torch.FloatTensor(
            dones
        ).to(self.device)

        # Target policy smoothing
        with torch.no_grad():
            noise = (
                torch.randn_like(actions)
                * self.policy_noise
            ).clamp(
                -self.noise_clip,
                self.noise_clip
            )

            next_actions = (
                self.actor_target(next_states) + noise
            ).clamp(
                -self.max_action,
                self.max_action
            )

            target_q1 = self.critic1_target(
                next_states,
                next_actions
            )

            target_q2 = self.critic2_target(
                next_states,
                next_actions
            )

            target_q = torch.minimum(
                target_q1,
                target_q2
            )

            target_q = rewards + (
                (1.0 - dones) * self.gamma * target_q
            )

        # Update first critic
        current_q1 = self.critic1(
            states,
            actions
        )

        critic1_loss = nn.MSELoss()(
            current_q1,
            target_q
        )

        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.critic1.parameters(),
            max_norm=1.0
        )

        self.critic1_optimizer.step()

        # Update second critic
        current_q2 = self.critic2(
            states,
            actions
        )

        critic2_loss = nn.MSELoss()(
            current_q2,
            target_q
        )

        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.critic2.parameters(),
            max_norm=1.0
        )

        self.critic2_optimizer.step()

        actor_loss_value = None

        # Delayed actor and target network updates
        if self.total_it % self.policy_frequency == 0:

            actor_loss = -self.critic1(
                states,
                self.actor(states)
            ).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(),
                max_norm=1.0
            )

            self.actor_optimizer.step()

            actor_loss_value = actor_loss.item()

            self.soft_update(
                self.actor_target,
                self.actor
            )

            self.soft_update(
                self.critic1_target,
                self.critic1
            )

            self.soft_update(
                self.critic2_target,
                self.critic2
            )

        return {
            "critic1_loss": critic1_loss.item(),
            "critic2_loss": critic2_loss.item(),
            "actor_loss": actor_loss_value
        }

    def save(self, filepath):
        checkpoint = {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "critic1_target": self.critic1_target.state_dict(),
            "critic2_target": self.critic2_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic1_optimizer": self.critic1_optimizer.state_dict(),
            "critic2_optimizer": self.critic2_optimizer.state_dict(),
            "total_it": self.total_it
        }

        torch.save(checkpoint, filepath)

    def load(self, filepath):
        checkpoint = torch.load(
            filepath,
            map_location=self.device
        )

        if checkpoint.get("state_dim") != self.state_dim:
            raise ValueError(
                "Checkpoint state dimension does not match "
                f"the current agent ({checkpoint.get('state_dim')} "
                f"vs {self.state_dim})."
            )

        self.actor.load_state_dict(
            checkpoint["actor"]
        )

        self.actor_target.load_state_dict(
            checkpoint["actor_target"]
        )

        self.critic1.load_state_dict(
            checkpoint["critic1"]
        )

        self.critic2.load_state_dict(
            checkpoint["critic2"]
        )

        self.critic1_target.load_state_dict(
            checkpoint["critic1_target"]
        )

        self.critic2_target.load_state_dict(
            checkpoint["critic2_target"]
        )

        self.actor_optimizer.load_state_dict(
            checkpoint["actor_optimizer"]
        )

        self.critic1_optimizer.load_state_dict(
            checkpoint["critic1_optimizer"]
        )

        self.critic2_optimizer.load_state_dict(
            checkpoint["critic2_optimizer"]
        )

        self.total_it = checkpoint.get(
            "total_it",
            0
        )
