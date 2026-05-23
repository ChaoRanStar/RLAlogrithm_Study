# a2c_train.py
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
        )
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state):
        feat = self.shared(state)
        logits = self.actor(feat)
        value = self.critic(feat)
        return logits, value


class A2CAgent:
    def __init__(
        self,
        state_dim,
        action_dim,
        lr=1e-3,
        gamma=0.99,
        value_coef=0.5,
        entropy_coef=0.01
    ):
        self.gamma = gamma
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef

        self.model = ActorCritic(state_dim, action_dim).to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

    def select_action(self, state):
        state_t = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        logits, value = self.model(state_t)
        dist = Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action.item(), log_prob, entropy, value.squeeze()

    def update(self, state, reward, next_state, done, log_prob, entropy, value):
        next_state_t = torch.tensor(next_state, dtype=torch.float32, device=device).unsqueeze(0)

        with torch.no_grad():
            if done:
                target_value = torch.tensor(reward, dtype=torch.float32, device=device)
            else:
                _, next_value = self.model(next_state_t)
                target_value = reward + self.gamma * next_value.squeeze()

        advantage = target_value - value

        actor_loss = -(log_prob * advantage.detach()) - self.entropy_coef * entropy
        critic_loss = advantage.pow(2)
        loss = actor_loss + self.value_coef * critic_loss

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        return actor_loss.item(), critic_loss.item()

    def train(self, env, num_episodes=500, max_steps=500):
        reward_history = []

        for episode in range(1, num_episodes + 1):
            state, _ = env.reset()
            episode_reward = 0
            actor_losses = []
            critic_losses = []

            for _ in range(max_steps):
                action, log_prob, entropy, value = self.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                a_loss, c_loss = self.update(
                    state, reward, next_state, done, log_prob, entropy, value
                )

                actor_losses.append(a_loss)
                critic_losses.append(c_loss)
                state = next_state
                episode_reward += reward

                if done:
                    break

            reward_history.append(episode_reward)

            if episode % 20 == 0:
                avg_reward = np.mean(reward_history[-20:])
                print(f"Episode {episode:4d} | AvgReward: {avg_reward:7.2f} | "
                      f"ActorLoss: {np.mean(actor_losses):.4f} | CriticLoss: {np.mean(critic_losses):.4f}")

        return reward_history


if __name__ == "__main__":
    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = A2CAgent(state_dim, action_dim)
    agent.train(env, num_episodes=500)

    env.close()