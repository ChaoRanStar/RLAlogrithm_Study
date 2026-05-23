# ddqn_train.py
# 可以这样理解，DQN中因使用当前网络预测Q和动作，容易产生过高估，于是引入DDQN，
# 通过用当前网络选择动作，目标网络评估动作的方式，
# 减少了过度估计的风险，提高了训练的稳定性和效率。
# 当前的Q值用当前的网络进行计算，体现当前网络的预测能力；
# 为展示当前网络的策略，先根据当前状态利用当前网络选择下一个动作，然后
# 利用目标网络评估该动作的Q值，提供一个相对稳定的目标值，减少训练过程
# 中的震荡和发散风险，从而提高训练的稳定性和效率。
import random
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DDQNAgent:
    def __init__(
        self,
        state_dim,
        action_dim,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=500,
        buffer_size=50000,
        batch_size=64,
        target_update_freq=200
    ):
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.total_steps = 0

        self.q_net = QNetwork(state_dim, action_dim).to(device)
        self.target_net = QNetwork(state_dim, action_dim).to(device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)

    def epsilon(self):
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
               np.exp(-1.0 * self.total_steps / self.epsilon_decay)

    def select_action(self, state):
        self.total_steps += 1
        if random.random() < self.epsilon():
            return random.randrange(self.action_dim)

        state_t = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_net(state_t)
        return q_values.argmax(dim=1).item()

    def update(self):
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        states = torch.tensor(states, dtype=torch.float32, device=device)
        actions = torch.tensor(actions, dtype=torch.long, device=device).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
        next_states = torch.tensor(next_states, dtype=torch.float32, device=device)
        dones = torch.tensor(dones, dtype=torch.float32, device=device).unsqueeze(1)

        # 当前 Q(s,a)，表示当前网络对当前状态下所采取动作的 Q 值预测。
        current_q = self.q_net(states).gather(1, actions)

        # Double DQN:
        # 1) 用 online net 选 next action，为什么不直接用 target net 选？因为 online net 是当前正在训练的网络，能够更准确地反映当前策略的行为，而 target net 是一个滞后的网络，更新较慢，可能无法及时反映最新的策略变化。
        next_actions = self.q_net(next_states).argmax(dim=1, keepdim=True)
        # 2) 用 target net 评估该 action，为什么不直接用 online net 评估？因为 target net 是一个滞后的网络，更新较慢，能够提供更稳定的目标 Q 值，减少训练过程中的震荡和发散风险，而 online net 是当前正在训练的网络，可能会因为频繁更新而导致目标 Q 值不稳定。
        next_q = self.target_net(next_states).gather(1, next_actions)

        target_q = rewards + self.gamma * (1 - dones) * next_q

        loss = nn.MSELoss()(current_q, target_q.detach())

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
        self.optimizer.step()

        if self.total_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return loss.item()

    def train(self, env, num_episodes=500, max_steps=500):
        reward_history = []

        for episode in range(1, num_episodes + 1):
            state, _ = env.reset()
            episode_reward = 0
            losses = []

            for _ in range(max_steps):
                action = self.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                self.buffer.push(state, action, reward, next_state, done)
                loss = self.update()
                if loss is not None:
                    losses.append(loss)

                state = next_state
                episode_reward += reward

                if done:
                    break

            reward_history.append(episode_reward)

            if episode % 20 == 0:
                avg_reward = np.mean(reward_history[-20:])
                avg_loss = np.mean(losses) if losses else 0.0
                print(f"Episode {episode:4d} | AvgReward: {avg_reward:7.2f} | "
                      f"Epsilon: {self.epsilon():.3f} | Loss: {avg_loss:.4f}")

        return reward_history


if __name__ == "__main__":
    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = DDQNAgent(state_dim, action_dim)
    agent.train(env, num_episodes=500)

    env.close()