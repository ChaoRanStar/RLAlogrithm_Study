# ddpg_train.py
# 它相当于DQN，DQN是离散的，只有Critic网络，用于选取最大的Q值动作；而DDPG是连续的，包含Actor网络和Critic网络，Actor网络用于生成连续动作，Critic网络用于评估动作的Q值。
# Actor的输入是state,输出是action;Critic的输入是state和action,输出是Q值。Actor网络通过最大化Critic评估的Q值来学习生成更好的动作，而Critic网络通过最小化当前Q值和目标Q值之间的均方误差来学习更准确地评估动作的价值。
# 普通的AC架构中Actor输出动作概率分布，Critic评估状态值或动作值；而在DDPG中，Actor直接输出连续动作，Critic评估状态-动作对的Q值。这种设计使得DDPG能够处理连续动作空间的问题。
# 其中Actor是最大化Critic评估的Q值，Critic是最小化当前Q值和目标Q值之间的均方误差。DDPG还引入了目标网络和经验回放机制，以提高训练的稳定性和效率。
import random
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.float32),
            np.array(rewards, dtype=np.float32).reshape(-1, 1),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32).reshape(-1, 1),
        )

    def __len__(self):
        return len(self.buffer)


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action, hidden_dim=256):
        super().__init__()
        self.max_action = max_action

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),#Actor 网络的输出层通常使用 Tanh 激活函数，以确保输出动作在 [-1, 1] 范围内。然后通过乘以 max_action，将动作缩放到环境允许的范围内。
            # 但action_dim维数事先不知道，怎么能直接在网络定义时使用呢？因此，输出层不直接使用 Tanh，而是在 forward 方法中对输出进行缩放。
            nn.Tanh()
        )

    def forward(self, state):
        return self.net(state) * self.max_action


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        return self.net(x)


class DDPGAgent:
    def __init__(
        self,
        state_dim,
        action_dim,
        max_action,
        actor_lr=1e-3,
        critic_lr=1e-3,
        gamma=0.99,
        tau=0.005,
        batch_size=64,
        buffer_size=100000,
        noise_std=0.1
    ):
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.noise_std = noise_std
        self.max_action = max_action

        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.buffer = ReplayBuffer(buffer_size)

    def select_action(self, state, add_noise=True):
        state_t = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            action = self.actor(state_t).cpu().numpy()[0]

        if add_noise:
            noise = np.random.normal(0, self.noise_std, size=action.shape)
            action = action + noise

        action = np.clip(action, -self.max_action, self.max_action)
        return action

    def soft_update(self, source_net, target_net):
        for target_param, param in zip(target_net.parameters(), source_net.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1.0 - self.tau) * target_param.data
            )

    def update(self):
        if len(self.buffer) < self.batch_size:
            return None, None

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        states = torch.tensor(states, dtype=torch.float32, device=device)
        actions = torch.tensor(actions, dtype=torch.float32, device=device)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=device)
        next_states = torch.tensor(next_states, dtype=torch.float32, device=device)
        dones = torch.tensor(dones, dtype=torch.float32, device=device)

        # --- 更新 Critic ---
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            target_q = self.critic_target(next_states, next_actions)
            y = rewards + self.gamma * (1 - dones) * target_q

        current_q = self.critic(states, actions)#当前 Q(s,a)，表示当前网络对当前状态下所采取动作的 Q 值预测。
        critic_loss = nn.MSELoss()(current_q, y)#Critic 的目标是让当前网络的 Q 值预测逼近目标 Q 值，因此损失函数是当前 Q 值与目标 Q 值之间的均方误差（MSE），通过最小化这个损失，Critic 网络能够更准确地评估动作的价值。

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()

        # --- 更新 Actor ---
        actor_loss = -self.critic(states, self.actor(states)).mean()#Actor 的目标是最大化 Critic 评估的 Q 值，因此损失函数取负号，使得优化器在最小化损失时实际上是在最大化 Q 值。

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()

        # --- 软更新 target 网络 ---
        self.soft_update(self.actor, self.actor_target)
        self.soft_update(self.critic, self.critic_target)

        return actor_loss.item(), critic_loss.item()

    def train(self, env, num_episodes=300, max_steps=200):
        reward_history = []

        for episode in range(1, num_episodes + 1):
            state, _ = env.reset()
            episode_reward = 0
            actor_losses = []
            critic_losses = []

            for _ in range(max_steps):
                action = self.select_action(state, add_noise=True)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                self.buffer.push(state, action, reward, next_state, done)
                a_loss, c_loss = self.update()

                if a_loss is not None:
                    actor_losses.append(a_loss)
                    critic_losses.append(c_loss)

                state = next_state
                episode_reward += reward

                if done:
                    break

            reward_history.append(episode_reward)

            if episode % 10 == 0:
                print(f"Episode {episode:4d} | AvgReward: {np.mean(reward_history[-10:]):8.2f} | "
                      f"ActorLoss: {np.mean(actor_losses) if actor_losses else 0:.4f} | "
                      f"CriticLoss: {np.mean(critic_losses) if critic_losses else 0:.4f}")

        return reward_history


if __name__ == "__main__":
    env = gym.make("Pendulum-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    agent = DDPGAgent(state_dim, action_dim, max_action)
    agent.train(env, num_episodes=300)

    env.close()