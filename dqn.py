#可以这样理解，代码中update显示，每一步都要进行loss计算反向传播，带来的变是
#网络参数的不断变化，如果用当前的网络直接对Q值进行计算，那肯定会有波荡，因此
#引入了目标网络，目标网络的参数更新频率较低，能够提供更稳定的目标 Q 值，从而提高训练的稳定性和效率。
#但DQN既用目标网络选动作又用当前网络评估动作，可能会导致过度估计问题，
# 因此引入了Double DQN
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from collections import deque

class QNetwork(nn.Module):
    def __init__(self,state_dim,action_dim,hidden=256):
        super().__init__()
        self.net==nn.Sequential(
            nn.Linear(state_dim,hidden),
            nn.ReLU(),
            nn.Linear(hidden,hidden),
            nn.ReLU(),
            nn.Linear(hidden,action_dim),
        )
    def forward(self,x):
        if not isinstance(x,torch.Tensor):
            x=torch.FloatTensor(x)
        if x.dim()==1:
            x=x.unsqueeze(0)
        return self.net(x)

class ReplayBuffer:
    def __init__(self,capacity=10000):
        self.buffer=deque(maxlen=capacity)#使用双端队列实现固定容量的经验回放缓冲区，当达到容量上限时会自动丢弃最旧的经验。
    def push(self,state,action,reward,next_state,done):
        self.buffer.append((state,action,reward,next_state,done))
    
    def sample(self,batch_size):
        batch=random,self.sample(self.buffer,batch_size)
        states,actions,rewards,next_states,dones=zip(*batch)
        return (np.array(states),np.array(actions),np.array(rewards,dtype=np.float32),np.array(next_states),np.array(dones,dtype=np.float32))
    def __len__(self):
        return len(self.buffer)
    
#如何训练：
import torch.optim as optim
import numpy as np
import copy
from collections import deque
from environment import GridEnv

class DqnTrainer:
    def __init__(self,env:GridEnv,lr=1e-3,gamma=0.99,eps_start=1.0,eps_end=0.01,eps_decay=3000,batch_size=64,buffer_size=10000,target_update=100):#eps是
        # eps是探索率，前3000步采用线性衰减的方式从1.0逐渐降低到0.01，鼓励智能体在训练初期更多地探索环境，随着训练的进行逐渐减少探索，更多地利用已学到的知识。
        self.env=env
        self.gamma=gamma
        self.batch_size=batch_size
        self.target_update=target_update

        self.eps_start=eps_start
        self.eps_end=eps_end
        self.eps_decay=eps_decay

        #Q网络+目标网络
        self.q_net=QNetwork(env.state_dim,env.action_dim,hidden=256)
        self.target_net=copy.deepcopy(self.q_net)
        self.target_net.eval()#目标网络不参与训练，只用于计算目标Q值，因此设置为评估模式，禁用 dropout 和 batch normalization 等训练特定的行为。

        self.optimizer=optim.Adam(self.q_net.parameters(),lr=lr)
        #off-policy算法需要经验回放缓冲区来存储智能体与环境交互的经验数据，以便在训练过程中随机采样小批量数据进行学习，从而打破数据之间的相关性，提高训练效率和稳定性。
        self.replay_buffer=ReplayBuffer(buffer_size)

        self.episode_rewards = []
        self.episode_lengths = []
        self.dqn_losses = []     
        self.success_history = []
        self.total_steps = 0
    
    def _get_epsilon(self):
        return self.eps_end+(self.eps_start-self.eps_end)*np.exp(-1.0*self.total_steps/self.eps_decay)
    
    def select_action(self,state,greedy=False):
        if not greedy and random.random()<self._get_epsilon():
            return np.random.ranint(self.env.action_dim)
        with torch.no_grad():
            q_values=self.q_net(state)
            return q_values.argmax(dim=-1).item()
    def _update(self):#在 DQN 训练过程中，_update 方法负责从经验回放缓冲区中采样一个小批量的经验数据，并使用这些数据来计算当前 Q 网络的预测值和目标 Q 值，从而计算损失并更新网络参数。
        #每一步都要进行loss计算反向传播，带来的变是网络参数的不断变化，如果用当前的网络直接对Q值进行计算，那肯定会有波荡，因此引入了目标网络，目标网络的参数更新频率较低，能够提供更稳定的目标 Q 值，从而提高训练的稳定性和效率。
        if len(self.replay_buffer)<self.batch_size:
            return 0.0
        states,actions,rewards,next_states,dones=self.replay_buffer.sample(self.batch_size)#从经验回放缓冲区中随机采样一个小批量的状态、动作、奖励、下一个状态和结束标志，用于训练 Q 网络。
        states_t = torch.FloatTensor(states)#将状态转换为 PyTorch 的 FloatTensor，准备输入到 Q 网络中进行前向传播。
        actions_t = torch.LongTensor(actions).unsqueeze(1)
        rewards_t = torch.FloatTensor(rewards)
        next_states_t = torch.FloatTensor(next_states)
        dones_t = torch.FloatTensor(dones)

        q_values=self.q_net(states_t).gather(1,actions_t).squeeze()#计算当前 Q 网络对于采样的状态和动作的预测值，使用 gather 方法根据动作索引提取对应的 Q 值，并使用 squeeze 去除多余的维度。
        #q_values这个值是当前网络的表现，和当前真正的reward_t+后面奖励的期望值进行比较，计算损失并更新网络参数，使得当前 Q 网络逐渐逼近目标 Q 值，提高策略的性能。
        #为什么后面奖励的期望值由目标网络计算比较准确？因为目标网络是一个滞后的网络，更新较慢，能够提供更稳定的目标 Q 值，减少训练过程中的震荡和发散风险，而当前网络是正在训练的网络，可能会因为频繁更新而导致目标 Q 值不稳定。
        with torch.no_grad():
            next_q=self.target_net(next_states_t).max(dim=-1)[0]
            target=rewards_t+self.gamma*next_q*(1-dones_t)#，当前的rewardt+后面的奖励，相当于期望了。计算目标 Q 值，使用目标网络对下一个状态进行前向传播，取最大 Q 值作为下一步的估计值，并根据奖励和折扣因子计算当前时间步的目标 Q 值，同时考虑了回合结束的情况（done 标志）。
        #为什么要计算目标 Q 值？在 DQN 中，目标 Q 值是用来指导当前 Q 网络学习的参考值。通过计算目标 Q 值，智能体可以评估当前 Q 网络的预测值与目标之间的差距，从而计算损失并更新网络参数，使得当前 Q 网络逐渐逼近目标 Q 值，提高策略的性能。
        #为什么目标Q值准确？目标 Q 值的准确性取决于目标网络的更新频率和训练过程中的稳定性。通过定期将当前 Q 网络的权重复制到目标网络，可以确保目标 Q 值在一定程度上反映了当前策略的性能，同时避免了过度拟合和不稳定的训练过程，从而提高了目标 Q 值的准确性。
        loss=F.mse_loss(q_values,target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
        self.optimizer.step()

        return loss.item()

    def QqnTrain(self, num_episodes=5000, verbose_every=500):
            recent_success = deque(maxlen=200)

            for ep in range(1, num_episodes + 1):
                state = self.env.reset()
                total_reward = 0.0
                ep_loss = []
                done = False

                while not done:
                    # DQN: 每一步都存入buffer并可能更新，而非等episode结束
                    action = self._select_action(state)#用目标网络选择动作，提供一个相对稳定的目标值，减少训练过程中的震荡和发散风险，从而提高训练的稳定性和效率。
                    next_state, reward, done = self.env.step(action)

                    self.replay_buffer.push(state, action, reward, next_state, done)
                    loss = self._update()#计算每一个时间步的损失，并将其添加到 ep_loss 列表中，以便在回合结束时计算平均损失并记录到 self.dqn_losses 中。
                    #每一步都反向传播更新网络参数，而不是等到回合结束后再进行一次大的更新，这样可以更频繁地调整策略，提高学习效率。
                    if loss > 0:
                        ep_loss.append(loss)

                    state = next_state
                    total_reward += reward
                    self.total_steps += 1

                    # 定期同步目标网络（DQN 独有）
                    if self.total_steps % self.target_update == 0:
                        self.target_net.load_state_dict(self.q_net.state_dict())

                reached = tuple(self.env.agent_pos) == self.env.goal
                self.episode_rewards.append(total_reward)
                self.episode_lengths.append(self.env.steps)
                self.actor_losses.append(np.mean(ep_loss) if ep_loss else 0.0)
                self.critic_losses.append(0.0)
                self.success_history.append(1 if reached else 0)
                recent_success.append(1 if reached else 0)

                if ep % verbose_every == 0:
                    avg_r = np.mean(self.episode_rewards[-verbose_every:])
                    avg_l = np.mean(self.episode_lengths[-verbose_every:])
                    sr = np.mean(list(recent_success)) * 100
                    eps = self._get_epsilon()
                    print(f"Ep {ep:5d} | R: {avg_r:7.2f} | Len: {avg_l:5.1f} "
                        f"| Success: {sr:5.1f}% | eps: {eps:.3f}")

                if len(recent_success) >= 200 and np.mean(list(recent_success)) > 0.98:
                    print(f"\nSolved at episode {ep}!")
                    break