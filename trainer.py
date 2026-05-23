import torch  # 导入 PyTorch 主库，用于张量、反向传播和模型训练。
import torch.nn.functional as F  # 导入函数式接口，用于计算均方误差损失。
import torch.optim as optim  # 导入优化器模块，用于 Adam 参数更新。
import numpy as np  # 导入 NumPy，用于统计平均值和构造状态地图。
from collections import deque  # 导入双端队列，用于保存最近若干回合的成功记录。
from model import ActorCritic  # 导入 Actor-Critic 模型类。
from environment import GridEnv  # 导入网格环境类型，用于类型标注和环境交互。


class Trainer:  # 定义训练器类，封装模型训练、评估和可视化数据生成。
    def __init__(self, env: GridEnv, lr=1e-3, gamma=0.99,
                 entropy_coef=0.01, value_coef=0.5):  # 输入：环境、学习率、折扣因子、熵系数、价值损失系数；输出：初始化训练器对象。
        self.env = env  # 保存环境实例，训练时通过它 reset 和 step。
        self.gamma = gamma  # 保存折扣因子，用于计算未来奖励的折扣回报。
        self.entropy_coef = entropy_coef  # 保存熵奖励系数，鼓励策略保持探索。
        self.value_coef = value_coef  # 保存价值损失系数，用于平衡 Actor 和 Critic 的损失。

        self.model = ActorCritic(env.state_dim, env.action_dim, hidden=256)  # 创建 Actor-Critic 网络。
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)  # 创建 Adam 优化器，用于更新模型参数。

        self.episode_rewards = []  # 保存每个回合的总奖励，供训练曲线使用。
        self.episode_lengths = []  # 保存每个回合的步数，供训练曲线使用。
        self.actor_losses = []  # 保存每个回合的 Actor 损失。
        self.critic_losses = []  # 保存每个回合的 Critic 损失。
        self.success_history = []  # 保存每个回合是否到达终点，1 表示成功，0 表示失败。

    def train(self, num_episodes=5000, verbose_every=500):  # 输入：训练回合数、打印间隔；输出：None，直接更新模型参数。
        recent_success = deque(maxlen=200)  # 保存最近 200 个回合的成功情况，用于判断是否已解决任务。

        for ep in range(1, num_episodes + 1):  # 从第 1 个回合训练到 num_episodes 个回合。
            state = self.env.reset()  # 重置环境并取得初始状态。
            saved_log_probs = []  # 保存每一步动作的对数概率，用于计算 Actor 损失。
            saved_values = []  # 保存每一步状态价值，用于计算 Critic 损失。
            saved_entropies = []  # 保存每一步策略熵，用于鼓励探索。
            rewards = []  # 保存当前回合每一步得到的奖励。
            done = False  # 标记当前回合是否结束。

            while not done:  # 只要回合未结束就持续与环境交互。
                action, log_prob, value, entropy = self.model.act(state)  # 根据当前状态采样动作，并拿到训练所需统计量。
                next_state, reward, done = self.env.step(action)  # 在环境中执行动作，得到下一个状态、奖励和结束标记。

                saved_log_probs.append(log_prob)  # 记录该动作的对数概率。
                saved_values.append(value)  # 记录当前状态的价值估计。
                saved_entropies.append(entropy)  # 记录当前策略熵。
                rewards.append(reward)  # 记录当前步奖励。
                state = next_state  # 将状态推进到下一步。

            # 计算当前回合中每个时间步的折扣回报。
            returns = []  # 保存每个时间步对应的折扣回报。
            G = 0.0  # 初始化从回合末尾往前累计的折扣回报。
            for r in reversed(rewards):  # 从最后一步奖励向前遍历，便于递推 G_t = r_t + gamma * G_{t+1}。
                G = r + self.gamma * G  # 更新当前时间步的折扣回报。
                returns.insert(0, G)  # 插入到列表开头，使 returns 顺序与原始时间步一致。
            returns = torch.tensor(returns, dtype=torch.float32)  # 将回报列表转换为 float32 Tensor。

            # 对回报做标准化，降低策略梯度训练时的方差。
            if len(returns) > 1:  # 如果当前回合至少有两个时间步，才计算标准差做归一化。
                returns = (returns - returns.mean()) / (returns.std() + 1e-8)  # 标准化回报，并用 1e-8 避免除零。

            values = torch.stack(saved_values)  # 将每一步价值估计堆叠成一个 Tensor。
            log_probs = torch.stack(saved_log_probs)  # 将每一步动作对数概率堆叠成一个 Tensor。
            entropies = torch.stack(saved_entropies)  # 将每一步策略熵堆叠成一个 Tensor。

            advantage = returns - values.detach()  # 计算优势函数；detach 防止 Actor 损失反向更新 Critic 路径。

            actor_loss = -(log_probs * advantage).mean()  # 策略梯度损失：优势越大，对应动作概率应越高。
            critic_loss = F.mse_loss(values, returns)  # 价值损失：让 Critic 的价值估计逼近实际折扣回报。
            entropy_loss = -entropies.mean()  # 熵损失取负号，使总损失最小化时会鼓励更高熵。

            loss = actor_loss + self.value_coef * critic_loss + self.entropy_coef * entropy_loss  # 合并 Actor、Critic 和熵正则项。

            self.optimizer.zero_grad()  # 清空上一轮反向传播留下的梯度。
            loss.backward()  # 根据总损失执行反向传播，计算参数梯度。
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)  # 裁剪梯度范数，防止梯度爆炸。
            self.optimizer.step()  # 使用优化器根据梯度更新模型参数。

            total_r = sum(rewards)  # 计算当前回合总奖励。
            reached = tuple(self.env.agent_pos) == self.env.goal  # 判断当前回合最终是否到达目标点。
            self.episode_rewards.append(total_r)  # 记录当前回合总奖励。
            self.episode_lengths.append(len(rewards))  # 记录当前回合步数。
            self.actor_losses.append(actor_loss.item())  # 记录 Actor 损失的 Python 数值。
            self.critic_losses.append(critic_loss.item())  # 记录 Critic 损失的 Python 数值。
            self.success_history.append(1 if reached else 0)  # 记录当前回合成功或失败。
            recent_success.append(1 if reached else 0)  # 更新最近 200 回合成功窗口。

            if ep % verbose_every == 0:  # 每隔 verbose_every 个回合打印一次训练进度。
                avg_r = np.mean(self.episode_rewards[-verbose_every:])  # 计算最近一个打印窗口的平均奖励。
                avg_l = np.mean(self.episode_lengths[-verbose_every:])  # 计算最近一个打印窗口的平均步数。
                sr = np.mean(list(recent_success)) * 100  # 计算最近成功率百分比。
                print(f"Ep {ep:5d} | R: {avg_r:7.2f} | Len: {avg_l:5.1f} | Success: {sr:5.1f}%")  # 打印格式化训练日志。

            # 如果最近 200 回合成功率超过 98%，就认为任务已经解决。
            if len(recent_success) >= 200 and np.mean(list(recent_success)) > 0.98:  # 检查最近窗口长度和成功率。
                print(f"\nSolved at episode {ep}!")  # 打印任务已解决的提示。
                break  # 提前结束训练，避免继续浪费时间。

    def get_policy_path(self):  # 输入：self；输出：(路径坐标列表, 动作列表, 是否到达终点)。
        state = self.env.reset()  # 重置环境到起点，并获取初始状态。
        path = [tuple(self.env.agent_pos)]  # 初始化路径，先记录起点。
        actions = []  # 初始化动作序列。
        done = False  # 初始化回合结束标记。
        for _ in range(self.env.max_steps):  # 最多走 max_steps 步，避免策略循环导致无限执行。
            if done:  # 如果环境已经结束。
                break  # 提前跳出路径生成循环。
            action, _, _, _ = self.model.act(state, greedy=True)  # 使用贪心策略选择当前最优动作。
            state, _, done = self.env.step(action)  # 执行动作并更新状态与结束标记。
            path.append(tuple(self.env.agent_pos))  # 记录执行动作后的新位置。
            actions.append(action)  # 记录本步动作编号。
        reached = tuple(self.env.agent_pos) == self.env.goal  # 判断最终位置是否为目标点。
        return path, actions, reached  # 返回路径、动作序列和成功标记。

    def get_value_map(self):  # 输入：self；输出：每个格子的价值估计二维数组。
        n = self.env.grid_size  # 读取网格边长。
        vmap = np.zeros((n, n))  # 创建二维价值地图，形状为 n x n。
        for r in range(n):  # 遍历每一行。
            for c in range(n):  # 遍历每一列。
                s = np.zeros(n * n, dtype=np.float32)  # 创建该格子对应的 one-hot 状态向量。
                s[r * n + c] = 1.0  # 将当前格子位置设为 1。
                _, v = self.model.forward(s)  # 前向传播，忽略策略 logits，只取价值估计。
                vmap[r, c] = v.item()  # 将 Tensor 价值转成 Python 数值并写入地图。
        return vmap  # 返回价值地图。

    def get_policy_map(self):  # 输入：self；输出：每个格子的贪心动作编号二维数组。
        n = self.env.grid_size  # 读取网格边长。
        pmap = np.zeros((n, n), dtype=int)  # 创建二维策略地图，保存每格对应动作编号。
        for r in range(n):  # 遍历每一行。
            for c in range(n):  # 遍历每一列。
                s = np.zeros(n * n, dtype=np.float32)  # 创建当前格子的 one-hot 状态向量。
                s[r * n + c] = 1.0  # 将当前格子对应索引置为 1。
                a, _, _, _ = self.model.act(s, greedy=True)  # 使用贪心策略获取当前格子的动作编号。
                pmap[r, c] = a  # 将动作编号写入策略地图。
        return pmap  # 返回策略地图。


# 导入神经网络模块；原代码将该导入放在文件末尾，函数运行时模块已完成加载，所以仍可被 train 方法使用。
import torch.nn as nn
