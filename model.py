import torch  # 导入 PyTorch 主库，用于张量运算。
import torch.nn as nn  # 导入神经网络模块，用于定义网络层和模型基类。
import torch.nn.functional as F  # 导入函数式接口，用于 ReLU 等无状态操作。
from torch.distributions import Categorical  # 导入分类分布，用于根据动作概率采样离散动作。


class ActorCritic(nn.Module):  # 定义 Actor-Critic 神经网络，同时输出策略和状态价值。
    def __init__(self, state_dim, action_dim, hidden=256):  # 输入：状态维度、动作维度、隐藏层宽度；输出：初始化模型对象。
        super().__init__()  # 调用 nn.Module 的构造函数，注册 PyTorch 模型所需的内部状态。
        self.fc1 = nn.Linear(state_dim, hidden)  # 第一层全连接层：从状态向量映射到隐藏特征。
        self.fc2 = nn.Linear(hidden, hidden)  # 第二层全连接层：进一步提取隐藏特征。
        self.actor_head = nn.Linear(hidden, action_dim)  # Actor 输出头：为每个动作生成一个 logit。
        self.critic_head = nn.Linear(hidden, 1)  # Critic 输出头：为当前状态估计一个价值标量。

    def forward(self, x):  # 输入：状态 x；输出：(动作 logits, 状态价值 value)。
        if not isinstance(x, torch.Tensor):  # 如果输入不是 PyTorch Tensor。
            x = torch.FloatTensor(x)  # 将 NumPy 数组或列表转换为 float32 Tensor。
        if x.dim() == 1:  # 如果输入是一维单个状态向量。
            x = x.unsqueeze(0)  # 增加 batch 维度，使形状变为 (1, state_dim)。
        h = F.relu(self.fc1(x))  # 通过第一层并使用 ReLU 激活得到隐藏特征。
        h = F.relu(self.fc2(h))  # 通过第二层并使用 ReLU 激活得到更高层特征。
        logits = self.actor_head(h)  # Actor 分支输出动作 logits，后续可变成动作概率。
        value = self.critic_head(h)  # Critic 分支输出状态价值估计。
        return logits, value  # 返回动作 logits 和状态价值。

    def act(self, state, greedy=False):  # 输入：状态 state、是否贪心选择 greedy；输出：动作及训练所需统计量。
        logits, value = self.forward(state)  # 对输入状态做前向传播，得到动作 logits 和价值。
        dist = Categorical(logits=logits)  # 用 logits 构造分类分布，内部会归一化为概率。
        if greedy:  # 如果要求贪心策略，通常用于训练后评估。
            action = logits.argmax(dim=-1)  # 选择 logit 最大的动作，即当前认为最优的动作。
        else:  # 如果不是贪心策略，通常用于训练时探索。
            action = dist.sample()  # 按分类分布随机采样动作。
        return action.item(), dist.log_prob(action).squeeze(), value.squeeze(), dist.entropy().squeeze()  # 返回动作整数、动作对数概率、价值估计和策略熵。

