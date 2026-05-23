import torch
import torch.nn.functional as nn
import torch.optim as optim
import numpy as np
import copy
from collections import deque
from torch.distributions import Categorical  # 导入分类分布，用于根据动作概率采样离散动作
class PolicyNet(nn.Module):
    def __init__(self,state_dim,action_dim,hidden=256):
        super().__init__()
        self.net=nn.Sequential(
            nn.Linear(state_dim,hidden),
            nn.ReLU(),
            nn.Linear(hidden,hidden),
            nn.ReLU(),
            nn.Linear(hidden,action_dim)
        )

        def forward(self,x):
            if not isinstance(x,torch.Tensor):
                x=torch.FloatTensor(x)
            if x.dim()==1:
                x=x.unsqueeze(0)
            return self.net(x)
        
        def act(self,state,greedy=False):
            logits=self.forward(state)
            dist=Categorical(logits=logits)
            if greedy:
                action=logits.argmax(dim=-1)
            else:
                actiop=dist.sample()
            return action.item(),dist.log_prob(action).squeeze()
    
    def train_PolicyNet(self,episodes=5000,verbose_every=500):
        #REINFORCE算法的核心是使目标函数即总回报最大，期望最大，但无法直接求期望，
        #有个初始策略进行采样，然后更新参数（即策略）。在一个episode中，每一步都调用act方法采样动作并记录log_prob和reward,经过多轮迭代，策略倾向于选择高回报的动作策略。
        #在REINFORCE算法中，策略网络（PolicyNet）通过采样动作并计算对应的对数概率来更新策略参数。每个动作的对数概率与该动作获得的回报相关联，形成一个目标函数，旨在最大
        #化总回报。通过多次迭代训练，策略网络逐渐倾向于选择那些带来更高回报的动作，从而优化整体策略表现。
        return 0