import numpy as np  # 导入 NumPy，用于创建和处理网格状态数组。


class GridEnv:  # 定义网格寻路环境类，负责状态、动作、奖励和终止条件。
    ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}  # 动作编号到行列位移的映射：上、下、左、右。
    ACTION_NAMES = {0: 'U', 1: 'D', 2: 'L', 3: 'R'}  # 动作编号到可读名称的映射，便于打印路径。

    def __init__(self, grid_size=5, obstacles=None, start=(0, 0), goal=(4, 4)):  # 输入：网格大小、障碍物、起点、终点；输出：初始化环境对象。
        self.grid_size = grid_size  # 保存网格边长，表示环境是 grid_size x grid_size 的正方形。
        self.start = start  # 保存智能体起点坐标，格式为 (行, 列)。
        self.goal = goal  # 保存目标点坐标，格式为 (行, 列)。
        self.obstacles = set(obstacles or [(1, 1), (2, 2), (3, 1), (1, 3)])  # 保存障碍物集合；若未传入则使用默认障碍物。
        self.agent_pos = None  # 保存智能体当前坐标；reset 后会变成 [行, 列]。
        self.steps = 0  # 保存当前回合已经走过的步数。
        self.max_steps = 50  # 保存单个回合的最大步数，防止智能体无限循环。

    @property  # 将下面的方法包装成只读属性，访问时写 env.state_dim。
    def state_dim(self):  # 输入：self；输出：状态向量长度。
        return self.grid_size * self.grid_size  # 每个格子对应一个状态位置，所以长度是边长平方。

    @property  # 将下面的方法包装成只读属性，访问时写 env.action_dim。
    def action_dim(self):  # 输入：self；输出：动作数量。
        return 4  # 返回四个离散动作。

    def reset(self):  # 输入：self；输出：重置后的初始状态向量。
        self.agent_pos = list(self.start)  # 将智能体位置放回起点，并用列表保存以便后续修改。
        self.steps = 0  # 将当前回合步数清零。
        return self._get_state()  # 返回起点对应的状态向量。

    def _get_state(self):  # 输入：self；输出：当前位置的 one-hot 状态数组。
        state = np.zeros(self.grid_size * self.grid_size, dtype=np.float32)  # 创建全 0 的一维状态向量。
        state[self.agent_pos[0] * self.grid_size + self.agent_pos[1]] = 1.0  # 将当前位置对应的索引设为 1。
        return state  # 返回 one-hot 状态向量。

    def _is_valid(self, r, c):  # 输入：候选行 r、候选列 c；输出：该位置是否合法的布尔值。
        return (0 <= r < self.grid_size and  # 检查行坐标是否没有越过上边界或下边界。
                0 <= c < self.grid_size and  # 检查列坐标是否没有越过左边界或右边界。
                (r, c) not in self.obstacles)  # 检查该格子不是障碍物。

    def step(self, action):  # 输入：动作编号 action；输出：(新状态, 奖励, 是否结束)。
        self.steps += 1  # 当前回合步数加 1。
        dr, dc = self.ACTIONS[action]  # 根据动作编号取出对应的行列位移。
        nr, nc = self.agent_pos[0] + dr, self.agent_pos[1] + dc  # 计算执行动作后的候选新坐标。

        if self._is_valid(nr, nc):  # 如果候选坐标在网格内且不是障碍物。
            self.agent_pos = [nr, nc]  # 更新智能体位置；否则保持原地不动。

        done = False  # 默认当前回合尚未结束。
        if tuple(self.agent_pos) == self.goal:  # 如果当前位置已经到达目标点。
            return self._get_state(), 1.0, True  # 返回当前状态、成功奖励 1.0、结束标记 True。

        if self.steps >= self.max_steps:  # 如果步数达到或超过单回合上限。
            done = True  # 将结束标记置为 True。

        return self._get_state(), -0.01, done  # 返回当前状态、每步小惩罚、是否结束。

    def get_grid_map(self):  # 输入：self；输出：二维整数网格地图。
        grid = np.zeros((self.grid_size, self.grid_size), dtype=int)  # 创建全 0 的二维网格，默认所有格子为空地。
        for obs in self.obstacles:  # 遍历每一个障碍物坐标。
            grid[obs] = 1  # 将障碍物格子标记为 1。
        grid[self.start] = 2  # 将起点格子标记为 2。
        grid[self.goal] = 3  # 将终点格子标记为 3。
        return grid  # 返回编码后的二维地图。
