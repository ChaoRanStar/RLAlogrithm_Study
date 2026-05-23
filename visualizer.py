import numpy as np  # 导入 NumPy，用于平滑曲线、生成索引和处理数组。
import matplotlib.pyplot as plt  # 导入 Matplotlib 绘图接口，用于生成训练曲线和网格图。
import matplotlib.patches as patches  # 导入图形补丁模块，用于绘制矩形格子和圆形智能体。
from environment import GridEnv  # 导入环境类型，主要用于类型关联和动作名称参考。


def smooth(data, w=50):  # 输入：原始数据序列 data、窗口宽度 w；输出：平滑后的 NumPy 数组。
    if len(data) < w:  # 如果数据长度小于平滑窗口。
        return np.array(data)  # 直接把原数据转换为数组返回，避免卷积窗口过大。
    return np.convolve(data, np.ones(w) / w, mode='valid')  # 用长度为 w 的均值卷积核计算移动平均。


def plot_training_curves(trainer, save_path=None):  # 输入：训练器、可选保存路径；输出：None，显示并可保存图像。
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))  # 创建 2x2 子图画布，整体尺寸为 12x8 英寸。
    fig.suptitle('Actor-Critic Training', fontsize=14, fontweight='bold')  # 设置整张图的总标题。

    ax = axes[0, 0]  # 选择左上子图，用于绘制每回合奖励。
    ax.plot(trainer.episode_rewards, alpha=0.15, color='steelblue')  # 绘制原始奖励曲线，透明度较低以显示波动。
    s = smooth(trainer.episode_rewards)  # 对奖励序列做移动平均平滑。
    if len(s) > 1:  # 如果平滑后有足够点可以画线。
        ax.plot(s, color='steelblue', lw=2)  # 绘制更粗的平滑奖励曲线。
    ax.set_title('Episode Reward')  # 设置左上子图标题。
    ax.set_xlabel('Episode')  # 设置横轴名称为回合数。
    ax.grid(True, alpha=0.3)  # 打开网格线，并设置较低透明度。

    ax = axes[0, 1]  # 选择右上子图，用于绘制回合长度。
    ax.plot(trainer.episode_lengths, alpha=0.15, color='seagreen')  # 绘制原始回合长度曲线。
    s = smooth(trainer.episode_lengths)  # 对回合长度做移动平均平滑。
    if len(s) > 1:  # 如果平滑曲线至少包含两个点。
        ax.plot(s, color='seagreen', lw=2)  # 绘制平滑后的回合长度曲线。
    ax.set_title('Episode Length')  # 设置右上子图标题。
    ax.set_xlabel('Episode')  # 设置横轴名称。
    ax.grid(True, alpha=0.3)  # 打开网格线。

    ax = axes[1, 0]  # 选择左下子图，用于绘制 Actor 损失。
    ax.plot(trainer.actor_losses, alpha=0.15, color='coral')  # 绘制原始 Actor 损失曲线。
    s = smooth(trainer.actor_losses)  # 对 Actor 损失做移动平均平滑。
    if len(s) > 1:  # 如果平滑后曲线可绘制。
        ax.plot(s, color='coral', lw=2)  # 绘制平滑 Actor 损失曲线。
    ax.set_title('Actor Loss')  # 设置左下子图标题。
    ax.set_xlabel('Episode')  # 设置横轴名称。
    ax.grid(True, alpha=0.3)  # 打开网格线。

    ax = axes[1, 1]  # 选择右下子图，用于绘制成功率。
    s = smooth(trainer.success_history, 100)  # 使用 100 回合窗口平滑成功记录。
    if len(s) > 1:  # 如果平滑成功率至少有两个点。
        ax.plot(s * 100, color='mediumpurple', lw=2)  # 将 0~1 成功率转换为百分比并绘制。
    ax.set_title('Success Rate (%)')  # 设置右下子图标题。
    ax.set_xlabel('Episode')  # 设置横轴名称。
    ax.set_ylim(-5, 105)  # 设置纵轴范围，留出少量上下边距。
    ax.grid(True, alpha=0.3)  # 打开网格线。

    plt.tight_layout()  # 自动调整子图间距，减少标题和坐标轴重叠。
    if save_path:  # 如果调用者提供了保存路径。
        plt.savefig(save_path, dpi=150, bbox_inches='tight')  # 保存图片，设置分辨率并裁掉多余空白。
    plt.show()  # 显示图像窗口。


def _draw_grid(ax, env, title=''):  # 输入：子图轴、环境、标题；输出：None，在指定子图上绘制网格。
    n = env.grid_size  # 读取网格边长。
    ax.set_xlim(0, n)  # 设置横轴范围，使每列占 1 个单位宽度。
    ax.set_ylim(n, 0)  # 设置纵轴范围并反转方向，使第 0 行显示在顶部。
    ax.set_aspect('equal')  # 设置横纵比例相等，保证格子是正方形。
    ax.set_title(title, fontsize=11)  # 设置当前子图标题。

    colors = {0: '#f0f0f0', 1: '#444444', 2: '#6CB4EE', 3: '#77DD77'}  # 定义不同格子类型的填充颜色。
    labels = {1: 'X', 2: 'S', 3: 'G'}  # 定义障碍物、起点和终点显示的文字。
    label_colors = {1: 'white', 2: 'white', 3: 'white'}  # 定义这些文字的颜色。
    grid = env.get_grid_map()  # 从环境获取二维编码地图。

    for r in range(n):  # 遍历网格的每一行。
        for c in range(n):  # 遍历网格的每一列。
            v = grid[r, c]  # 读取当前格子的编码值。
            rect = patches.Rectangle((c, r), 1, 1,  # 创建一个位于第 c 列第 r 行的 1x1 矩形。
                                      facecolor=colors[v],  # 设置矩形填充颜色。
                                      edgecolor='#999999', lw=1)  # 设置边框颜色和线宽。
            ax.add_patch(rect)  # 将矩形添加到当前子图。
            if v in labels:  # 如果当前格子需要显示文字标签。
                ax.text(c + 0.5, r + 0.5, labels[v],  # 在格子中心写入 X、S 或 G。
                        ha='center', va='center',  # 设置水平和垂直居中。
                        fontsize=13, fontweight='bold',  # 设置文字大小和粗细。
                        color=label_colors[v])  # 设置文字颜色。

    ax.set_xticks([])  # 隐藏横轴刻度。
    ax.set_yticks([])  # 隐藏纵轴刻度。


def plot_grid_result(env, trainer, save_path=None):  # 输入：环境、训练器、可选保存路径；输出：None，显示并可保存图像。
    path, actions, reached = trainer.get_policy_path()  # 获取贪心策略生成的路径、动作序列和成功标记。
    value_map = trainer.get_value_map()  # 获取每个格子的价值估计。
    policy_map = trainer.get_policy_map()  # 获取每个格子的贪心动作。
    n = env.grid_size  # 读取网格边长。

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))  # 创建一行三列子图，分别展示路径、策略和价值。
    tag = "OK" if reached else "FAIL"  # 根据是否到达终点生成结果标签。
    fig.suptitle(f'Result: {tag} ({len(path)-1} steps)', fontsize=13, fontweight='bold')  # 设置总标题并显示步数。

    # --- Path ---
    ax = axes[0]  # 选择第一个子图，用于绘制路径。
    _draw_grid(ax, env, 'Learned Path')  # 绘制基础网格背景。
    if len(path) > 1:  # 如果路径至少包含起点和一个后续点。
        cc = [p[1] + 0.5 for p in path]  # 将路径列坐标转换为格子中心横坐标。
        rr = [p[0] + 0.5 for p in path]  # 将路径行坐标转换为格子中心纵坐标。
        ax.plot(cc, rr, '-o', color='tomato', lw=2.5, ms=6,  # 绘制路径折线和节点圆点。
                markerfacecolor='orangered', markeredgecolor='white', zorder=5)  # 设置节点颜色、边框和层级。

    # --- Policy ---
    ax = axes[1]  # 选择第二个子图，用于绘制策略箭头。
    _draw_grid(ax, env, 'Policy Map')  # 绘制基础网格背景。
    arrow_dx = {0: 0, 1: 0, 2: -0.3, 3: 0.3}  # 定义各动作箭头在横向上的终点偏移。
    arrow_dy = {0: -0.3, 1: 0.3, 2: 0, 3: 0}  # 定义各动作箭头在纵向上的终点偏移。
    for r in range(n):  # 遍历策略图每一行。
        for c in range(n):  # 遍历策略图每一列。
            if (r, c) in env.obstacles or (r, c) == env.goal:  # 障碍物和目标点不需要画动作箭头。
                continue  # 跳过当前格子。
            a = policy_map[r, c]  # 读取当前格子的贪心动作编号。
            ax.annotate('', xy=(c + 0.5 + arrow_dx[a], r + 0.5 + arrow_dy[a]),  # 设置箭头终点。
                        xytext=(c + 0.5, r + 0.5),  # 设置箭头起点为格子中心。
                        arrowprops=dict(arrowstyle='->', color='#333', lw=2))  # 设置箭头样式、颜色和线宽。

    # --- Value ---
    ax = axes[2]  # 选择第三个子图，用于绘制价值热力图。
    masked = value_map.copy().astype(float)  # 复制价值地图并转换为 float，便于写入 NaN。
    for obs in env.obstacles:  # 遍历所有障碍物坐标。
        masked[obs] = np.nan  # 将障碍物位置设为 NaN，使热力图不按普通价值渲染。
    im = ax.imshow(masked, cmap='YlOrRd', interpolation='nearest')  # 绘制价值热力图。
    ax.set_title('Value Map', fontsize=11)  # 设置价值图标题。
    for r in range(n):  # 遍历每一行。
        for c in range(n):  # 遍历每一列。
            if (r, c) not in env.obstacles:  # 非障碍物格子才显示数值。
                ax.text(c, r, f'{value_map[r, c]:.2f}',  # 在格子中心写入保留两位小数的价值。
                        ha='center', va='center', fontsize=8)  # 设置文字居中和字号。
    for obs in env.obstacles:  # 再次遍历障碍物，用深色矩形覆盖障碍区域。
        rect = patches.Rectangle((obs[1] - 0.5, obs[0] - 0.5), 1, 1,  # 创建以热力图坐标对齐的障碍物矩形。
                                  facecolor='#444', edgecolor='#888')  # 设置障碍物颜色和边框。
        ax.add_patch(rect)  # 将障碍物矩形添加到价值图。
    ax.set_xticks([])  # 隐藏横轴刻度。
    ax.set_yticks([])  # 隐藏纵轴刻度。
    fig.colorbar(im, ax=ax, shrink=0.8)  # 给价值热力图添加颜色条。

    plt.tight_layout()  # 自动调整布局。
    if save_path:  # 如果提供了保存路径。
        plt.savefig(save_path, dpi=150, bbox_inches='tight')  # 保存综合结果图。
    plt.show()  # 显示图像窗口。


def plot_trajectory_frames(env, trainer, save_path=None):  # 输入：环境、训练器、可选保存路径；输出：None，显示并可保存图像。
    path, _, reached = trainer.get_policy_path()  # 获取路径和成功标记；动作序列在这里不需要所以用 _ 忽略。

    num = min(len(path), 10)  # 最多展示 10 帧，路径更短时按实际长度展示。
    indices = np.linspace(0, len(path) - 1, num, dtype=int)  # 在整条路径上均匀抽取要展示的时间索引。
    cols_n = min(num, 5)  # 每行最多放 5 个子图。
    rows_n = max(1, (num + cols_n - 1) // cols_n)  # 根据帧数计算需要的行数，向上取整。

    fig, axes = plt.subplots(rows_n, cols_n, figsize=(cols_n * 2.5, rows_n * 2.5))  # 创建轨迹帧子图网格。
    fig.suptitle('Agent Trajectory', fontsize=12, fontweight='bold')  # 设置整张轨迹图标题。
    axes = np.atleast_2d(axes).flatten()  # 将 axes 统一展平成一维数组，兼容单行或单列情况。

    for i, ax in enumerate(axes):  # 遍历每个子图位置及其索引。
        if i < num:  # 如果当前子图对应一个实际轨迹帧。
            idx = indices[i]  # 取出当前帧对应的路径时间索引。
            _draw_grid(ax, env, f't={idx}')  # 绘制该帧的网格背景并标注时间。
            pr, pc = path[idx]  # 读取该时间点智能体所在行列坐标。
            c = patches.Circle((pc + 0.5, pr + 0.5), 0.3,  # 创建位于格子中心的圆形智能体。
                                fc='orangered', ec='white', lw=1.5, zorder=10)  # 设置圆形填充色、边框、线宽和层级。
            ax.add_patch(c)  # 将智能体圆形添加到当前子图。
        else:  # 如果子图数量多于实际帧数。
            ax.axis('off')  # 关闭多余子图坐标轴，避免显示空白坐标。

    plt.tight_layout()  # 自动调整子图间距。
    if save_path:  # 如果调用者提供了保存路径。
        plt.savefig(save_path, dpi=150, bbox_inches='tight')  # 保存轨迹分帧图片。
    plt.show()  # 显示图像窗口。
