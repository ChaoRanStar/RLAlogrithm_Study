from environment import GridEnv  # 导入网格环境类，用于创建寻路任务。
from trainer import Trainer  # 导入训练器类，用于训练 Actor-Critic 模型。
from visualizer import plot_training_curves, plot_grid_result, plot_trajectory_frames  # 导入三个可视化函数。


def main():  # 输入：无；输出：None，执行完整训练和可视化流程。
    env = GridEnv(  # 创建 5x5 网格环境实例。
        grid_size=5,  # 设置网格边长为 5。
        obstacles=[(1, 1), (2, 2), (3, 1), (1, 3)],  # 设置障碍物坐标列表。
        start=(0, 0),  # 设置起点坐标。
        goal=(4, 4),  # 设置终点坐标。
    )  # 环境创建结束。

    print("=" * 50)  # 打印分隔线，使控制台输出更清晰。
    print("  Actor-Critic 5x5 Grid Pathfinding")  # 打印项目标题。
    print("=" * 50)  # 打印分隔线。
    print(f"  Start={env.start}  Goal={env.goal}")  # 打印起点和终点。
    print(f"  Obstacles={sorted(env.obstacles)}")  # 打印排序后的障碍物坐标。
    print("=" * 50)  # 打印分隔线。

    trainer = Trainer(  # 创建训练器实例。
        env,  # 传入要训练的环境。
        lr=5e-4,  # 设置学习率。
        gamma=0.99,  # 设置折扣因子，使未来奖励影响当前决策。
        entropy_coef=0.05,  # 设置熵系数，增强训练早期探索。
        value_coef=0.5,  # 设置价值损失权重。
    )  # 训练器创建结束。
    trainer.train(num_episodes=5000, verbose_every=500)  # 开始训练，最多 5000 回合，每 500 回合打印一次。

    path, actions, reached = trainer.get_policy_path()  # 使用训练后的贪心策略生成路径、动作序列和成功标记。
    print("\n" + "=" * 50)  # 换行并打印分隔线。
    status = "REACHED GOAL" if reached else "FAILED"  # 根据是否到达终点生成状态文本。
    print(f"  {status}")  # 打印最终状态。
    print(f"  Path ({len(path)-1} steps): {path}")  # 打印路径及动作步数。
    s = ' -> '.join(GridEnv.ACTION_NAMES[a] for a in actions)  # 将动作编号转换为 U/D/L/R 字符串并连接。
    print(f"  Actions: {s}")  # 打印动作序列。
    print("=" * 50)  # 打印分隔线。

    plot_training_curves(trainer, save_path='training_curves.png')  # 绘制并保存训练曲线图片。
    plot_grid_result(env, trainer, save_path='grid_result.png')  # 绘制并保存路径、策略和价值图。
    plot_trajectory_frames(env, trainer, save_path='trajectory.png')  # 绘制并保存轨迹分帧图。


if __name__ == '__main__':  # 当该文件被直接运行，而不是被其他文件导入时。
    main()  # 调用程序入口函数。
