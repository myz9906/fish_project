# train.py
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.monitor import Monitor


# 导入你的模块
from env_RL import CustomFishEnv
from planner_RL import TrajectoryPlanner
from dynamics_models import LearnedDynamicsModel # 或者 BioPDDynamicsModel 等

import os

# 你的模型路径 (f_fw)
DYNAMICS_MODEL_PATH = 'DynamicsModel_without_theta.pth'

# --- 1. SB3 并行环境所需的辅助函数 ---
def make_env(rank: int, seed: int = 0, render_mode: str = None):
    """
    SB3 SubprocVecEnv 需要一个返回 env 实例的 'thunk' (函数)。
    """
    def _init():
        # --- 在每个子进程中单独初始化所有模块 ---
        
        device = 'cpu' # 关键：SB3 PPO 在 CPU 上跑采样
        dt = 0.01
        max_steps = 500 # M 字母轨迹的步数 没有修改字母大小时候的情况

        # max_steps = 100

        
        # a) 初始化动力学模型 (物理引擎)
        # !! 确保你的模型加载函数 (load_dynamics_model) 
        # !! 和 sim.py 可以在子进程中被正确导入
        dynamics_model = LearnedDynamicsModel(DYNAMICS_MODEL_PATH, device=device)
        
        # b) 初始化规划器 (导航)
        planner = TrajectoryPlanner(
            shape='M',
            H=max_steps,
            dt=dt,
            device=device
        )
        
        # c) 初始化环境 (世界)
        env = CustomFishEnv(
                    dynamics_model=dynamics_model,
                    planner=planner,
                    dt=dt,
                    max_episode_steps=max_steps,
                    device=device,
                    reward_weights={'tracking': 20.0, 'smoothing': 0.1},    # dt =0.1 时， reward 5.0, 0.1; dt =0.01 时， reward 10.0, 0.1 , smoothing 的reward不宜太大，  应该在0.1以下
                    # vvvvvvvv---- MODIFIED HERE ----vvvvvvvv
                    render_mode=render_mode  # <-- 将参数传递给 CustomFishEnv
                    # ^^^^^^^^^^---- MODIFIED HERE ----^^^^^^^^^^
                )

        # --- 2. 在这里添加 Monitor 包装器 ---
        # Monitor 会自动记录 ep_reward 和 ep_length
        env = Monitor(env)
        
        env.reset(seed=seed + rank)
        return env
        
    set_random_seed(seed)
    return _init

# --- 2. 主训练脚本 ---
if __name__ == "__main__":
    
    # a) 设置 CPU 并行数

    # 获取你电脑的“逻辑”核心数
    total_cores = os.cpu_count()
    num_cpu = max(1, total_cores - 2) 

    print(f"检测到 {total_cores} 个核心, 将使用 {num_cpu} 个并行环境...")
    vec_env = SubprocVecEnv([make_env(i) for i in range(num_cpu)])



    # (注意：它不是 SubprocVecEnv 的一部分, 它是全新的)
    # 我们调用 make_env(rank=99)() 来获取一个纯粹的 env 实例
    eval_env = make_env(rank=99, seed=42, render_mode="human")() 


    # --- 2. 创建评估回调 ---
    # 你的 max_episode_steps 是 1000
    # "每100个episode" 大约是 100 * 1000 = 100,000 步
    eval_callback = EvalCallback(
        eval_env,
        n_eval_episodes=1,         # 每次评估只跑 1 个 episode
        eval_freq=250_00,         # 每 50,00 步 (总步数) 运行一次评估，计算方式是根据单个episode 的步数* 期望过多少episode 之后再渲染 每100个episode" 大约是 100 * 500 = 50,000 步
        deterministic=True,        # 评估时使用确定性动作
        render=True                # <-- 魔法在这里：告诉它在评估时调用 render()
    )

        # --- 3. 创建 Checkpoint 回调 (用于定期保存) ---
    # 每 1,000,000 步保存一个模型
    # 注意: save_freq 必须是 n_steps (2048) * n_envs (30) 的倍数
    # 我们这里设置为 1_024_000 步 (约 1M, 是 2048*30*16.6)
    # 让我们设置为一个更精确的倍数： (2048 * 30) * 17 ≈ 1,044,480

    # 简单的做法是：让 save_freq 等于 eval_freq * n_envs
    # (注意：这个 save_freq 是指 *总步数*, 而不是 eval_freq)
    # 我们就设为每 1,000,000 步保存一次吧, SB3 会自动取整
    checkpoint_callback = CheckpointCallback(
    save_freq=1_00_00, # 每 10 万总步数保存一次
    save_path='./checkpoints/',
    name_prefix='rl_model'
    )

    # --- 4. 将两个回调合并 ---
    callback_list = CallbackList([eval_callback, checkpoint_callback])

    # b) 初始化 PPO 模型
    # device='cpu' 是推荐的，因为采样是 CPU 瓶颈
    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        device="cpu", 
        n_steps=2048,           # 每个 CPU 采样 2048 步后更新
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        tensorboard_log="./ppo_tensorboard/"
    )

    # c) 开始训练
    print("开始训练 PPO...")
    model.learn(total_timesteps=10_000_000, callback=callback_list) # 训练 10_000_000 steps 无法用于 VR 设备的小尺度环境，扩大1倍看看
    print("训练完成！")

    # d) 保存模型
    model_path = "ppo_virtual_fish.zip"  # model.save() 保存的是**“整个模型”**，而不仅仅是神经网络的权重
    model.save(model_path)
    print(f"模型已保存到 {model_path}")

    vec_env.close()