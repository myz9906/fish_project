# test_model.py
import time
import torch
from stable_baselines3 import PPO

# 关键：我们要复用 train.py 里的 make_env 工厂函数
# 确保 train.py 里的 make_env, CustomFishEnv, TrajectoryPlanner, 
# LearnedDynamicsModel 都可以被这个脚本导入
from train import make_env 

# --- 1. 配置 ---
MODEL_PATH = "ppo_virtual_fish.zip"
# MODEL_PATH_PROCESS = "checkpoints/sin_curve/rl_model_9900000_steps.zip"
MODEL_PATH_PROCESS = "checkpoints/rl_model_9900000_steps.zip"

NUM_EPISODES_TO_TEST = 1 # 你想看几局回放

print("开始加载模型...")
# 加载模型时，SB3 会自动读取 .zip 包里保存的超参数
model = PPO.load(MODEL_PATH_PROCESS)
print("模型加载成功！")

# --- 2. 创建一个用于测试和渲染的 *单独* 环境 ---
# 我们复用 make_env 工厂，并传入 render_mode="human"
# 这和 EvalCallback 做的完全一样
print("创建测试环境 (render_mode='human')...")
test_env = make_env(rank=0, seed=123, render_mode="human")()

# --- 3. 运行测试回放 ---
for i in range(NUM_EPISODES_TO_TEST):
    print(f"--- 开始第 {i+1} / {NUM_EPISODES_TO_TEST} 局回放 ---")
    
    # 重置环境，获取第一个观测
    obs, info = test_env.reset()
    
    terminated = False
    truncated = False
    total_reward = 0
    
    # 循环直到这一局游戏结束
    while not terminated and not truncated:
        
        # --- 关键：使用 model.predict() ---
        # deterministic=True: 
        # 关闭PPO的“探索噪声”，让 AI 总是执行它认为“最优”的动作。
        # 这是我们之前讨论过的，在“推理/测试”时的标准做法。
        action, _states = model.predict(obs, deterministic=True)
        
        # 环境前进一步
        obs, reward, terminated, truncated, info = test_env.step(action)
        
        total_reward += reward
        
        # --- 关键：调用 render() ---
        # 因为在 make_env 时设置了 render_mode="human"
        # 这一行会弹出 matplotlib 窗口并刷新
        test_env.render()
        
        # 你可以加一个小延迟，让肉眼能看清
        # time.sleep(0.01) 

    print(f"--- 第 {i+1} 局结束 ---")
    print(f"本局总奖励 (Total Reward): {total_reward:.2f}")
    time.sleep(1) # 在两局之间停顿1秒

print("所有回放测试完成。")
test_env.close()