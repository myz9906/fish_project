import os
import torch
import numpy as np  # MOD: import numpy for traj slicing
from config import get_args
from replay_buffer import ReplayBuffer
from env import FishEnv
from planner import LetterPlanner, ActionPlanner
from agent import DDPGAgent, CQLDDPGAgent, BCQDDPGAgent
from utils import OrnsteinUhlenbeckNoise
from torch.utils.tensorboard import SummaryWriter

def main():
    args = get_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # Create directories
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('logs', exist_ok=True)

    # Initialize Dynamic Model path assumed pretrained
    dynamics_model_path = args.dynamics_model_path

    # Initialize Planners
    letter_planner = LetterPlanner(letter=args.letter,
                                   total_steps=args.planner_steps,
                                   dt=1/30.)
    action_planner = ActionPlanner(model_path=dynamics_model_path,
                                   device=device,
                                   horizon=20,
                                   pop_size=300,
                                   elite_frac=0.2,
                                   iterations=5,
                                   dt=1/30.)

    # Initialize Environment
    env = FishEnv(dynamics_model_path, letter_planner, device=device)

    # Replay Buffer
    buffer = ReplayBuffer(capacity=args.buffer_size)

    # State & Action dimensions (14 dims includes planner targets)
    state_dim  = 14
    action_dim = 2

    # Initialize Agent based on algorithm
    if args.algorithm == 'DDPG':
        agent = DDPGAgent(state_dim, action_dim, args)
    elif args.algorithm == 'CQL-DDPG':
        agent = CQLDDPGAgent(state_dim, action_dim, args)
    else:  # BCQ-DDPG
        agent = BCQDDPGAgent(state_dim, action_dim, args)

    writer = SummaryWriter(log_dir=os.path.join('logs', args.algorithm))

    total_steps = 0
    for ep in range(1, args.total_episodes + 1):
        # Reset env without a_plan (we will plan every step)
        obs = env.reset()  # planner的 reset 和 step是在fish_env里完成的
        agent.noise.reset()
        ep_reward = 0

        for t in range(args.env_max_steps):
            # 1) Get current state and planner target

            x_t, y_t, vx_t, vy_t = letter_planner.get_target(obs.cpu().numpy())
            state = torch.cat([
                obs.cpu(),
                torch.tensor([x_t, y_t, vx_t, vy_t])   # 这个部分相当于是obs中字母的轨迹
            ]).numpy()

            print("x_t", x_t)
            print("y_t", y_t)

            # 2) MOD: per-step CEM planning for inverse design
            #    extract future H targets from letter_planner.traj
            # ---- MOD: 每步先把 origin 设置为当前真实鱼位置 ----

            x_r, y_r = obs.cpu().numpy()[5:7]
            letter_planner.origin = (x_r, y_r)
            # 然后一次性取未来 H 步的平移后目标
            traj_target = letter_planner.get_future_targets(action_planner.H)

            # Plan baseline action a0 to move real fish toward these future targets
            a0, _ = action_planner.plan(env.s_v, env.s_r, traj_target)
            baseline = a0  # a0 是 NumPy array, shape (2,)


            # # 3) Agent outputs residual action
            a_res = agent.select_action(state, noise=True)


            # Combine baseline and residual
            a = baseline + a_res

            # Convert to torch.Tensor once before env.step
            action = torch.tensor(a, device=device, dtype=torch.float32)

            # print("action[0]", action[0])
            # print("action[1]", action[1])

            # 4) Step environment
            next_obs, r, done, _ = env.step(action) # 这里这个a 在env 里面是作为速度分量来使用的

            # 5) Compute next state for buffer
            x_t2, y_t2, v_t2, theta_t2 = letter_planner.get_target(next_obs.cpu().numpy())
            next_state = torch.cat([
                next_obs.cpu(),
                torch.tensor([x_t2, y_t2, v_t2, theta_t2])
            ]).numpy()

            # 6) Store transition
            buffer.add(state, a_res, r, next_state, float(done))
            obs = next_obs
            ep_reward += r
            total_steps += 1

            # 7) Agent update
            if len(buffer) > args.batch_size:
                batch = buffer.sample(args.batch_size)
                batch['s']  = batch['s'].to(device)
                batch['a']  = batch['a'].to(device)
                batch['r']  = batch['r'].to(device)
                batch['s2'] = batch['s2'].to(device)
                batch['d']  = batch['d'].to(device)
                agent.update(batch)

            if done:
                break

        print("Episodes %i-%i of %i" % (ep,
                                        ep + 1,
                                        args.total_episodes))
        print("reward", ep_reward)

        if ep % 50 == 0:
            env.render()

        writer.add_scalar('Episode Reward', ep_reward, ep)

        # Evaluation (no noise)
        # if ep % args.eval_interval == 0:
        #     eval_reward = evaluate(env, agent, letter_planner, device)
        #     writer.add_scalar('Eval Reward', eval_reward, ep)

        # Checkpoint
        if ep % args.save_interval == 0:
            save_path = os.path.join('checkpoints', f'{args.algorithm}_ep{ep}.pth')
            torch.save(agent.actor.state_dict(), save_path)

    writer.close()

def evaluate(env, agent, planner, device):
    eval_episodes = 5
    total_r = 0
    for _ in range(eval_episodes):
        obs = env.reset()
        ep_r = 0
        for _ in range(env.max_steps):
            x_t, y_t, v_t, theta_t = planner.get_target(obs.cpu().numpy())
            state = torch.cat([
                obs.cpu(),
                torch.tensor([x_t, y_t, v_t, theta_t])
            ]).numpy()
            a = agent.select_action(state, noise=False)
            obs, r, done, _ = env.step(a)
            ep_r += r
            if done:
                break
        total_r += ep_r
    return total_r / eval_episodes

if __name__ == '__main__':
    main()