# dynamics_models.py
import torch, math
from model_utils import load_dynamics_model
from sim import step_dynamics, step_dynamics_without_theta  # 原来用于 NN 的推进函数

class BaseDynamicsModel:
    """
    统一接口：给定当前 leader/follower 状态 + action，返回下一步状态
    """
    def step(self, s_v: torch.Tensor, s_r: torch.Tensor,
             a_v: torch.Tensor, dt: float):
        """
        输入:
          s_v: 虚拟鱼状态 (5,)
          s_r: 真实鱼状态 (5,)
          a_v: 虚拟鱼动作 (2,)
          dt:  时间步长
        返回:
          new_s_v, new_s_r: 两个 (5,) 张量
        """
        raise NotImplementedError


class LearnedDynamicsModel(BaseDynamicsModel):
    """ 原来加载 .pt 模型 的实现 """
    def __init__(self, model_path: str, device: str = 'cpu'):
        self.device = device
        self.model  = load_dynamics_model(model_path, device=device)
        self.model.eval()

    def step(self, s_v, s_r, a_v, dt):
        # 直接调用原来的 step_dynamics
        return step_dynamics_without_theta(s_v, s_r, a_v, self.model, dt)


class BioPDDynamicsModel(BaseDynamicsModel):
    """
    纯解析控制律 BioPD：
      v = - (Kp * e + Kd * de) * exp(-e^2/(2 r^2))
      如果超出 cutoff (|e|>r)，则该维度速度置 0
    """
    def __init__(self, Kp, Kd, rx, ry, device='cpu', dtype=torch.float32):
        self.Kp, self.Kd = Kp, Kd
        self.rx, self.ry = rx, ry
        # 存成 Tensor，确保它也在计算图里传播
        self.prev_xe = torch.zeros(1, device=device, dtype=dtype)
        self.prev_ye = torch.zeros(1, device=device, dtype=dtype)

    def step(self, s_v, s_r, a_v, dt):
        # —— 1) 更新 leader —— #
        sv = s_v.clone()
        vx, vy = a_v[0], a_v[1]
        sv[2], sv[3] = vx, vy
        sv[4] = torch.atan2(vy, vx)
        sv[0:2] = sv[0:2] + sv[2:4] * dt

        # —— 2) 解析 BioPD，用纯 Tensor 操作 —— #
        # 误差 e = follower_pos - leader_pos
        xe = s_r[0] - sv[0]    # Tensor
        ye = s_r[1] - sv[1]

        # 误差导数 de = (e - prev_e)/dt
        dxe = (xe - self.prev_xe) / dt
        dye = (ye - self.prev_ye) / dt

        # 更新 prev_e （注意，不要.detach()，让梯度穿过时序）
        self.prev_xe = xe
        self.prev_ye = ye

        # 速度映射：v = -(Kp*e + Kd*de) * exp(-e^2/(2 r^2))
        vx_r = -(self.Kp * xe + self.Kd * dxe) * torch.exp(-xe**2 / (2 * self.rx**2))
        vy_r = -(self.Kp * ye + self.Kd * dye) * torch.exp(-ye**2 / (2 * self.ry**2))

        # cutoff 用 where 保持可微分
        vx_r = torch.where(xe.abs() > self.rx,
                           torch.zeros_like(vx_r),
                           vx_r)
        vy_r = torch.where(ye.abs() > self.ry,
                           torch.zeros_like(vy_r),
                           vy_r)

        # 更新 follower 状态
        sr = s_r.clone()
        sr[2], sr[3] = vx_r, vy_r
        sr[4] = torch.atan2(vy_r, vx_r)
        sr[0:2] = sr[0:2] + torch.stack([vx_r, vy_r]) * dt

        return sv, sr
    
class LinearDynamicsModel(BaseDynamicsModel):
    """
    纯线性：leader 跟 follower 同步按 a_v 推进
    s = [x,y,vx,vy,θ]，θ 始终不变
    """
    def step(self, s_v, s_r, a_v, dt):
        # leader
        new_pos = s_v[:2] + a_v * dt         # (2,)
        new_v   = a_v                        # (2,)
        theta   = s_v[4]                     # 保持不变
        sv = torch.cat([new_pos, new_v, theta.unsqueeze(0)], dim=0)

        # follower 完全跟着 leader
        sr = sv.clone()
        return sv, sr