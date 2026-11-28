import numpy as np
import mujoco
import imageio
import matplotlib.pyplot as plt
from scipy.linalg import expm, solve_discrete_are
from custom_swingup_env import CustomSwingUpEnv, wrap_angle
class EnergySwingUpDLQR:
    """赛道 A 混合控制器：能量塑形摆起（Energy Shaping） + 顶点 ZOH 离散 LQR 稳摆"""
    def __init__(self, env: CustomSwingUpEnv, ke=2.6, kx=0.75, kv=0.85):
        self.ke = ke
        self.kx = kx
        self.kv = kv
        self.dt = env.dt
        # 从 MuJoCo 真实模型提取等效摆杆参数（供能量计算）
        m_pole = float(env.model.body_mass[2])
        lc = float(env.model.body_ipos[2][2])
        Ic = float(env.model.body_inertia[2][1])
        self.I_pivot = Ic + m_pole * (lc ** 2)
        self.mgl = m_pole * abs(env.base_gravity) * lc
        # 在顶点平衡点 (x=0, theta=0) 做精确线性化 + ZOH 离散化 + DARE
        A_c, B_c = self._linearize_upright(env)
        aug = np.zeros((5, 5))
        aug[:4, :4] = A_c * self.dt
        aug[:4, 4:5] = B_c * self.dt
        E = expm(aug)
        A_d, B_d = E[:4, :4], E[:4, 4:5]
        Q = np.diag([2.5, 25.0, 1.0, 2.0])
        R = np.array([[0.8]])
        P = solve_discrete_are(A_d, B_d, Q, R)
        self.K = np.linalg.inv(R + B_d.T @ P @ B_d) @ (B_d.T @ P @ A_d)
        self.in_lqr_mode = False
        print("Track A 顶点 DLQR 增益 K =", np.round(self.K, 3))
    @staticmethod
    def _linearize_upright(env):
        m = env.model
        d = mujoco.MjData(m)
        def f(state, u):
            d.qpos[:] = state[:2]
            d.qvel[:] = state[2:]
            d.ctrl[0] = u
            mujoco.mj_forward(m, d)
            return np.concatenate([d.qvel, d.qacc])
        x0 = np.zeros(4)
        eps = 1e-6
        A = np.zeros((4, 4))
        B = np.zeros((4, 1))
        for i in range(4):
            dx = np.zeros(4)
            dx[i] = eps
            A[:, i] = (f(x0 + dx, 0.0) - f(x0 - dx, 0.0)) / (2 * eps)
        B[:, 0] = (f(x0, eps) - f(x0, -eps)) / (2 * eps)
        return A, B
    def reset(self):
        self.in_lqr_mode = False
    def energy(self, theta, theta_dot):
        # 顶点 (theta=0, theta_dot=0) 处能量为 0；自然下垂 (theta=pi) 处能量为 -2*mgl
        return 0.5 * self.I_pivot * (theta_dot ** 2) + self.mgl * (np.cos(theta) - 1.0)
    def act(self, state):
        x, theta, xd, thd = state
        # 带迟滞（Hysteresis）的模式切换：进入捕获区切 DLQR，大幅偏离才退回摆起
        if not self.in_lqr_mode and abs(theta) < 0.30 and abs(thd) < 2.8:
            self.in_lqr_mode = True
        elif self.in_lqr_mode and abs(theta) > 0.65:
            self.in_lqr_mode = False
        if self.in_lqr_mode:
            u = float((-self.K @ state)[0])
        else:
            E = self.energy(theta, thd)
            # 摆杆刚开始近乎静止时给一个轻微起振踢动
            if abs(thd) < 0.05 and abs(abs(theta) - np.pi) < 0.15:
                u = 0.65
            else:
                # 能量泵浦项：cos(theta)*thd 同相激励 + 小车回中阻尼防撞墙
                pump = self.ke * E * np.sign(thd * np.cos(theta))
                u = float(pump - self.kx * x - self.kv * xd)
        return np.array([np.clip(u, -1.0, 1.0)], dtype=np.float32)
if __name__ == "__main__":
    env = CustomSwingUpEnv(render_mode="rgb_array", max_steps=400)
    ctrl = EnergySwingUpDLQR(env)
    obs, _ = env.reset(seed=42)
    ctrl.reset()
    frames, thetas, energies, actions, modes = [], [], [], [], []
    for step in range(400):
        frames.append(env.render())
        st = env.get_state()
        act = ctrl.act(st)
        obs, rew, term, trunc, info = env.step(act)
        thetas.append(st[1])
        energies.append(ctrl.energy(st[1], st[3]))
        actions.append(float(act[0]))
        modes.append(1 if ctrl.in_lqr_mode else 0)
        if term or trunc:
            break
    env.close()
    imageio.mimsave("trackA_energy_dlqr.mp4", frames, fps=50)
    settled_steps = [i for i, th in enumerate(thetas) if abs(th) < 0.10]
    first_t = settled_steps[0] * 0.02 if settled_steps else -1
    print(f"Energy+DLQR 完成！首次进入稳摆区耗时: {first_t:.2f}s | 最终偏角: {thetas[-1]:.4f} rad | 视频: trackA_energy_dlqr.mp4")
    # 保存摆起过程物理曲线（角度 + 机械能 + 切换时刻）
    t_axis = np.arange(len(thetas)) * 0.02
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(t_axis, thetas, lw=2, label="Pole Angle theta (rad)")
    axes[0].axhline(0, color="gray", ls="--", lw=0.8)
    axes[0].set_ylabel("theta (rad)")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(t_axis, energies, color="#ff7f0e", lw=2, label="Mechanical Energy E (target=0)")
    axes[1].axhline(0, color="gray", ls="--", lw=0.8)
    axes[1].set_ylabel("Energy (J)")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    axes[2].plot(t_axis, actions, color="#2ca02c", lw=1.6, label="Control u")
    axes[2].fill_between(t_axis, -1, 1, where=np.array(modes) == 1, color="gold", alpha=0.18, label="DLQR Mode")
    axes[2].set_ylabel("u"); axes[2].set_xlabel("Time (s)")
    axes[2].legend(); axes[2].grid(True, alpha=0.3)
    plt.suptitle("Track A: Energy Shaping + ZOH DLQR Swing-Up & Stabilization")
    plt.tight_layout()
    plt.savefig("trackA_energy_dlqr_curve.png", dpi=180)