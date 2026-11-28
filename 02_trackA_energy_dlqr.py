import numpy as np
import mujoco
import imageio.v2 as imageio
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from scipy.linalg import expm, solve_discrete_are
from custom_swingup_env import CustomSwingUpEnv


def add_hud_banner(frame, title, subtitle, color_rgb=(20, 30, 48), bar_val=0.0):
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    h, w = frame.shape[:2]
    draw.rectangle([0, 0, w, 46], fill=(*color_rgb, 215))
    draw.text((14, 7), title, fill=(255, 255, 255, 255))
    draw.text((14, 26), subtitle, fill=(215, 232, 255, 255))
    bx0, bx1, by0, by1 = w - 175, w - 16, 15, 31
    mid = (bx0 + bx1) // 2
    draw.rectangle([bx0, by0, bx1, by1], outline=(200, 210, 225, 220), width=1)
    draw.line([(mid, by0), (mid, by1)], fill=(255, 255, 255, 210), width=1)
    fill_x = int(mid + np.clip(bar_val, -1.0, 1.0) * (bx1 - bx0) / 2)
    x_l, x_r = min(mid, fill_x), max(mid, fill_x)
    bar_c = (75, 225, 130, 235) if abs(bar_val) < 0.85 else (255, 95, 85, 235)
    if x_r > x_l:
        draw.rectangle([x_l, by0 + 2, x_r, by1 - 2], fill=bar_c)
    return np.asarray(img)


class EnergySwingUpDLQR:
    """赛道 A 混合控制器：带阻尼裕度的能量塑形摆起 + 顶点 ZOH 离散 LQR 稳摆"""

    def __init__(self, env: CustomSwingUpEnv, ke=0.80, kx=0.50, kv=0.60, e_target=0.70):
        self.ke = ke
        self.kx = kx
        self.kv = kv
        self.e_target = e_target
        self.dt = env.dt

        m_pole = float(env.model.body_mass[2])
        lc = float(env.model.body_ipos[2][2])
        Ic = float(env.model.body_inertia[2][1])
        self.I_pivot = Ic + m_pole * (lc ** 2)
        self.mgl = m_pole * abs(env.base_gravity) * lc

        A_c, B_c = self._linearize_upright(env)
        aug = np.zeros((5, 5))
        aug[:4, :4] = A_c * self.dt
        aug[:4, 4:5] = B_c * self.dt
        E = expm(aug)
        A_d, B_d = E[:4, :4], E[:4, 4:5]

        Q = np.diag([3.0, 30.0, 1.2, 2.5])
        R = np.array([[0.6]])
        P = solve_discrete_are(A_d, B_d, Q, R)
        self.K = np.linalg.inv(R + B_d.T @ P @ B_d) @ (B_d.T @ P @ A_d)
        self.in_lqr_mode = False
        eig = np.abs(np.linalg.eigvals(A_d - B_d @ self.K))
        print("Track A 顶点 DLQR 增益 K =", np.round(self.K, 3), "| 闭环离散极点 |lambda| =", np.round(eig, 3))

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
        # 带迟滞的模式切换：进入顶点捕获区切 DLQR，大幅偏离才退回摆起
        if not self.in_lqr_mode and abs(theta) < 0.42 and abs(thd) < 4.5:
            self.in_lqr_mode = True
        elif self.in_lqr_mode and abs(theta) > 0.80:
            self.in_lqr_mode = False

        if self.in_lqr_mode:
            u = float((-self.K @ state)[0])
        else:
            # 目标能量略大于 0（e_target）以补偿关节阻尼与小车回中损耗，确保利落冲进顶点捕获区
            E_err = self.energy(theta, thd) - self.e_target
            if abs(thd) < 0.08 and abs(abs(theta) - np.pi) < 0.20:
                u = 0.75
            else:
                pump = self.ke * E_err * np.tanh(3.0 * thd * np.cos(theta))
                u = float(pump - self.kx * x - self.kv * xd)

        return np.array([np.clip(u, -1.0, 1.0)], dtype=np.float32)


if __name__ == "__main__":
    env = CustomSwingUpEnv(render_mode="rgb_array", max_steps=350)
    ctrl = EnergySwingUpDLQR(env)
    obs, _ = env.reset(seed=42, options={"init_theta": np.pi})
    ctrl.reset()

    frames, thetas, energies, actions, modes, xs = [], [], [], [], [], []
    for step in range(350):
        st = env.get_state()
        act = ctrl.act(st)
        E_val = ctrl.energy(st[1], st[3])
        mode_str = "DLQR LOCKED" if ctrl.in_lqr_mode else "ENERGY SWING-UP"
        c_rgb = (18, 78, 54) if ctrl.in_lqr_mode else (30, 44, 72)
        frame = add_hud_banner(
            env.render(),
            f"Track A | Energy Shaping + ZOH DLQR   [{mode_str}]",
            f"t={step*0.02:4.2f}s | theta={np.degrees(st[1]):+6.1f} deg | x={st[0]:+5.2f} m | E={E_val:+5.2f} J | u={act[0]:+5.2f}",
            color_rgb=c_rgb,
            bar_val=float(act[0]),
        )
        frames.append(frame)

        obs, rew, term, trunc, info = env.step(act)
        thetas.append(st[1]); energies.append(E_val); actions.append(float(act[0]))
        modes.append(1 if ctrl.in_lqr_mode else 0); xs.append(st[0])
        if term or trunc:
            break

    env.close()
    imageio.mimsave("trackA_energy_dlqr.mp4", frames, fps=50, macro_block_size=1)
    lock_steps = [i for i, m in enumerate(modes) if m == 1]
    lock_t = lock_steps[0] * 0.02 if lock_steps else -1
    print(f"Energy+DLQR 完成！首次切入 DLQR 耗时: {lock_t:.2f}s | DLQR 锁定步数: {sum(modes)}/350 | 最终偏角: {thetas[-1]:.4f} rad | max|x|={max(abs(v) for v in xs):.2f}m")

    t_axis = np.arange(len(thetas)) * 0.02
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.2), sharex=True)
    axes[0].plot(t_axis, thetas, lw=2, label="Pole Angle theta (rad)")
    axes[0].axhline(0, color="gray", ls="--", lw=0.8)
    axes[0].set_ylabel("theta (rad)")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(t_axis, energies, color="#ff7f0e", lw=2, label="Mechanical Energy E (target = 0 J)")
    axes[1].axhline(0, color="gray", ls="--", lw=0.8)
    axes[1].set_ylabel("Energy (J)")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    axes[2].plot(t_axis, actions, color="#2ca02c", lw=1.6, label="Control u")
    axes[2].fill_between(t_axis, -1, 1, where=np.array(modes) == 1, color="gold", alpha=0.22, label="DLQR Locked Mode")
    axes[2].set_ylabel("u"); axes[2].set_xlabel("Time (s)")
    axes[2].legend(); axes[2].grid(True, alpha=0.3)
    plt.suptitle("Track A: Energy Shaping + ZOH DLQR Swing-Up & Stabilization")
    plt.tight_layout()
    plt.savefig("trackA_energy_dlqr_curve.png", dpi=180)
    plt.close()
