import gymnasium as gym
import mujoco
import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm, solve_discrete_are
import osqp
import imageio.v2 as imageio
from importlib import import_module
from double_pendulum_3d_renderer import DoublePendulum3DRenderer

add_hud_banner = import_module("02_trackA_energy_dlqr").add_hud_banner


def get_double_pendulum_discrete_model():
    """提取 MuJoCo InvertedDoublePendulum-v5 在竖直平衡点的精确 6 维离散模型 (A_d, B_d)"""
    env = gym.make("InvertedDoublePendulum-v5")
    m, d = env.unwrapped.model, env.unwrapped.data
    dt = float(env.unwrapped.dt)

    def f(state, u):
        env.unwrapped.set_state(state[:3].copy(), state[3:].copy())
        d.ctrl[0] = u
        mujoco.mj_forward(m, d)
        return np.concatenate([d.qvel, d.qacc])

    x0 = np.zeros(6)
    eps = 1e-6
    A_c = np.zeros((6, 6))
    B_c = np.zeros((6, 1))
    for i in range(6):
        dx = np.zeros(6)
        dx[i] = eps
        A_c[:, i] = (f(x0 + dx, 0.0) - f(x0 - dx, 0.0)) / (2 * eps)
    B_c[:, 0] = (f(x0, eps) - f(x0, -eps)) / (2 * eps)
    env.close()

    aug = np.zeros((7, 7))
    aug[:6, :6] = A_c * dt
    aug[:6, 6:7] = B_c * dt
    E = expm(aug)
    return E[:6, :6], E[:6, 6:7], dt


def obs_to_state6(obs):
    x = float(obs[0])
    th1 = float(np.arctan2(obs[1], obs[3]))
    th2 = float(np.arctan2(obs[2], obs[4]))
    xd, th1d, th2d = float(obs[5]), float(obs[6]), float(obs[7])
    return np.array([x, th1, th2, xd, th1d, th2d], dtype=np.float64)


class DoublePendulumDLQR:
    """二级倒立摆 6 维 ZOH 离散 LQR 控制器"""

    def __init__(self, Q_diag=(2.0, 25.0, 45.0, 1.0, 3.0, 5.0), R_val=1.2, verbose=True):
        self.A_d, self.B_d, self.dt = get_double_pendulum_discrete_model()
        self.Q = np.diag(Q_diag)
        self.R = np.array([[R_val]])
        self.P = solve_discrete_are(self.A_d, self.B_d, self.Q, self.R)
        self.K = np.linalg.inv(self.R + self.B_d.T @ self.P @ self.B_d) @ (self.B_d.T @ self.P @ self.A_d)
        if verbose:
            eigvals = np.linalg.eigvals(self.A_d - self.B_d @ self.K)
            print("二级摆 DLQR K =", np.round(self.K, 3), "| 最大闭环极点模长 =", round(float(np.max(np.abs(eigvals))), 4))

    def reset(self):
        pass

    def act(self, obs):
        x = obs_to_state6(obs)
        u = float((-self.K @ x)[0])
        return np.array([np.clip(u, -1.0, 1.0)], dtype=np.float32)


class DoublePendulumMPC:
    """
    二级倒立摆带显式硬约束线性离散 MPC（OSQP 实时求解）：
    - 预测时域 N=25（前瞻 1.25 秒）
    - 终端代价矩阵取 DARE 解 P，保证闭环稳定
    - 显式约束：执行器推力 |u_t| <= 1.0，小车安全护栏 |x_t| <= x_max (默认 0.65m，3D画面红柱标注)
    """

    def __init__(self, N=25, Q_diag=(2.0, 25.0, 45.0, 1.0, 3.0, 5.0), R_val=1.2, u_max=1.0, x_max=0.65):
        self.A_d, self.B_d, self.dt = get_double_pendulum_discrete_model()
        self.nx, self.nu, self.N = 6, 1, N
        self.x_max = x_max
        Q = np.diag(Q_diag)
        R = np.array([[R_val]])
        P_term = solve_discrete_are(self.A_d, self.B_d, Q, R)
        self.K_fallback = np.linalg.inv(R + self.B_d.T @ P_term @ self.B_d) @ (self.B_d.T @ P_term @ self.A_d)

        P_qp = sp.block_diag(
            [sp.kron(sp.eye(N), sp.csc_matrix(Q)), sp.csc_matrix(P_term), sp.kron(sp.eye(N), sp.csc_matrix(R))],
            format="csc",
        )
        self.q_qp = np.zeros((N + 1) * self.nx + N * self.nu)

        Ax = sp.kron(sp.eye(N + 1), -sp.eye(self.nx)) + sp.kron(sp.eye(N + 1, k=-1), sp.csc_matrix(self.A_d))
        Bu = sp.kron(sp.vstack([sp.csc_matrix((1, N)), sp.eye(N)]), sp.csc_matrix(self.B_d))
        A_eq = sp.hstack([Ax, Bu])

        A_ineq = sp.eye((N + 1) * self.nx + N * self.nu)
        A_all = sp.vstack([A_eq, A_ineq], format="csc")

        xmin = np.array([-x_max, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf])
        xmax = np.array([x_max, np.inf, np.inf, np.inf, np.inf, np.inf])
        self.l_ineq = np.hstack([np.kron(np.ones(N + 1), xmin), np.full(N * self.nu, -u_max)])
        self.u_ineq = np.hstack([np.kron(np.ones(N + 1), xmax), np.full(N * self.nu, u_max)])

        l_eq = np.zeros((N + 1) * self.nx)
        u_eq = np.zeros((N + 1) * self.nx)
        self.l_all = np.hstack([l_eq, self.l_ineq])
        self.u_all = np.hstack([u_eq, self.u_ineq])

        self.solver = osqp.OSQP()
        self.solver.setup(P=2.0 * P_qp, q=self.q_qp, A=A_all, l=self.l_all, u=self.u_all, warm_start=True, verbose=False)

    def reset(self):
        pass

    def act(self, obs):
        x0 = obs_to_state6(obs)
        self.l_all[: self.nx] = -x0
        self.u_all[: self.nx] = -x0
        self.solver.update(l=self.l_all, u=self.u_all)
        res = self.solver.solve()
        if res.info.status_val not in (1, 2):
            u0 = float((-self.K_fallback @ x0)[0])
        else:
            u0 = float(res.x[(self.N + 1) * self.nx])
        return np.array([np.clip(u0, -1.0, 1.0)], dtype=np.float32)


def eval_and_record_3d(name, ctrl, mp4_name):
    """用高颜值 3D 渲染器录制【大初偏恢复 + 第 80 步突发推搡上杆】动态救摆大片"""
    env = gym.make("InvertedDoublePendulum-v5")
    ren = DoublePendulum3DRenderer(width=960, height=540)
    obs, _ = env.reset(seed=42)
    ctrl.reset()
    env.unwrapped.set_state(np.array([0.0, 0.10, -0.08]), np.zeros(3))
    obs = env.unwrapped._get_obs()

    frames, acts, xs = [], [], []
    for step in range(220):
        if step == 80:
            qp = env.unwrapped.data.qpos.copy()
            qv = env.unwrapped.data.qvel.copy()
            qv[2] += 1.0
            env.unwrapped.set_state(qp, qv)
            obs = env.unwrapped._get_obs()

        st = obs_to_state6(obs)
        act = ctrl.act(obs)
        c_rgb = (150, 28, 28) if (80 <= step <= 92) else ((150, 72, 16) if abs(st[0]) > 0.655 else (24, 42, 68))
        tag = "IMPULSE +1.0 rad/s!" if (80 <= step <= 92) else ("OVER RAIL |x|>0.65m!" if abs(st[0]) > 0.655 else "STABILIZING")
        frame = add_hud_banner(
            ren.render_qpos(env.unwrapped.data.qpos),
            f"Track B 3D | {name}   [{tag}]",
            f"step={step:3d} | x={st[0]:+5.2f}m (red rail=0.65m) | th1={np.degrees(st[1]):+5.1f} deg | th2={np.degrees(st[2]):+5.1f} deg | u={act[0]:+5.2f}",
            color_rgb=c_rgb,
            bar_val=float(act[0]),
        )
        frames.append(frame)
        obs, rew, term, trunc, _ = env.step(act)
        acts.append(float(act[0])); xs.append(abs(st[0]))
        if term or trunc:
            print(f"[{name}] 坚持 {step + 1}/220 步 | max|x|={max(xs):.3f}m | 能耗 {np.mean(np.square(acts)):.5f}")
            break
    else:
        print(f"[{name}] 完美抗住初偏+突发重击 220/220 步！max|x|={max(xs):.3f}m | 能耗 {np.mean(np.square(acts)):.5f}")
    env.close(); ren.close()
    imageio.mimsave(mp4_name, frames, fps=25, macro_block_size=1)
    print(f"高颜值 3D 动态视频已保存：{mp4_name}")


if __name__ == "__main__":
    eval_and_record_3d("Double_DLQR", DoublePendulumDLQR(), "trackB_dlqr.mp4")
    eval_and_record_3d("Double_MPC (x<=0.65m)", DoublePendulumMPC(x_max=0.65), "trackB_mpc.mp4")
