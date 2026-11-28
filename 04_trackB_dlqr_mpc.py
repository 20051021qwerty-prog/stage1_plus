import gymnasium as gym
import mujoco
import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm, solve_discrete_are
import osqp
import imageio


def get_double_pendulum_discrete_model():
    """提取 MuJoCo InvertedDoublePendulum-v5 在竖直平衡点的精确 6 维离散模型 (A_d, B_d)"""
    env = gym.make("InvertedDoublePendulum-v5")
    m, d = env.unwrapped.model, env.unwrapped.data
    dt = float(env.unwrapped.dt)  # 0.05 s (20 Hz)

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

    # 零阶保持（ZOH）精确离散化
    aug = np.zeros((7, 7))
    aug[:6, :6] = A_c * dt
    aug[:6, 6:7] = B_c * dt
    E = expm(aug)
    return E[:6, :6], E[:6, 6:7], dt


def obs_to_state6(obs):
    """将 InvertedDoublePendulum-v5 的 9 维观测精确还原为 6 维物理状态 [x, th1, th2, xd, th1d, th2d]"""
    x = float(obs[0])
    th1 = float(np.arctan2(obs[1], obs[3]))
    th2 = float(np.arctan2(obs[2], obs[4]))
    xd, th1d, th2d = float(obs[5]), float(obs[6]), float(obs[7])
    return np.array([x, th1, th2, xd, th1d, th2d], dtype=np.float64)


class DoublePendulumDLQR:
    """二级倒立摆 6 维 ZOH 离散 LQR 控制器"""

    def __init__(self, Q_diag=(2.0, 25.0, 45.0, 1.0, 3.0, 5.0), R_val=1.2):
        self.A_d, self.B_d, self.dt = get_double_pendulum_discrete_model()
        self.Q = np.diag(Q_diag)
        self.R = np.array([[R_val]])
        self.P = solve_discrete_are(self.A_d, self.B_d, self.Q, self.R)
        self.K = np.linalg.inv(self.R + self.B_d.T @ self.P @ self.B_d) @ (self.B_d.T @ self.P @ self.A_d)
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
    二级倒立摆带显式约束线性离散 MPC（OSQP 实时求解）：
    - 预测时域 N=25（前瞻 1.25 秒）
    - 终端代价矩阵直接采用 DARE 解 P，保证闭环稳定性
    - 显式硬约束：执行器推力 |u_t| <= 1.0，小车轨道安全范围 |x_t| <= x_max
    """

    def __init__(self, N=25, Q_diag=(2.0, 25.0, 45.0, 1.0, 3.0, 5.0), R_val=1.2, u_max=1.0, x_max=0.92):
        self.A_d, self.B_d, self.dt = get_double_pendulum_discrete_model()
        self.nx, self.nu, self.N = 6, 1, N
        Q = np.diag(Q_diag)
        R = np.array([[R_val]])
        P_term = solve_discrete_are(self.A_d, self.B_d, Q, R)

        # 决策变量 z = [x_0, x_1, ..., x_N, u_0, ..., u_{N-1}]
        P_qp = sp.block_diag(
            [sp.kron(sp.eye(N), sp.csc_matrix(Q)), sp.csc_matrix(P_term), sp.kron(sp.eye(N), sp.csc_matrix(R))],
            format="csc",
        )
        self.q_qp = np.zeros((N + 1) * self.nx + N * self.nu)

        # 1. 动力学等式约束：x_0 = x_init, x_{k+1} - A_d x_k - B_d u_k = 0
        Ax = sp.kron(sp.eye(N + 1), -sp.eye(self.nx)) + sp.kron(sp.eye(N + 1, k=-1), sp.csc_matrix(self.A_d))
        Bu = sp.kron(sp.vstack([sp.csc_matrix((1, N)), sp.eye(N)]), sp.csc_matrix(self.B_d))
        A_eq = sp.hstack([Ax, Bu])

        # 2. 不等式约束（小车位置边界 + 动作推力限幅）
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
        if res.info.status_val not in (1, 2):  # 求解未收敛时安全回退
            return np.array([0.0], dtype=np.float32)
        u0 = float(res.x[(self.N + 1) * self.nx])
        return np.array([np.clip(u0, -1.0, 1.0)], dtype=np.float32)


def eval_and_record(name, ctrl, mp4_name):
    env = gym.make("InvertedDoublePendulum-v5", render_mode="rgb_array")
    obs, _ = env.reset(seed=42)
    ctrl.reset()
    frames, acts = [], []
    for step in range(400):
        if step < 250:
            frames.append(env.render())
        act = ctrl.act(obs)
        obs, rew, term, trunc, _ = env.step(act)
        acts.append(float(act[0]))
        if term or trunc:
            print(f"[{name}] 坚持 {step + 1}/400 步 | 能耗 {np.mean(np.square(acts)):.5f}")
            break
    else:
        print(f"[{name}] 完美稳住全部 400 步！平均能耗 {np.mean(np.square(acts)):.5f}")
    env.close()
    imageio.mimsave(mp4_name, frames, fps=30)
    print(f"视频已保存：{mp4_name}")


if __name__ == "__main__":
    eval_and_record("Double_DLQR", DoublePendulumDLQR(), "trackB_dlqr.mp4")
    eval_and_record("Double_MPC", DoublePendulumMPC(), "trackB_mpc.mp4")