import gymnasium as gym
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from importlib import import_module
from stable_baselines3 import PPO, SAC

dlqr_mpc = import_module("04_trackB_dlqr_mpc")
DoublePendulumDLQR = dlqr_mpc.DoublePendulumDLQR
DoublePendulumMPC = dlqr_mpc.DoublePendulumMPC
obs_to_state6 = dlqr_mpc.obs_to_state6


class RLWrapper:
    def __init__(self, cls, path):
        self.model = cls.load(path, device="cpu")

    def reset(self):
        pass

    def act(self, obs):
        action, _ = self.model.predict(obs, deterministic=True)
        return action


def run_double_episode(ctrl, scenario="normal", max_steps=300):
    env = gym.make("InvertedDoublePendulum-v5")
    obs, _ = env.reset(seed=42)
    ctrl.reset()

    qpos = np.zeros(3)
    qvel = np.zeros(3)
    if scenario == "edge_constraint":
        # 轨道边缘约束压力测试：小车起点紧贴 0.72m（墙在 1.0m）
        qpos[:] = [0.72, 0.05, -0.04]
    else:
        qpos[:] = [0.0, 0.08, -0.06]
    env.unwrapped.set_state(qpos, qvel)

    if scenario == "gravity_shift":
        env.unwrapped.model.opt.gravity[2] *= 1.4

    obs = env.unwrapped._get_obs()
    xs, th1s, th2s, acts = [], [], [], []

    for step in range(max_steps):
        if scenario == "disturbance" and step == 100:
            qp = env.unwrapped.data.qpos.copy()
            qv = env.unwrapped.data.qvel.copy()
            qv[2] += 1.0  # 突然戳击上节摆杆！
            env.unwrapped.set_state(qp, qv)
            obs = env.unwrapped._get_obs()

        act = ctrl.act(obs)
        obs, rew, term, trunc, _ = env.step(act)
        st = obs_to_state6(obs)
        xs.append(st[0]); th1s.append(st[1]); th2s.append(st[2]); acts.append(float(act[0]))
        if term or trunc:
            break

    env.close()
    th_norm = np.sqrt(np.square(th1s) + np.square(th2s))
    return {
        "x": np.array(xs),
        "th_norm": th_norm,
        "actions": np.array(acts),
        "steps": len(acts),
        "max_x": float(np.max(np.abs(xs))),
        "rmse_th": float(np.sqrt(np.mean(th_norm ** 2))),
        "energy": float(np.mean(np.square(acts))),
    }


if __name__ == "__main__":
    controllers = {
        "DLQR": DoublePendulumDLQR(),
        "MPC (OSQP)": DoublePendulumMPC(),
        "PPO": RLWrapper(PPO, "ppo_double_pendulum"),
        "SAC": RLWrapper(SAC, "sac_double_pendulum"),
    }
    scenarios = [
        ("normal", "S1: Dual-Pole Tilt"),
        ("disturbance", "S2: Top-Pole Impulse @100"),
        ("gravity_shift", "S3: 1.4x Gravity Shift"),
        ("edge_constraint", "S4: Rail Edge x0=0.72m"),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(19, 9.5), sharex=True)
    rows = []
    for col, (sc_key, sc_title) in enumerate(scenarios):
        for name, ctrl in controllers.items():
            res = run_double_episode(ctrl, scenario=sc_key)
            axes[0, col].plot(res["th_norm"], label=f"{name} ({res['steps']})", lw=1.9)
            axes[1, col].plot(res["x"], lw=1.7)
            axes[2, col].plot(res["actions"], lw=1.4, alpha=0.85)
            rows.append({
                "Scenario": sc_key,
                "Method": name,
                "Steps": res["steps"],
                "Max_|x|_m": round(res["max_x"], 3),
                "RMSE_Angle_rad": round(res["rmse_th"], 4),
                "Mean_Energy": round(res["energy"], 4),
            })
        axes[0, col].set_title(sc_title, fontsize=11)
        axes[0, col].legend(fontsize=8)
        axes[1, col].axhline(0.92, color="red", ls=":", lw=0.9)
        axes[1, col].axhline(-0.92, color="red", ls=":", lw=0.9)
        axes[2, col].set_xlabel("Step")
        for r in range(3):
            axes[r, col].grid(True, alpha=0.3)

    axes[0, 0].set_ylabel("||[th1, th2]|| (rad)")
    axes[1, 0].set_ylabel("Cart Pos x (m)")
    axes[2, 0].set_ylabel("Action u ∈ [-1, 1]")
    plt.tight_layout()
    plt.savefig("trackB_benchmark.png", dpi=200)

    df = pd.DataFrame(rows)
    df.to_csv("trackB_results.csv", index=False)
    print("\n=== 二级倒立摆四算法四工况汇总表 ===")
    print(df.to_string(index=False))
    print("\n高清对比图已保存：trackB_benchmark.png，指标表已保存：trackB_results.csv")