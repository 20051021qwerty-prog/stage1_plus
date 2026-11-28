import gymnasium as gym
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import imageio.v2 as imageio
from importlib import import_module
from stable_baselines3 import PPO, SAC
from double_pendulum_3d_renderer import DoublePendulum3DRenderer

dlqr_mpc = import_module("04_trackB_dlqr_mpc")
add_hud_banner = import_module("02_trackA_energy_dlqr").add_hud_banner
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
        # 真正触发 0.65m 安全护栏的压力测试：小车初位置 0.45m 且向右初速 +0.95m/s
        qpos[:] = [0.45, 0.05, 0.04]
        qvel[:] = [0.0, 0.0, 0.0]
    else:
        qpos[:] = [0.0, 0.08, -0.06]
    env.unwrapped.set_state(qpos, qvel)

    if scenario == "gravity_shift":
        env.unwrapped.model.opt.gravity[2] *= 1.4

    obs = env.unwrapped._get_obs()
    xs, th1s, th2s, acts, qpos_hist = [], [], [], [], []

    for step in range(max_steps):
        if scenario == "disturbance" and step == 100:
            qp = env.unwrapped.data.qpos.copy()
            qv = env.unwrapped.data.qvel.copy()
            qv[2] += 1.0
            env.unwrapped.set_state(qp, qv)
            obs = env.unwrapped._get_obs()

        qpos_hist.append(env.unwrapped.data.qpos.copy())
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
        "th1": np.array(th1s),
        "th2": np.array(th2s),
        "th_norm": th_norm,
        "actions": np.array(acts),
        "qpos_hist": qpos_hist,
        "steps": len(acts),
        "max_x": float(np.max(np.abs(xs))),
        "rmse_th": float(np.sqrt(np.mean(th_norm ** 2))),
        "energy": float(np.mean(np.square(acts))),
    }


def render_grid_mp4(trajs_dict, titles_dict, out_mp4, grid_shape=(2, 2), max_frames=220, impulse_step=None):
    ren = DoublePendulum3DRenderer(width=560, height=340)
    names = list(trajs_dict.keys())
    frames_out = []
    for step in range(max_frames):
        panels = []
        for name in names:
            tr = trajs_dict[name]
            n = len(tr["qpos_hist"])
            idx = min(step, n - 1)
            dead = step >= n
            q = tr["qpos_hist"][idx]
            u = float(tr["actions"][idx])
            x = float(tr["x"][idx])
            breached = abs(x) > 0.655
            if dead:
                c_rgb, status = (130, 20, 20), f"FELL @ step {n}!"
            elif impulse_step is not None and impulse_step <= step <= impulse_step + 10:
                c_rgb, status = (155, 40, 25), "IMPULSE +1.0!"
            elif breached:
                c_rgb, status = (150, 70, 15), f"OVER RAIL x={x:+.2f}m!"
            else:
                c_rgb, status = (20, 52, 68), f"SAFE x={x:+.2f}m"
            img = add_hud_banner(
                ren.render_qpos(q),
                f"{titles_dict[name]}  [{status}]",
                f"step={step:3d} | th1={np.degrees(tr['th1'][idx]):+5.1f}d th2={np.degrees(tr['th2'][idx]):+5.1f}d | u={u:+5.2f}",
                color_rgb=c_rgb,
                bar_val=u,
            )
            panels.append(img)
        if grid_shape == (2, 2):
            vsep = np.full((panels[0].shape[0], 4, 3), 240, dtype=np.uint8)
            row0 = np.concatenate([panels[0], vsep, panels[1]], axis=1)
            row1 = np.concatenate([panels[2], vsep, panels[3]], axis=1)
            hsep = np.full((4, row0.shape[1], 3), 240, dtype=np.uint8)
            frames_out.append(np.concatenate([row0, hsep, row1], axis=0))
        else:
            vsep = np.full((panels[0].shape[0], 4, 3), 240, dtype=np.uint8)
            frames_out.append(np.concatenate([panels[0], vsep, panels[1]], axis=1))
    ren.close()
    imageio.mimsave(out_mp4, frames_out, fps=25, macro_block_size=1)
    print(f"高清同屏对比大片已生成：{out_mp4}")


if __name__ == "__main__":
    controllers = {
        "DLQR": DoublePendulumDLQR(verbose=False),
        "MPC (OSQP)": DoublePendulumMPC(x_max=0.65),
        "PPO": RLWrapper(PPO, "ppo_double_pendulum"),
        "SAC": RLWrapper(SAC, "sac_double_pendulum"),
    }
    scenarios = [
        ("normal", "S1: Dual-Pole Tilt"),
        ("disturbance", "S2: Top-Pole Impulse @100"),
        ("gravity_shift", "S3: 1.4x Gravity Shift"),
        ("edge_constraint", "S4: Safety Rail |x|<=0.65m"),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(19, 9.5), sharex=True)
    rows = []
    cached = {}
    for col, (sc_key, sc_title) in enumerate(scenarios):
        cached[sc_key] = {}
        for name, ctrl in controllers.items():
            res = run_double_episode(ctrl, scenario=sc_key)
            cached[sc_key][name] = res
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
        axes[1, col].axhline(0.65, color="red", ls="--", lw=1.0)
        axes[1, col].axhline(-0.65, color="red", ls="--", lw=1.0)
        axes[2, col].set_xlabel("Step")
        for r in range(3):
            axes[r, col].grid(True, alpha=0.3)

    axes[0, 0].set_ylabel("||[th1, th2]|| (rad)")
    axes[1, 0].set_ylabel("Cart Pos x (m)")
    axes[2, 0].set_ylabel("Action u ∈ [-1, 1]")
    plt.tight_layout()
    plt.savefig("trackB_benchmark.png", dpi=200)
    plt.close()

    df = pd.DataFrame(rows)
    df.to_csv("trackB_results.csv", index=False)
    print("\n=== 二级倒立摆四算法四工况汇总表 ===")
    print(df.to_string(index=False))

    render_grid_mp4(
        cached["disturbance"],
        {"DLQR": "DLQR (Unconstrained)", "MPC (OSQP)": "MPC (OSQP |x|<=0.65m)", "PPO": "PPO (Smooth Robust)", "SAC": "SAC (Max-Entropy)"},
        "trackB_4algos_disturbance.mp4",
        grid_shape=(2, 2),
        max_frames=240,
        impulse_step=100,
    )
    render_grid_mp4(
        {"DLQR": cached["edge_constraint"]["DLQR"], "MPC (OSQP)": cached["edge_constraint"]["MPC (OSQP)"]},
        {"DLQR": "LEFT: DLQR (No Rail Constraint)", "MPC (OSQP)": "RIGHT: MPC (Hard |x|<=0.65m)"},
        "trackB_dlqr_vs_mpc_edge.mp4",
        grid_shape=(1, 2),
        max_frames=200,
        impulse_step=None,
    )
