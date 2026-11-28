import numpy as np
import imageio.v2 as imageio
from importlib import import_module
from stable_baselines3 import SAC
from custom_swingup_env import CustomSwingUpEnv

a2 = import_module("02_trackA_energy_dlqr")
add_hud_banner = a2.add_hud_banner
EnergySwingUpDLQR = a2.EnergySwingUpDLQR


if __name__ == "__main__":
    train_env = CustomSwingUpEnv(render_mode=None, max_steps=350)

    model = SAC(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        buffer_size=120_000,
        learning_starts=2_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        ent_coef="auto",
        verbose=1,
        seed=42,
        device="cuda",
    )

    print("开始训练 Track A 端到端摆起 SAC（共 100,000 步，RTX 4060 加速）...")
    model.learn(total_timesteps=100_000)
    model.save("sac_custom_swingup")
    train_env.close()

    # 1. 单独录制 SAC 高清摆起 MP4（从完全下垂 pi 开始）
    eval_env = CustomSwingUpEnv(render_mode="rgb_array", max_steps=350)
    obs, _ = eval_env.reset(seed=42, options={"init_theta": np.pi})
    sac_frames, thetas, acts = [], [], []
    for step in range(350):
        st = eval_env.get_state()
        action, _ = model.predict(obs, deterministic=True)
        is_up = abs(st[1]) < 0.20
        c_rgb = (18, 78, 54) if is_up else (68, 34, 82)
        tag = "UPRIGHT LOCKED" if is_up else "RL SWING-UP"
        frame = add_hud_banner(
            eval_env.render(),
            f"Track A | End-to-End SAC (Max-Entropy RL)   [{tag}]",
            f"t={step*0.02:4.2f}s | theta={np.degrees(st[1]):+6.1f} deg | x={st[0]:+5.2f} m | u={action[0]:+5.2f}",
            color_rgb=c_rgb,
            bar_val=float(action[0]),
        )
        sac_frames.append(frame)
        obs, rew, term, trunc, info = eval_env.step(action)
        thetas.append(info["theta"])
        acts.append(float(action[0]))
        if term or trunc:
            break
    eval_env.close()
    imageio.mimsave("trackA_sac_swingup.mp4", sac_frames, fps=50, macro_block_size=1)

    upright_steps = sum(1 for th in thetas if abs(th) < 0.15)
    first_up = next((i * 0.02 for i, th in enumerate(thetas) if abs(th) < 0.15), -1.0)
    print(f"SAC 摆起验收：首次稳摆 {first_up:.2f}s | 稳摆步数 {upright_steps}/350 | 最终偏角 {thetas[-1]:.4f} rad | 平均能耗 {np.mean(np.square(acts)):.4f}")

    # 2. 生成左右同屏对比大片：trackA_comparison.mp4（左 Energy+DLQR vs 右 End-to-End SAC）
    env_l = CustomSwingUpEnv(render_mode="rgb_array", max_steps=350, width=640, height=400)
    env_r = CustomSwingUpEnv(render_mode="rgb_array", max_steps=350, width=640, height=400)
    ctrl_l = EnergySwingUpDLQR(env_l)
    obs_l, _ = env_l.reset(seed=42, options={"init_theta": np.pi})
    obs_r, _ = env_r.reset(seed=42, options={"init_theta": np.pi})
    ctrl_l.reset()
    comb_frames = []
    for step in range(350):
        st_l = env_l.get_state(); act_l = ctrl_l.act(st_l)
        st_r = env_r.get_state(); act_r, _ = model.predict(obs_r, deterministic=True)
        fl = add_hud_banner(
            env_l.render(),
            f"LEFT: Energy Shaping + DLQR [{'LOCKED' if ctrl_l.in_lqr_mode else 'SWING-UP'}]",
            f"t={step*0.02:4.2f}s | th={np.degrees(st_l[1]):+5.1f} deg | x={st_l[0]:+4.2f}m",
            color_rgb=(18, 78, 54) if ctrl_l.in_lqr_mode else (30, 44, 72),
            bar_val=float(act_l[0]),
        )
        fr = add_hud_banner(
            env_r.render(),
            f"RIGHT: End-to-End SAC [{'LOCKED' if abs(st_r[1]) < 0.2 else 'RL SWING-UP'}]",
            f"t={step*0.02:4.2f}s | th={np.degrees(st_r[1]):+5.1f} deg | x={st_r[0]:+4.2f}m",
            color_rgb=(18, 78, 54) if abs(st_r[1]) < 0.2 else (68, 34, 82),
            bar_val=float(act_r[0]),
        )
        sep = np.full((fl.shape[0], 4, 3), 240, dtype=np.uint8)
        comb_frames.append(np.concatenate([fl, sep, fr], axis=1))
        obs_l, _, tl, trl, _ = env_l.step(act_l)
        obs_r, _, tr, trr, _ = env_r.step(act_r)
        if tl or trl or tr or trr:
            break
    env_l.close(); env_r.close()
    imageio.mimsave("trackA_comparison.mp4", comb_frames, fps=50, macro_block_size=1)
    print("Track A 同屏对比视频已保存：trackA_comparison.mp4")
