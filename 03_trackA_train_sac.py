import numpy as np
import imageio
from stable_baselines3 import SAC
from custom_swingup_env import CustomSwingUpEnv
if __name__ == "__main__":
    train_env = CustomSwingUpEnv(render_mode=None, max_steps=350)
    # SAC 最大熵 Off-Policy 算法：带经验回放池，连续控制样本效率远超 PPO
    model = SAC(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        buffer_size=100_000,
        learning_starts=2_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        ent_coef="auto",  # 自动调节熵温度 alpha，保证甩起阶段充分探索
        verbose=1,
        seed=42,
        device="cuda",  # 4060 显卡加速 SAC 经验回放批量梯度更新
    )
    print("开始训练 Track A 端到端摆起 SAC（共 80,000 步，约 2~3 分钟）...")
    model.learn(total_timesteps=80_000)
    model.save("sac_custom_swingup")
    train_env.close()
    # 验收测试并录制 720p 级高清 MP4
    eval_env = CustomSwingUpEnv(render_mode="rgb_array", max_steps=400)
    obs, _ = eval_env.reset(seed=42)
    frames, thetas, acts = [], [], []
    for _ in range(400):
        frames.append(eval_env.render())
        action, _ = model.predict(obs, deterministic=True)
        obs, rew, term, trunc, info = eval_env.step(action)
        thetas.append(info["theta"])
        acts.append(float(action[0]))
        if term or trunc:
            break
    eval_env.close()
    imageio.mimsave("trackA_sac_swingup.mp4", frames, fps=50)
    upright_steps = sum(1 for th in thetas if abs(th) < 0.15)
    print(f"SAC 摆起验收完成：稳摆步数 {upright_steps}/400 | 最终偏角 {thetas[-1]:.4f} rad | 平均能耗 {np.mean(np.square(acts)):.4f}")
    print("高清演示视频已保存：trackA_sac_swingup.mp4")