import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv


class RobustDoublePendulumWrapper(gym.Wrapper):
    """二级倒立摆域随机化 + 随机脉冲推搡封装器"""

    def __init__(self, env, impulse_prob=0.012, max_impulse=0.9):
        super().__init__(env)
        self.base_gravity = float(env.unwrapped.model.opt.gravity[2])
        self.impulse_prob = impulse_prob
        self.max_impulse = max_impulse

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        rng = self.np_random
        self.env.unwrapped.model.opt.gravity[2] = self.base_gravity * float(rng.uniform(0.85, 1.45))
        if rng.random() < 0.7:
            qpos = self.env.unwrapped.data.qpos.copy()
            qvel = self.env.unwrapped.data.qvel.copy()
            qpos[0] = float(rng.uniform(-0.25, 0.25))
            qpos[1] = float(rng.uniform(-0.08, 0.08))
            qpos[2] = float(rng.uniform(-0.08, 0.08))
            qvel[:] = rng.uniform(-0.35, 0.35, size=3)
            self.env.unwrapped.set_state(qpos, qvel)
            obs = self.env.unwrapped._get_obs()
        return obs, info

    def step(self, action):
        if self.np_random.random() < self.impulse_prob:
            qpos = self.env.unwrapped.data.qpos.copy()
            qvel = self.env.unwrapped.data.qvel.copy()
            qvel[2] += float(self.np_random.uniform(-self.max_impulse, self.max_impulse))
            self.env.unwrapped.set_state(qpos, qvel)
        return self.env.step(action)


def make_env(seed):
    def _init():
        env = gym.make("InvertedDoublePendulum-v5")
        env = RobustDoublePendulumWrapper(env)
        env.reset(seed=seed)
        return env
    return _init


if __name__ == "__main__":
    # 1. 训练鲁棒 PPO（4 并行环境，250,000 步，CPU 约 1 分钟）
    ppo_env = DummyVecEnv([make_env(42 + i) for i in range(4)])
    ppo_model = PPO(
        "MlpPolicy", ppo_env, learning_rate=3e-4, n_steps=1024, batch_size=128,
        gamma=0.99, gae_lambda=0.95, verbose=1, seed=42, device="cpu",
    )
    print("=== 训练二级倒立摆鲁棒 PPO (250,000 步) ===")
    ppo_model.learn(total_timesteps=250_000)
    ppo_model.save("ppo_double_pendulum")
    ppo_env.close()

    # 2. 训练鲁棒 SAC（样本效率高，80,000 步，GPU 约 2 分钟）
    sac_env = make_env(100)()
    sac_model = SAC(
        "MlpPolicy", sac_env, learning_rate=3e-4, buffer_size=100_000,
        learning_starts=2_000, batch_size=256, gamma=0.99, ent_coef="auto",
        verbose=1, seed=42, device="cuda",
    )
    print("=== 训练二级倒立摆鲁棒 SAC (80,000 步) ===")
    sac_model.learn(total_timesteps=80_000)
    sac_model.save("sac_double_pendulum")
    sac_env.close()
    print("二级倒立摆 PPO 与 SAC 模型均已训练保存完毕！")