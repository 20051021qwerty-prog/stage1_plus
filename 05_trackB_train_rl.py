import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv


class RobustDoublePendulumWrapper(gym.Wrapper):
    """二级倒立摆域随机化 + 突发推搡 + 动作能耗与平滑度奖励塑形（根治高频抖振）"""

    def __init__(self, env, impulse_prob=0.015, max_impulse=1.1):
        super().__init__(env)
        self.base_gravity = float(env.unwrapped.model.opt.gravity[2])
        self.impulse_prob = impulse_prob
        self.max_impulse = max_impulse
        self.prev_u = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_u = 0.0
        rng = self.np_random
        self.env.unwrapped.model.opt.gravity[2] = self.base_gravity * float(rng.uniform(0.85, 1.45))
        if rng.random() < 0.75:
            qpos = self.env.unwrapped.data.qpos.copy()
            qvel = self.env.unwrapped.data.qvel.copy()
            qpos[0] = float(rng.uniform(-0.35, 0.35))
            qpos[1] = float(rng.uniform(-0.10, 0.10))
            qpos[2] = float(rng.uniform(-0.10, 0.10))
            qvel[:] = rng.uniform(-0.45, 0.45, size=3)
            self.env.unwrapped.set_state(qpos, qvel)
            obs = self.env.unwrapped._get_obs()
        return obs, info

    def step(self, action):
        if self.np_random.random() < self.impulse_prob:
            qpos = self.env.unwrapped.data.qpos.copy()
            qvel = self.env.unwrapped.data.qvel.copy()
            qvel[2] += float(self.np_random.uniform(-self.max_impulse, self.max_impulse))
            self.env.unwrapped.set_state(qpos, qvel)
        obs, reward, terminated, truncated, info = self.env.step(action)
        u = float(np.asarray(action).reshape(-1)[0])
        x = float(obs[0])
        shaped_reward = reward - 0.18 * (u ** 2) - 0.12 * ((u - self.prev_u) ** 2) - 0.08 * (x ** 2)
        self.prev_u = u
        return obs, float(shaped_reward), terminated, truncated, info


def make_env(seed):
    def _init():
        env = gym.make("InvertedDoublePendulum-v5")
        env = RobustDoublePendulumWrapper(env)
        env.reset(seed=seed)
        return env
    return _init


if __name__ == "__main__":
    ppo_env = DummyVecEnv([make_env(42 + i) for i in range(4)])
    ppo_model = PPO(
        "MlpPolicy", ppo_env, learning_rate=3e-4, n_steps=1024, batch_size=128,
        gamma=0.99, gae_lambda=0.95, ent_coef=0.0005, verbose=1, seed=42, device="cpu",
    )
    print("=== 训练平滑鲁棒 PPO (320,000 步) ===")
    ppo_model.learn(total_timesteps=320_000)
    ppo_model.save("ppo_double_pendulum")
    ppo_env.close()

    sac_env = make_env(100)()
    sac_model = SAC(
        "MlpPolicy", sac_env, learning_rate=3e-4, buffer_size=120_000,
        learning_starts=2_000, batch_size=256, gamma=0.99, ent_coef="auto",
        verbose=1, seed=42, device="cpu",
    )
    print("=== 训练平滑鲁棒 SAC (70,000 步) ===")
    sac_model.learn(total_timesteps=70_000)
    sac_model.save("sac_double_pendulum")
    sac_env.close()
    print("升级版二级倒立摆 PPO 与 SAC 均已保存完毕！")
