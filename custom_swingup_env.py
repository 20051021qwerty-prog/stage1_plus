import os
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
def wrap_angle(theta: float) -> float:
    """将任意角度规范化到 (-pi, pi]，其中 0 表示竖直向上，±pi 表示自然下垂"""
    return float((theta + np.pi) % (2.0 * np.pi) - np.pi)
class CustomSwingUpEnv(gym.Env):
    """自定义 3D 高颜值单摆全范围摆起（Swing-Up + Stabilization）环境"""
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}
    def __init__(self, render_mode=None, max_steps=400, frame_skip=2, width=960, height=540):
        super().__init__()
        xml_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "custom_pendulum_3d.xml")
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip
        self.dt = float(self.model.opt.timestep * frame_skip)  # 0.02s (50 Hz)
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.width = width
        self.height = height
        self._renderer = None
        self._step_count = 0
        self.base_gravity = float(self.model.opt.gravity[2])
        # 5 维连续观测：[x, cos(theta), sin(theta), x_dot, theta_dot]（避免 ±pi 处角度跳变）
        high = np.array([2.0, 1.0, 1.0, 10.0, 20.0], dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
    def _get_obs(self):
        x, th = float(self.data.qpos[0]), float(self.data.qpos[1])
        xd, thd = float(self.data.qvel[0]), float(self.data.qvel[1])
        return np.array([x, np.cos(th), np.sin(th), xd, thd], dtype=np.float32)
    def get_state(self):
        return np.array(
            [self.data.qpos[0], wrap_angle(self.data.qpos[1]), self.data.qvel[0], self.data.qvel[1]],
            dtype=np.float64,
        )
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.model.opt.gravity[2] = self.base_gravity
        # 默认从自然下垂（theta ≈ pi）带轻微扰动开始，挑战完整甩起
        init_theta = np.pi + float(self.np_random.uniform(-0.12, 0.12))
        if options and "init_theta" in options:
            init_theta = float(options["init_theta"])
        self.data.qpos[0] = float(self.np_random.uniform(-0.1, 0.1))
        self.data.qpos[1] = init_theta
        self.data.qvel[0] = float(self.np_random.uniform(-0.05, 0.05))
        self.data.qvel[1] = float(self.np_random.uniform(-0.1, 0.1))
        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        return self._get_obs(), {}
    def step(self, action):
        u = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
        self.data.ctrl[0] = u
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1
        obs = self._get_obs()
        x, cos_th, _, _, thd = obs
        # 平滑稠密奖励：鼓励 cos(theta)->1（竖直向上）、小车居中、稳态低角速度与省力
        upright_reward = 0.5 * (cos_th + 1.0)
        center_penalty = 0.12 * (x ** 2)
        vel_penalty = 0.004 * (thd ** 2) if cos_th > 0.7 else 0.0
        ctrl_penalty = 0.015 * (u ** 2)
        reward = float(upright_reward - center_penalty - vel_penalty - ctrl_penalty)
        # 仅当撞到轨道最边缘才提前终止，允许 360° 自由甩起
        terminated = bool(abs(x) >= 1.72)
        truncated = bool(self._step_count >= self.max_steps)
        return obs, reward, terminated, truncated, {"theta": wrap_angle(self.data.qpos[1])}
    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        self._renderer.update_scene(self.data, camera="studio_cam")
        return self._renderer.render()
    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
if __name__ == "__main__":
    import imageio
    env = CustomSwingUpEnv(render_mode="rgb_array", max_steps=150)
    obs, _ = env.reset(seed=42)
    frames = []
    for step in range(150):
        frames.append(env.render())
        obs, r, term, trunc, _ = env.step(np.array([0.4 * np.sin(step * 0.15)], dtype=np.float32))
        if term or trunc:
            break
    env.close()
    imageio.mimsave("01_custom_3d_preview.mp4", frames, fps=50)
    print("高颜值 3D 场景预览视频已生成：01_custom_3d_preview.mp4")