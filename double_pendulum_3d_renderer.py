import os
import mujoco
import numpy as np


class DoublePendulum3DRenderer:
    """用高颜值 3D 场景皮肤同步渲染标准 InvertedDoublePendulum-v5 的精确物理 qpos"""

    def __init__(self, width=640, height=400):
        xml_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "custom_double_pendulum_3d.xml")
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)

    def render_qpos(self, qpos):
        self.data.qpos[:3] = qpos[:3]
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera="studio_cam")
        return self.renderer.render()

    def close(self):
        self.renderer.close()
