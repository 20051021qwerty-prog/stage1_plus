# Stage 1 Plus：3D 自定义倒立摆全范围摆起 + 二级倒立摆（DLQR / 约束 MPC / PPO / SAC）

基于 MuJoCo 的强非线性欠驱动控制与深度强化学习进阶对比基准项目，涵盖**五代控制范式**：经典 PID → 现代离散最优控制（ZOH DLQR）→ 混合非线性控制（Energy Shaping + DLQR）→ 显式硬约束预测控制（OSQP MPC）→ 深度强化学习（平滑鲁棒 PPO / 最大熵 SAC）。

---

## 一、赛道 A：高颜值 3D 单摆全范围下垂摆起（Swing-Up + Stabilization）

自定义 MuJoCo MJCF 3D 实验台（反光棋盘格地面、渐变天空盒、金属导轨、双色配重摆杆、360° 无约束旋转铰链），摆杆从**自然下垂（$\theta = \pi$）**自主甩起并稳稳锁定在竖直顶点（$\theta = 0$）。

### 1. 同屏动态对比（左：`Energy Shaping + ZOH DLQR` vs 右：`End-to-End SAC`）

![Track A Swing-Up Comparison](trackA_comparison.gif)

- 高清原视频直看：[trackA_comparison.mp4](trackA_comparison.mp4) ｜ 单独视频：[trackA_energy_dlqr.mp4](trackA_energy_dlqr.mp4) ｜ [trackA_sac_swingup.mp4](trackA_sac_swingup.mp4)
- **实测对比结论**：
  - **Energy Shaping + ZOH DLQR**：加入阻尼补偿目标能量（`e_target = 0.70 J`）后 10/10 随机种子稳定甩起，**2.48 s** 切入 DLQR 锁死，最终稳态偏角 `-0.0009 rad`（约 0.05°）；
  - **End-to-End SAC（最大熵 RL）**：无需能量公式与切换阈值，纯靠 10 万步试错学会更高效的甩起节奏，仅 **1.34 s** 即锁死顶点（比经典能量法快近一倍），最终偏角 `0.0004 rad`（约 0.02°）。

### 2. 能量塑形 + 顶点 DLQR 切换物理曲线

![Track A Energy Curve](trackA_energy_dlqr_curve.png)

---

## 二、赛道 B：3-DoF 二级倒立摆（DLQR vs 约束 MPC vs PPO vs SAC）

在标准 MuJoCo `InvertedDoublePendulum-v5`（6 维物理状态、9 维观测、`dt = 0.05 s`、`u ∈ [-1, 1]`）基础上，同步驱动高颜值 3D 皮肤渲染（在 `x = ±0.65 m` 处立起两根醒目**红色安全护栏柱**），系统对比四代算法在四大严苛工况下的表现。

### 1. 2×2 四宫格同屏对比：大初偏恢复 + 第 100 步突发重击上杆（`+1.0 rad/s`）

![Track B 4-Algorithm Disturbance](trackB_4algos_disturbance.gif)

- 高清原视频直看：[trackB_4algos_disturbance.mp4](trackB_4algos_disturbance.mp4) ｜ 单独 3D 动态视频：[trackB_dlqr.mp4](trackB_dlqr.mp4) ｜ [trackB_mpc.mp4](trackB_mpc.mp4)

### 2. 护栏防越界名场面对比（左：无约束 `DLQR` 冲破红柱 vs 右：`OSQP MPC` 精准压线刹停）

![Track B DLQR vs MPC Rail Constraint](trackB_dlqr_vs_mpc_edge.gif)

- 高清原视频直看：[trackB_dlqr_vs_mpc_edge.mp4](trackB_dlqr_vs_mpc_edge.mp4)

### 3. 四工况量化对比曲线与完整数据表

![Track B Benchmark](trackB_benchmark.png)

| 工况 | 算法 | 存活步数 | 最大位移 `Max \|x\|` (m) | 角度 RMSE (rad) | 平均能耗 `Mean u²` | 核心表现 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **S1 常规双杆初偏** | DLQR | 300/300 | 0.093 | 0.0076 | 0.0001 | 极低能耗平稳拉直 |
| **S1 常规双杆初偏** | MPC (OSQP) | 300/300 | 0.093 | 0.0076 | 0.0001 | 未触边界时等价最优 DLQR |
| **S1 常规双杆初偏** | PPO (Smooth) | 300/300 | 0.306 | **0.0046** | 0.0043 | 动作平滑奖励根治高频抖振 |
| **S1 常规双杆初偏** | SAC | 300/300 | 0.118 | 0.0200 | 0.0004 | 极低能耗、小车居中 |
| **S2 突发推搡 (`@100`)** | DLQR | 300/300 | 0.719 *(越界)* | 0.0482 | 0.0029 | 冲破 0.65 m 红色护栏 |
| **S2 突发推搡 (`@100`)** | **MPC (OSQP)** | 300/300 | **0.590 *(安全)*** | **0.0466** | 0.0038 | **严守护栏且偏角 RMSE 最低** |
| **S2 突发推搡 (`@100`)** | PPO (Smooth) | 300/300 | 0.953 *(越界)* | 0.0636 | 0.0116 | 满步通关、能耗低 |
| **S2 突发推搡 (`@100`)** | SAC | 300/300 | **0.488 *(安全)*** | 0.0694 | 0.0088 | 位移最克制 |
| **S3 1.4× 重力失配** | DLQR / MPC | 300/300 | 0.104 | 0.0096 | 0.0002 | 强抗参数失配 |
| **S3 1.4× 重力失配** | PPO / SAC | 300/300 | 0.306 / 0.110 | **0.0045** / 0.0148 | 0.0019 / 0.0009 | 域随机化泛化稳定 |
| **S4 红色护栏压测 (`≤0.65m`)** | DLQR | 300/300 | 0.777 *(越界)* | 0.0276 | 0.0005 | 无约束，冲出红柱 0.127 m |
| **S4 红色护栏压测 (`≤0.65m`)** | **MPC (OSQP)** | 300/300 | **0.650 *(精准压线)*** | **0.0238** | 0.0017 | **零越界死守护栏，RMSE 全场最低** |
| **S4 红色护栏压测 (`≤0.65m`)** | PPO (Smooth) | 300/300 | 0.868 *(越界)* | 0.0385 | 0.0026 | 越界 |
| **S4 红色护栏压测 (`≤0.65m`)** | SAC | 300/300 | 0.700 *(越界)* | 0.0339 | 0.0025 | 轻度越界 |

---

## 三、项目目录与一键复现

```text
stage1_plus/
├── custom_pendulum_3d.xml          # 赛道 A：高颜值 3D 无约束单摆 MJCF 模型
├── custom_swingup_env.py           # 赛道 A：标准 Gymnasium 全范围摆起环境
├── 02_trackA_energy_dlqr.py        # 赛道 A：阻尼补偿 Energy Shaping + ZOH DLQR
├── 03_trackA_train_sac.py          # 赛道 A：最大熵 SAC 训练 + 左右同屏对比视频
├── custom_double_pendulum_3d.xml   # 赛道 B：高颜值 3D 二级倒立摆皮肤（含 ±0.65m 红柱）
├── double_pendulum_3d_renderer.py  # 赛道 B：3D 皮肤同步渲染器
├── 04_trackB_dlqr_mpc.py           # 赛道 B：6 维精确离散化 + DLQR + OSQP 约束 MPC
├── 05_trackB_train_rl.py           # 赛道 B：域随机化 + 动作平滑奖励塑形 PPO / SAC
├── benchmark_trackB.py             # 赛道 B：四算法四工况基准与 3D 同屏对比大片
└── trackB_results.csv              # 赛道 B：16 组完整量化指标数据
```

在已配置 `rl_ctrl`（含 `mujoco`、`gymnasium`、`stable-baselines3`、`scipy`、`osqp`、`imageio-ffmpeg`）的环境中一键复现：

```bash
conda activate rl_ctrl
python 02_trackA_energy_dlqr.py
python 03_trackA_train_sac.py
python 04_trackB_dlqr_mpc.py
python 05_trackB_train_rl.py
python benchmark_trackB.py
```
