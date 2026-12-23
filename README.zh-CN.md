<p align="center">
  <a href="README.md"><strong>English</strong></a> &nbsp;·&nbsp; <strong>🌏 简体中文</strong>
</p>

[![G1 Super PSM · 点击观看完整演示](media/cover.png)](https://github.com/xyodfish/g1-super-psm/raw/refs/heads/main/media/g1-super-psm.mp4)

<p align="center">
  <a href="https://github.com/xyodfish/g1-super-psm/raw/refs/heads/main/media/g1-super-psm.mp4"><strong>▶ 看 20 秒正片</strong></a> &nbsp;·&nbsp;
  <a href="models/11300">下载权重</a> &nbsp;·&nbsp;
  <a href="#用-cpu-跑一次">自己跑跑</a> &nbsp;·&nbsp;
  <a href="docs/psm_g1.md">训练笔记</a>
</p>

# G1 Super PSM

**「G1，走自然点，没人看你。」**

*摄影师默默打开了第二台摄像机。*

![同一段直行步态的正面与侧面，两个机位同步播放](media/stride.gif)

一台宇树 G1，两个机位，四个步态周期。指令速度是 **1.05 m/s**。盯住一只脚，就能从两个角度看它怎么落地。地上的橙线画出了骨盆走过的路线。

G1 Super PSM 是一套在 MuJoCo 里训练的 G1 速度跟踪控制器。训练时，世界模型预测迈出这一步会发生什么，PSM（Predictive Style Matching）提供步态和姿态参考。轮到 G1 自己走，一个 ONNX 控制器每 **20 毫秒**就能给出 29 个关节的位置目标。

## 🎬 先别划走，看它怎么刹车

在[完整演示 · 1080p / 50 帧](https://github.com/xyodfish/g1-super-psm/raw/refs/heads/main/media/g1-super-psm.mp4)里，**11300** 版控制器连续运行了 1,000 个控制步，中途没有重置。图里的虚线是指令，实线是最近 0.2 秒的实测均值。

| 时间 | 导演喊了什么 | 看哪里 |
| --- | --- | --- |
| **0.60 秒** | 「先慢慢走。」 | 从 0.55 m/s 起步，3.20 秒时提速到 1.05 m/s。 |
| **6.80 秒** | 「左转！对，你的左边。」 | 读数切换到偏航角速度。10.60 秒时，指令又变成右转。 |
| **14.40 秒** | 「往前走，假装刚才没绕路。」 | 画面切回前向速度，目标是 0.95 m/s。 |
| **17.60 秒** | 「停！」 | 指令瞬间归零。这时请盯住它的脚。 |

**来猜一下** 🧐 从喊停到片尾，G1 的骨盆在水平方向上挪了多远？

**A** · 8 厘米 &nbsp;&nbsp; **B** · 37 厘米 &nbsp;&nbsp; **C** · 82 厘米

<details>
<summary><strong>点开公布答案</strong></summary>

**选 B，约 37 厘米。** 这段仿真里，骨盆在 17.60 秒和 20.00 秒的两个位置投影到地面后，相距 36.9 厘米。

想自己当回裁判？跑完下面的演示，在仓库根目录执行这段 Python 就能复算。

```python
import numpy as np

with np.load("artifacts/walk/trace.npz") as trace:
    xy = trace["qpos"][:, :2]
    stop = np.flatnonzero(trace["segment"] == 6)[0]
    print(f"{100 * np.linalg.norm(xy[-1] - xy[stop - 1]):.1f} cm")
```

</details>

## 用 CPU 跑一次

准备好 Linux 和 Python 3.11 就能开走。首次运行会从 mjlab 构建 G1 平地场景。回放用 CPU 即可，训练用的风格预测器也可以先不下载。

```bash
git clone https://github.com/xyodfish/g1-super-psm.git
cd g1-super-psm
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
python tools/showcase.py --output artifacts/walk
```

脚本会保存轨迹、场景和误差报告。每次录制请指定新目录。只看指标可以省略 `--output`。想让上一版也走一遍？运行 `python tools/showcase.py --version 10900`。

## 🧠 G1 学走路时的三个问题

- **这一步迈出去，会发生什么？** [世界模型](src/instanttrack/psm/learning.py)从仿真中学习身体运动和足部接触。训练时，策略通过最多 32 步的可微预测，直接优化速度跟踪、落脚冲击、滑脚、姿态和平衡，不使用 PPO。
- **手往哪儿放？** 冻结的 [PSM 风格预测器](src/instanttrack/psm/style.py)读取过去 25 帧的下肢运动和当前指令，为上身动作和步态提供参考。
- **学会了能自己走吗？** 能。策略只用自己的 10 帧观测历史和目标。[集成控制器](models/11300/g1_control.onnx)带航向反馈和停车处理，[纯策略](models/11300/g1_psm.onnx)接收处理好的目标。推理时两者都无需加载世界模型和 PSM 预测器。

## 📋 交卷，看看成绩

两版都走完了 20 秒，全程没有跌倒。下表用全部 1,000 个控制步的原始数据计算均方根误差（RMSE），起步、转弯、刹车都算，数值越小越好。

| 检查点 · 策略来源 | 前向误差 (m/s) | 横向误差 (m/s) | 偏航角速度误差 (rad/s) |
| --- | ---: | ---: | ---: |
| [11300 · 11150 轮 EMA](models/11300/verification.json) | **0.1354** | 0.0546 | 0.0988 |
| [10900 · 10650 轮 EMA](models/10900/verification.json) | 0.1400 | **0.0538** | **0.0985** |

这条路上，11300 版前向跟得更准，10900 版横向和转向误差略低。这里只测了一次平地仿真，外力抗扰和实机表现还要另测。

[11300](models/11300) 和 [10900](models/10900) 都带可续训的 PyTorch 检查点。想给 G1 拍下一条，可以看[导出与渲染指南](docs/reproduce.md)。想继续训练，可以翻翻[中文实验记录](docs/psm_g1.md)。

## 致谢

动力学与优化代码基于 [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack)，沿用 [MIT 许可](LICENSE)。风格监督来自 [Predictive Style Matching 论文](https://arxiv.org/abs/2606.07083)及其[上游预测器](https://github.com/simeon-ned/predictive-style-matching)。[mjlab](https://github.com/mujocolab/mjlab) 在运行时提供 G1 模型。第三方素材遵循各自的许可条款。
