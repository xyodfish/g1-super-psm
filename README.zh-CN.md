[![G1 Super PSM · 点击观看完整演示](media/cover.png)](https://github.com/xyodfish/g1-super-psm/raw/refs/heads/main/media/g1-super-psm.mp4)

# G1 Super PSM

[English](README.md) · [完整演示 · 1080p / 50 帧](https://github.com/xyodfish/g1-super-psm/raw/refs/heads/main/media/g1-super-psm.mp4) · [推荐权重](models/11300) · [导出与渲染](docs/reproduce.md) · [训练笔记](docs/psm_g1.md)

给宇树 G1 一组前进、横移和转向速度指令，控制器每 20 毫秒输出 29 个关节的位置目标。训练时，世界模型负责预测动作后果，冻结的 PSM 风格预测器给出步态和上身姿态参考。部署时只运行一个 ONNX 控制器。

![同一段直行步态，正面与侧面同步播放](media/stride.gif)

*同一次仿真的正面与侧面，指令速度为 1.05 m/s，画面覆盖四个步态周期。地上的彩色线条是骨盆运动轨迹。*

## 用 CPU 跑一次

在 Linux 上使用 Python 3.11。首次运行会从 mjlab 构建 G1 平地场景。回放无需显卡，也无需单独下载风格预测器。

```bash
git clone https://github.com/xyodfish/g1-super-psm.git
cd g1-super-psm
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
python tools/showcase.py --output artifacts/walk
```

脚本用 ONNX Runtime 在 MuJoCo 中闭环控制 G1，保存场景、轨迹和误差报告。每次录制请指定新目录。只看指标时可以省略 `--output`。运行 `python tools/showcase.py --version 10900` 可用上一版控制器走同一条路线。

## 看懂这段演示

[正片](media/g1-super-psm.mp4)记录了 11300 版连续 1,000 个控制步。G1 从静止起步，先以 0.55 m/s 行走，再加速至 1.05 m/s。随后以 0.72 m/s 左转、右转，恢复 0.95 m/s 直行，最后接收停车指令。

直行时看前向速度，转向时看偏航角速度。虚线是指令，实线是最近 0.2 秒的实测均值。下表用每一步的原始数据计算均方根误差，计入起步、换速、转弯和制动过程。

| 版本与策略来源 | 前向误差 (m/s) | 横向误差 (m/s) | 偏航角速度误差 (rad/s) | 完成时长 |
| --- | ---: | ---: | ---: | ---: |
| [11300 · 11150 轮 EMA](models/11300/verification.json) | 0.1354 | 0.0546 | 0.0988 | 20.0 秒 |
| [10900 · 10650 轮 EMA](models/10900/verification.json) | 0.1400 | 0.0538 | 0.0985 | 20.0 秒 |

两版都全程未跌倒。11300 版在这条路线上前向误差较低，10900 版的横向和转向误差略低。这里只测了单次平地仿真，无法据此判断外力抗扰能力或实机表现。

## 训练和部署

- [世界模型](src/instanttrack/psm/learning.py)从仿真采样学习动力学和足部接触。策略通过可微的多步预测直接优化速度跟踪、落脚载荷、滑脚、姿态与平衡等目标，训练中不使用 PPO。
- [PSM 风格预测器](src/instanttrack/psm/style.py)根据 25 帧下肢历史和指令提供风格参考。策略使用独立的 10 帧观测历史。推理时无需加载世界模型或风格预测器。
- [集成控制器](models/11300/g1_control.onnx)带直行航向反馈和停车处理。[纯策略](models/11300/g1_psm.onnx)接收已处理的目标。两个版本均提供可续训的 PyTorch 检查点。

[复现说明](docs/reproduce.md)包含输入输出、ONNX 导出与视频渲染命令。[中文实验记录](docs/psm_g1.md)包含预测器获取方式、训练设置、历次实验和续训命令。

## 致谢

动力学与优化代码基于 [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack)，沿用 [MIT 许可](LICENSE)。风格监督来自 [Predictive Style Matching 论文](https://arxiv.org/abs/2606.07083)及其[上游预测器](https://github.com/simeon-ned/predictive-style-matching)。[mjlab](https://github.com/mujocolab/mjlab) 在运行时提供 G1 模型。第三方素材遵循各自的许可条款。
