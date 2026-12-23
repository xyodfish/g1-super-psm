<p align="center">
  <strong>English</strong> &nbsp;·&nbsp; <a href="README.zh-CN.md"><strong>🌏 简体中文</strong></a>
</p>

[![G1 Super PSM · 20-second MuJoCo film](media/cover.png)](https://github.com/xyodfish/g1-super-psm/raw/refs/heads/main/media/g1-super-psm.mp4)

<p align="center">
  <a href="https://github.com/xyodfish/g1-super-psm/raw/refs/heads/main/media/g1-super-psm.mp4"><strong>▶ Watch the 20s film</strong></a> &nbsp;·&nbsp;
  <a href="models/11300">Weights</a> &nbsp;·&nbsp;
  <a href="#run-the-demo">Run it</a> &nbsp;·&nbsp;
  <a href="docs/reproduce.md">Make your own film</a>
</p>

# G1 Super PSM

**“G1, just walk normally. Nobody’s watching.”**

*The camera crew quietly switches on a second camera.*

![The same four gait cycles from the front and side, synchronized](media/stride.gif)

One Unitree G1, two angles, four gait cycles. The command is **1.05 m/s**. Follow the orange line to see where the pelvis went, or pick a foot and watch it land in both views.

G1 Super PSM is a velocity controller for the 29-joint G1 in MuJoCo. During training, a world model predicts what happens next and Predictive Style Matching (PSM) gives the robot a gait to aim for. At showtime, one ONNX controller handles all 29 joints at **50 Hz**.

## 🎬 Watch for the stop

In the [full take · 1080p / 50 fps](https://github.com/xyodfish/g1-super-psm/raw/refs/heads/main/media/g1-super-psm.mp4), controller **11300** gets 1,000 consecutive control steps. No resets. The dashed line shows the command. The solid line shows the last 0.2 seconds of measured motion.

| Time | Direction from the crew | What to watch |
| --- | --- | --- |
| **0.60 s** | “Easy does it.” | G1 starts at 0.55 m/s, then gets a 1.05 m/s command at 3.20 s. |
| **6.80 s** | “Left. Your left.” | The readout switches to yaw rate. At 10.60 s, the turn reverses. |
| **14.40 s** | “Straight ahead.” | Forward speed is back on screen. The target is 0.95 m/s. |
| **17.60 s** | “And… stop!” | The target drops to zero. Keep an eye on the feet. |

**Pop quiz** 🧐 How far from its position at the stop command is G1’s pelvis when the film ends?

**A** · 8 cm &nbsp;&nbsp; **B** · 37 cm &nbsp;&nbsp; **C** · 82 cm

<details>
<summary><strong>Reveal the answer</strong></summary>

**B · About 37 cm.** On this take, the pelvis ended up 36.9 cm from where it was at 17.60 s. That’s the straight-line distance between two points on the ground plane, measured from the raw simulation at 17.60 s and 20.00 s.

Want to check the tape? After running the demo, try this from the repository root.

```python
import numpy as np

with np.load("artifacts/walk/trace.npz") as trace:
    xy = trace["qpos"][:, :2]
    stop = np.flatnonzero(trace["segment"] == 6)[0]
    print(f"{100 * np.linalg.norm(xy[-1] - xy[stop - 1]):.1f} cm")
```

</details>

## Run the demo

Grab Python 3.11 on Linux. The replay runs on CPU and builds the G1 scene from mjlab. You can leave the GPU and the training predictor out of this one.

```bash
git clone https://github.com/xyodfish/g1-super-psm.git
cd g1-super-psm
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
python tools/showcase.py --output artifacts/walk
```

That saves the trajectory, scene and metrics. Use a fresh output directory for each take, or omit `--output` to print metrics only. Run `python tools/showcase.py --version 10900` to give the earlier controller the same course.

## 🧠 Who taught G1 to walk?

- **What happens if I take this step?** The [world model](src/instanttrack/psm/learning.py) learns motion and foot contact from simulation. During training the policy gets gradients through up to 32 predicted steps, accounting for tracking error, impact, foot slip, posture and balance.
- **What do I do with my arms?** The frozen [PSM predictor](src/instanttrack/psm/style.py) reads 25 frames of lower-body history and the command to suggest upper-body motion and gait targets.
- **Can I go solo?** Yes. The policy uses its own 10-frame history. The [integrated controller](models/11300/g1_control.onnx) adds heading feedback and braking. The [policy-only graph](models/11300/g1_psm.onnx) takes a processed goal. Both run without the world model or PSM predictor.

## 📋 The scorecard

Both controllers stayed upright for the full 20 seconds. The table uses all 1,000 raw samples, including starts, turns and braking. Lower root mean square error (RMSE) is better.

| Checkpoint · policy | Forward RMSE (m/s) | Lateral RMSE (m/s) | Yaw rate RMSE (rad/s) |
| --- | ---: | ---: | ---: |
| [11300 · 11150 EMA](models/11300/verification.json) | **0.1354** | 0.0546 | 0.0988 |
| [10900 · 10650 EMA](models/10900/verification.json) | 0.1400 | **0.0538** | **0.0985** |

This was one flat-ground simulation. Performance on hardware and recovery from pushes remain open questions.

Both [11300](models/11300) and [10900](models/10900) include a PyTorch checkpoint for resuming training. See the [controller interface, ONNX export and rendering guide](docs/reproduce.md) or browse the [experiment notes in Chinese](docs/psm_g1.md).

## Credits

The dynamics and optimization code is adapted from [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) under the [MIT license](LICENSE). The style signal uses the [Predictive Style Matching method](https://arxiv.org/abs/2606.07083) and [upstream predictor](https://github.com/simeon-ned/predictive-style-matching). The G1 model is supplied by [mjlab](https://github.com/mujocolab/mjlab) at runtime. Third-party assets retain their respective terms.
