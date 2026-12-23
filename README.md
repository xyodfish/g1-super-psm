[![G1 Super PSM · 20-second MuJoCo film](media/cover.png)](https://github.com/xyodfish/g1-super-psm/raw/refs/heads/main/media/g1-super-psm.mp4)

# G1 Super PSM

[中文说明](README.zh-CN.md) · [Watch the full run · 1080p / 50 fps](https://github.com/xyodfish/g1-super-psm/raw/refs/heads/main/media/g1-super-psm.mp4) · [Controller weights](models/11300) · [Training and rendering](docs/reproduce.md)

A 29-joint Unitree G1 learns to follow velocity commands in MuJoCo. A differentiable world model predicts the consequences of an action. A frozen Predictive Style Matching (PSM) network supplies pose and gait targets during training. At deployment, a single ONNX controller converts sensor history and commands into joint position targets at **50 Hz**.

![One G1 rollout seen from synchronized front and side cameras](media/stride.gif)

*Front and side cameras show the same four gait cycles at a commanded 1.05 m/s. The moving line on the ground traces the pelvis path.*

## Run the demo

Use Python 3.11 on Linux. The first run builds the G1 scene from mjlab. The CPU demo needs neither a GPU nor a separate style predictor download.

```bash
git clone https://github.com/xyodfish/g1-super-psm.git
cd g1-super-psm
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
python tools/showcase.py --output artifacts/walk
```

This runs ONNX Runtime in closed loop and saves the trajectory, scene and metrics. Use a new output directory for each recording. Omit `--output` for a metrics-only run. To compare the earlier controller on the same course, run `python tools/showcase.py --version 10900`.

## One continuous course

The [film](media/g1-super-psm.mp4) shows **1,000 consecutive control steps** from the 11300 release. The G1 starts from rest, accelerates from 0.55 to 1.05 m/s, turns left and right at 0.72 m/s, walks at 0.95 m/s, then receives a stop command. The readout shows forward speed during straight segments and yaw rate during turns. The solid trace averages the last 0.2 seconds. The dashed line is the request.

| Release | Forward RMSE (m/s) | Lateral RMSE (m/s) | Yaw rate RMSE (rad/s) | Completed |
| --- | ---: | ---: | ---: | ---: |
| [11300 · 11150 EMA](models/11300/verification.json) | 0.1354 | 0.0546 | 0.0988 | 20.0 s |
| [10900 · 10650 EMA](models/10900/verification.json) | 0.1400 | 0.0538 | 0.0985 | 20.0 s |

Both controllers finished this flat-ground simulation without falling. Errors include transitions and braking. These are single-course results. They do not establish real-robot performance or resistance to external pushes.

## Inside the controller

- **Training.** [The learner](src/instanttrack/psm/learning.py) fits contact-aware dynamics to simulation data and differentiates through up to 32 imagined steps. The actor also learns from velocity errors, landing loads, foot slip, posture and balance costs.
- **Style.** [The predictor](src/instanttrack/psm/style.py) uses 25 frames of lower-body history and the command to generate upper-body and gait targets. The actor follows a separate 10-frame observation history. Neither the predictor nor the world model runs at inference.
- **Deployment.** [The integrated graph](models/11300/g1_control.onnx) includes heading feedback and braking. [The policy-only graph](models/11300/g1_psm.onnx) expects an already processed goal. Both versions include a full PyTorch checkpoint for resuming training.

See the [model interface, export, training and film recipe](docs/reproduce.md) and the [Chinese experiment notes](docs/psm_g1.md).

## Credits

The dynamics and optimization code is adapted from [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) under the [MIT license](LICENSE). The style signal uses the [Predictive Style Matching method](https://arxiv.org/abs/2606.07083) and [upstream predictor](https://github.com/simeon-ned/predictive-style-matching). The G1 model is supplied by [mjlab](https://github.com/mujocolab/mjlab) at runtime. Third-party assets retain their respective terms.
