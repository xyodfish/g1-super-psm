# Reproducing the G1 run

Start in the repository root with the environment in the [quick start](../README.md#run-the-demo) activated. Export `PYTHONPATH="$PWD/src"` in each new shell.

## Record and compare

```bash
python tools/showcase.py --output artifacts/walk
python tools/showcase.py --version 10900 --mjb artifacts/walk/g1.mjb --output artifacts/previous
```

Skip the first command if you already recorded the quick start. The second run reuses the compiled G1 scene. Each directory contains the scene, a `trace.npz` trajectory and a `metrics.json` report. Compare the ONNX digest and the three RMSE values with the `integrated` section in [11300](../models/11300/verification.json) or [10900](../models/10900/verification.json). Different numerical backends can produce small differences over a long rollout.

The [course](../tools/showcase.py) has seven consecutive command segments. Four 5 ms physics steps follow each policy call. Errors compare measured body-frame velocities against the original request, including the first step of each transition. The graph in the film averages ten samples for readability. Metrics use all 1,000 raw samples.

## Controller interface

Use the joint order, offsets and action scales in the matching [JSON contract](../models/11300/g1_control.json). All inputs are float32. Reset memory and previous action to zero at episode start. Keep a separate history and memory for each robot.

| Input to `g1_control.onnx` | Shape | Contents |
| --- | --- | --- |
| `history` | B × 10 × 93 | Oldest to newest observations. Repeat the first observation ten times on reset. |
| `request` | B × 5 | Forward and lateral speed in m/s, yaw rate in rad/s, gait phase and measured yaw in radians. |
| `memory` | B × 3 | Previous processed forward speed, reference yaw, heading hold flag. |

An observation concatenates body angular velocity scaled by 0.25, projected gravity, 29 joint offsets from the nominal pose, 29 joint velocities scaled by 0.05 and the 29 previous actions. Start the phase at zero. After each call advance it by `2π × 0.02 / 0.68` radians modulo 2π, including at rest.

Pass `joint_target` to the position actuators after reordering. Feed `action` into the next observation and `next_memory` into the next call. The fourth output, `policy_goal`, is the processed five-value input to the smaller `g1_psm.onnx` graph. [The CPU replay](../src/instanttrack/psm/replay.py) shows the exact sensor and actuator mapping.

## Export from the checkpoint

The following commands export the EMA controller and replay both graphs on the film course. Choose an unused export directory. The exporter checks Torch and ONNX outputs on identical inputs and records numerical errors in `verification.json`.

```bash
COURSE=$(python -c 'import json; print(json.dumps(json.load(open("models/11300/verification.json"))["segments"]))')
python -m instanttrack.psm.deploy models/11300/iter_011300.pt --export artifacts/export --segments "$COURSE"
python -m instanttrack.psm.replay --directory artifacts/export --integrated
python -m instanttrack.psm.replay --directory artifacts/export
```

## Render the film

The optional renderer uses an EGL OpenGL 3.3 context with 4× multisampling, FFmpeg with libx264, Lato and DejaVu Sans Mono. On Ubuntu the font packages are `fonts-lato` and `fonts-dejavu-core`. All three commands below use the same new recording. Choose fresh filenames for later takes.

```bash
python -m pip install moderngl==5.13.0
python tools/film.py artifacts/walk artifacts/cover.png
python tools/film.py artifacts/walk artifacts/stride.gif
python tools/film.py artifacts/walk artifacts/g1-super-psm.mp4
```

The camera follows the recorded MuJoCo poses at real time. The ground ribbon traces the smoothed pelvis path. A dark visor insert, materials, contact shadows and studio lighting are visual treatments only. The split view samples every other pose during the 1.05 m/s segment. The control loop never reads the renderer.

## Training

Only training and style scoring need the external PSM predictor. See the [pinned download and CPU check](psm_g1.md#本机运行) and the [11300 continuation recipe](psm_g1.md#从-10900-轮优化质心回摆和冲击). The latter launches GPU training. It uses a new run directory, restores model and optimizer state and refills the replay buffer. Earlier run names in the notes document the experiments. The two release directories contain the checkpoints needed for continuation.

The scene, style predictor and training logs are excluded from this repository. The scene is compiled locally from mjlab. Use the documented predictor hash before running any training job.
