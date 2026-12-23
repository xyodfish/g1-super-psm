"""Standalone CPU replay. Requires numpy, onnxruntime and the matching mujoco version."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

DT = 0.02


def onnx_runner(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    return lambda h, g: sess.run(None, {"history": h, "goal": g})


class IntegratedRunner:
    """Keep memory explicit so independent robots cannot share a heading."""

    def __init__(self, path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), opts, providers=["CPUExecutionProvider"]
        )

    def step(self, history, request, memory):
        return self.session.run(
            None, {"history": history, "request": request, "memory": memory}
        )


class CourseControl:
    """50 Hz command interface. Requires relative yaw, never world XY position."""

    def __init__(self, config):
        self.gain = config["heading_gain"]
        self.delta = config["brake_delta"]
        self.cutoff = config.get("brake_cutoff", 0.5)
        self.cap = config.get("brake_cap", 0.0)
        self.forward_gain = config.get("forward_gain", 1.0)
        self.reference = None
        self.last_vx = 0.0

    def goal(self, vx, vy, yaw_rate, phase, yaw):
        if vx > 0.15 and abs(vy) < 1e-3 and abs(yaw_rate) < 1e-3:
            if self.reference is None:
                self.reference = yaw
            err = (self.reference - yaw + np.pi) % (2 * np.pi) - np.pi
            yaw_rate += np.clip(self.gain * err, -0.24, 0.24)
        else:
            self.reference = None
        if (
            vx * vx + vy * vy + yaw_rate * yaw_rate <= 0.01
            and self.last_vx > self.cutoff
        ):
            vx = max(0.0, self.last_vx - self.delta)
            if self.cap:
                vx = min(vx, self.cap)
        elif vx > 0:
            vx = vx * self.forward_gain
        self.last_vx = vx
        moving = vx * vx + vy * vy + yaw_rate * yaw_rate > 0.01
        return np.array(
            [[vx, vy, yaw_rate, np.sin(phase) * moving, np.cos(phase) * moving]],
            np.float32,
        )


def rollout(m, c, run, segments, phase=0.0, capture=False):
    joints = [m.joint("robot/" + j).id for j in c["joints"]]
    actuator_index = np.array([joints.index(int(j)) for j in m.actuator_trnid[:, 0]])
    if sorted(actuator_index) != list(range(29)):
        raise ValueError("Non-bijective actuator mapping")
    qidx = m.jnt_qposadr[joints]
    vidx = m.jnt_dofadr[joints]
    offset = np.array(c["offset"])
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    np.testing.assert_allclose(d.qpos[qidx], offset, atol=1e-6)
    mj.mj_forward(m, d)
    hist = np.zeros((1, c["hist"], c["obs"]), dtype=np.float32)
    prev = np.zeros(29, np.float32)
    control = CourseControl(c["course"]) if "course" in c else None
    memory = np.zeros((1, 3), np.float32)
    frames = []
    mat = np.zeros(9)
    for segment, (duration, vx, vy, w) in enumerate(segments):
        if c.get("gait") == "natural-v1":
            period = np.clip(
                1.12 - 0.29 * (np.hypot(vx, vy) + 0.30 * abs(w)), 0.74, 1.12
            )
            step = 2 * np.pi * DT / c.get("cycle_s", period)
        else:
            step = c["phase_step"]
        for t in range(round(duration / DT)):
            mj.mju_quat2Mat(mat, d.qpos[3:7])
            # MuJoCo free-joint angular velocity is expressed in the root frame.
            obs = np.concatenate(
                (
                    0.25 * d.qvel[3:6],
                    -mat[6:9],
                    d.qpos[qidx] - offset,
                    0.05 * d.qvel[vidx],
                    prev,
                )
            )
            if frames:
                hist[:, :-1] = hist[:, 1:]
                hist[:, -1] = obs
            else:
                hist[:] = obs
            moving = vx * vx + vy * vy + w * w > 0.01
            goal = np.array(
                [[vx, vy, w, np.sin(phase) * moving, np.cos(phase) * moving]],
                np.float32,
            )
            yaw = np.arctan2(mat[3], mat[0])
            if isinstance(run, IntegratedRunner):
                request = np.array([[vx, vy, w, phase, yaw]], np.float32)
                action, target, memory, effective = run.step(hist, request, memory)
            else:
                effective = (
                    goal if control is None else control.goal(vx, vy, w, phase, yaw)
                )
                action, target = run(hist, effective)
            if not np.isfinite(target).all():
                raise ValueError("Nonfinite output")
            d.ctrl[:] = target[0, actuator_index]
            mj.mj_step(m, d, nstep=round(DT / m.opt.timestep))
            mj.mju_quat2Mat(mat, d.qpos[3:7])
            yaw = np.arctan2(mat[3], mat[0])
            x, y = d.qvel[:2]
            measured = [
                x * np.cos(yaw) + y * np.sin(yaw),
                y * np.cos(yaw) - x * np.sin(yaw),
                mat[6:9] @ d.qvel[3:6],
            ]
            frame = {
                "qpos": d.qpos.copy(),
                "measured": np.array(measured),
                "goal": goal[0],
                "action": action[0],
                "segment": segment,
                "settled": t >= 20,
                "tilt": np.arccos(mat[8].clip(-1, 1)),
            }
            if control is not None:
                frame["policy_goal"] = effective[0]
            if capture:
                frame["history"] = hist[0].copy()
            frames.append(frame)
            prev = action[0]
            phase = (phase + step) % (2 * np.pi)
            if mat[8] < 0.5 or d.qpos[2] < 0.45:
                return summarize(frames, segments, True)
    return summarize(frames, segments, False)


def summarize(frames, segments, fall):
    arrays = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
    err = arrays["measured"] - arrays["goal"][:, :3]
    rmse = np.sqrt(np.mean(err**2, 0))
    dur = DT * len(frames)
    survival = dur / sum(s[0] for s in segments)
    tilt = np.sqrt(np.mean(arrays["tilt"] ** 2))
    da = (
        np.sqrt(np.mean(np.diff(arrays["action"], axis=0) ** 2))
        if len(frames) > 1
        else 0.0
    )
    cost = (
        rmse @ [1.0, 0.8, 0.35] + 0.5 * tilt + 0.2 * da + 3 * fall + 4 * (1 - survival)
    )
    return {
        "fall": fall,
        "seconds": dur,
        "rmse": rmse.tolist(),
        "tilt_rad": float(tilt),
        "action_delta": float(da),
        "cost": float(cost),
    }, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument("--segments", type=json.loads, help="[[seconds,vx,vy,wz], ...]")
    parser.add_argument("--phase", type=float, default=0)
    parser.add_argument(
        "--integrated",
        action="store_true",
        help="Use the combined heading feedback and joint policy ONNX",
    )
    args = parser.parse_args()
    root = args.directory
    path = root / "g1_psm.onnx"
    report = json.loads((root / "verification.json").read_text())
    c = json.loads((root / "g1_psm.json").read_text())
    digest = report["onnx_sha256"]
    if args.integrated:
        path = root / "g1_control.onnx"
        digest = report["integrated"]["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("ONNX checksum mismatch")
    m = mj.MjModel.from_binary_path(str(root / "g1.mjb"))
    if c["dt"] != DT or abs(m.opt.timestep * 4 - DT) > 1e-8:
        raise ValueError("Unexpected control frequency")
    result, frames = rollout(
        m,
        c,
        IntegratedRunner(path) if args.integrated else onnx_runner(path),
        args.segments or report["segments"],
        args.phase,
    )
    if args.segments is None and args.phase == 0 and not args.integrated:
        with np.load(root / "trajectory.npz") as expected:
            for key in ["qpos", "measured", "action"]:
                result["max_delta_" + key] = float(
                    np.abs(frames[key] - expected[key]).max()
                )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
