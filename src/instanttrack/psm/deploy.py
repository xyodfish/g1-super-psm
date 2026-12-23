"""Evaluate G1 checkpoints and run exported policies closed-loop in native MuJoCo."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from torch import nn

from .replay import onnx_runner, rollout
from .task import DT, GOAL, HIST, OBS, bounded, policy

# Segment length in seconds and commanded vx, vy, yaw rate. No resets within a trial.
TRIALS = {
    "straight": [
        (1, 0, 0, 0),
        (3, 0.45, 0, 0),
        (4, 0.85, 0, 0),
        (3, 1.15, 0, 0),
        (2, 0, 0, 0),
    ],
    "turn": [(3, 0.7, 0, 0), (3, 0.65, 0, 0.55), (3, 0.65, 0, -0.55), (2, 0, 0, 0)],
    "lateral": [
        (2, 0.4, 0, 0),
        (2, 0, 0.3, 0),
        (2, 0, -0.3, 0),
        (2, -0.3, 0, 0),
        (2, 0, 0, 0),
    ],
    "hold": [(5, 0, 0, 0)],
}
DEMO = [
    (1, 0, 0, 0),
    (3, 0.45, 0, 0),
    (4, 0.9, 0, 0),
    (3, 0.65, 0, 0.5),
    (3, 0.65, 0, -0.5),
    (2, 0.45, 0, 0),
    (2, 0, 0, 0),
]


def model():
    from mjlab.scene import Scene
    from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg

    cfg = unitree_g1_flat_env_cfg(play=True)
    cfg.scene.num_envs = 1
    m = Scene(cfg.scene, device="cpu").compile()
    cfg.sim.mujoco.apply(m)
    if m.nu != 29 or m.nq != 36 or abs(cfg.decimation * m.opt.timestep - DT) > 1e-8:
        raise ValueError("Unexpected G1 simulation contract")
    return m


class Controller(nn.Module):
    def __init__(self, actor, contract):
        super().__init__()
        self.actor = actor
        self.register_buffer("offset", torch.tensor(contract["offset"]))
        self.register_buffer("scale", torch.tensor(contract["scale"]))

    def forward(self, history, goal):
        action = bounded(self.actor(history, goal), self.actor)
        return action, self.offset + self.scale * action


class CourseController(nn.Module):
    """Single graph for hosts taking heading from IMU or odometry."""

    def __init__(self, policy_net, c):
        super().__init__()
        self.control = policy_net
        self.gain = c["course"]["heading_gain"]
        self.delta = c["course"]["brake_delta"]
        self.cutoff = c["course"].get("brake_cutoff", 0.5)
        self.cap = c["course"].get("brake_cap", 0.0)
        self.forward_gain = c["course"].get("forward_gain", 1.0)

    def forward(self, history, request, memory):
        vx, vy, w, phase, yaw = request.unbind(-1)
        last, ref, holding = memory.unbind(-1)
        line = (vx > 0.15) & (vy.abs() < 1e-3) & (w.abs() < 1e-3)
        desired = torch.where(line & (holding > 0.5), ref, yaw)
        err = (desired - yaw + torch.pi) % (2 * torch.pi) - torch.pi
        w = w + (err * self.gain).clamp(-0.24, 0.24)
        stop = (vx.square() + vy.square() + w.square() <= 0.01) & (last > self.cutoff)
        slower = (last - self.delta).relu()
        if self.cap:
            slower = slower.clamp_max(self.cap)
        if self.forward_gain != 1.0:
            vx = torch.where(vx > 0, vx * self.forward_gain, vx)
        vx = torch.where(stop, slower, vx)
        moving = (vx.square() + vy.square() + w.square() > 0.01).float()
        goal = torch.stack((vx, vy, w, phase.sin() * moving, phase.cos() * moving), -1)
        action, target = self.control(history, goal)
        return action, target, torch.stack((vx, desired, line.float()), -1), goal


def load(path, live=False):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["schema"] != "g1-psm-shac-v1":
        raise ValueError("Expected G1 SHAC checkpoint")
    actor = policy(state["contract"].get("gait") == "natural-v1")
    key = "actor" if live or "ema" not in state else "ema"
    actor.load_state_dict(state[key])
    c = state["contract"]
    if (c["hist"], c["obs"], c["goal"], c["dt"]) != (HIST, OBS, GOAL, DT):
        raise ValueError("Unexpected observation layout")
    return Controller(actor, c).eval(), dict(
        c, iteration=state["iteration"], weights=key
    )


def torch_runner(net):
    def infer(h, g):
        return tuple(y.numpy() for y in net(torch.from_numpy(h), torch.from_numpy(g)))

    return infer


def export(net, c, dest, *, integrated=False):
    import onnx

    h = torch.zeros(1, HIST, OBS)
    g = torch.zeros(1, GOAL)
    inputs = ["history", "goal"]
    outputs = ["action", "joint_target"]
    sample = (h, g)
    if integrated:
        net = CourseController(net, c).eval()
        sample = (h, g, torch.zeros(1, 3))
        inputs = ["history", "request", "memory"]
        outputs.extend(["next_memory", "policy_goal"])
        c = dict(
            c,
            request=["vx", "vy", "yaw_rate", "phase_rad", "yaw_rad"],
            memory=["last_vx", "reference_yaw", "holding"],
        )
    torch.onnx.export(
        net,
        sample,
        str(dest),
        input_names=inputs,
        output_names=outputs,
        opset_version=17,
        dynamo=False,
        dynamic_axes={k: {0: "batch"} for k in inputs + outputs},
    )
    graph = onnx.load(str(dest))
    onnx.helper.set_model_props(graph, {"g1_contract": json.dumps(c)})
    onnx.checker.check_model(graph, full_check=True)
    onnx.save(graph, str(dest))
    dest.with_suffix(".json").write_text(json.dumps(c, indent=2))


@torch.inference_mode()
def screen(m, path, phases, live=False):
    net, c = load(path, live)
    infer = torch_runner(net)
    results = {}
    for phase in phases:
        for name, segments in TRIALS.items():
            results[f"{name}_{phase:.3f}"] = rollout(m, c, infer, segments, phase)[0]
    return {
        "checkpoint": path.name,
        "weights": c["weights"],
        "iteration": c["iteration"],
        "falls": sum(r["fall"] for r in results.values()),
        "score": float(np.mean([r["cost"] for r in results.values()])),
        "results": results,
    }


@torch.inference_mode()
def deliver(m, path, dest, live, segments):
    net, c = load(path, live)
    c["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    dest.mkdir(parents=True, exist_ok=False)
    mj.mj_saveModel(m, str(dest / "g1.mjb"))
    file = dest / "g1_psm.onnx"
    export(net, c, file)
    ort = onnx_runner(file)
    result, frames = rollout(m, c, ort, segments, capture=True)
    h, g = frames.pop("history"), frames.get("policy_goal", frames["goal"])
    errors = {}
    for name, a, b in zip(
        ("action", "joint_target"), torch_runner(net)(h, g), ort(h, g)
    ):
        np.testing.assert_allclose(a, b, rtol=2e-4, atol=2e-5)
        errors[name] = float(np.max(np.abs(a - b)))
    np.savez_compressed(dest / "trajectory.npz", **frames)
    report = {
        "onnx_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "segments": segments,
        "max_abs_error": errors,
        "frames": len(h),
        "demo": result,
    }
    if "course" in c:
        from .replay import IntegratedRunner

        full = dest / "g1_control.onnx"
        export(net, c, full, integrated=True)
        runner = IntegratedRunner(full)
        integrated, trace = rollout(m, c, runner, segments, capture=True)
        if integrated["fall"] or len(trace["qpos"]) != len(h):
            raise RuntimeError("Integrated controller failed closed-loop replay")
        # Check both graphs at identical inputs, independently of trajectory drift.
        raw = torch_runner(net)(trace["history"], trace["policy_goal"])
        np.testing.assert_allclose(raw[0], trace["action"], rtol=2e-4, atol=2e-5)
        report["integrated"] = {
            "sha256": hashlib.sha256(full.read_bytes()).hexdigest(),
            "demo": integrated,
            "max_action_error": float(np.abs(raw[0] - trace["action"]).max()),
        }
    (dest / "verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--phases", nargs="+", type=float, default=[0.0])
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--export", type=Path)
    parser.add_argument("--segments", type=json.loads, default=DEMO)
    a = parser.parse_args()
    m = model()
    if a.export:
        if len(a.checkpoints) != 1:
            parser.error("Export exactly one checkpoint")
        deliver(m, a.checkpoints[0], a.export, a.live, a.segments)
    else:
        for path in a.checkpoints:
            print(json.dumps(screen(m, path, a.phases, a.live)), flush=True)


if __name__ == "__main__":
    main()
