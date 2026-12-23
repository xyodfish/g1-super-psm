"""Physical and style audit of a completed G1 demo, independent of training rewards."""

import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from .deploy import DEMO, load, model, rollout, torch_runner
from .style import FEET, LEGS, SIDES, UPPER, Predictor
from .task import policy


def longest(mask):
    edges = np.diff(np.r_[0, mask, 0])
    return int((np.where(edges == -1)[0] - np.where(edges == 1)[0]).max(initial=0))


def physical(m, c, fr, *, measure_slip=False):
    """Re-integrate the controls. Require the pose to agree on every frame."""
    assert (
        [m.joint(i).name[6:] for i in range(1, m.njnt)]
        == list(LEGS + UPPER)
        == list(c["joints"])
    )
    feet = [m.body("robot/" + k).id for k in FEET]
    hands = [m.body(f"robot/{s}_wrist_yaw_link").id for s in SIDES]
    torso = m.body("robot/torso_link").id
    ids = np.array(
        [
            [m.geom(f"robot/{s}_foot{i}_collision").id for i in range(1, 8)]
            for s in SIDES
        ]
    )
    idmap = {g: divmod(j, 7) for j, g in enumerate(ids.flatten())}
    af = m.actuator_trnid[:, 0] - 1
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    mj.mj_forward(m, d)
    controls = (
        np.array(c["offset"], np.float32)
        + np.array(c["scale"], np.float32) * fr["action"]
    )
    n = len(controls)
    grf = np.zeros((n, 4, 2, 7))
    slip = np.zeros((n, 4, 2)) if measure_slip else None
    limit = np.zeros((n, 4, 29))
    sub_q = np.zeros_like(limit)
    pos = np.empty((n, m.nbody, 3))
    rot = np.empty((n, m.nbody, 3, 3))
    z = np.empty((n, 2))
    out = np.empty(6)
    for t, u in enumerate(controls):
        d.ctrl[:] = u[af]
        for j in range(4):
            mj.mj_step(m, d)
            sub_q[t, j] = d.qpos[7:]
            for idx in np.flatnonzero(
                d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT
            ):
                limit[t, j, d.efc_id[idx] - 1] += abs(d.efc_force[idx])
            for idx, contact in enumerate(d.contact):
                g1, g2 = contact.geom
                if g1 in idmap and m.geom_bodyid[g2] <= 1:
                    g = g1
                elif g2 in idmap and m.geom_bodyid[g1] <= 1:
                    g = g2
                else:
                    continue
                mj.mj_contactForce(m, d, idx, out)
                grf[t, j][idmap[g]] += out[0]
                if measure_slip:
                    b = m.geom_bodyid[g]
                    arm = contact.pos - d.subtree_com[m.body_rootid[b]]
                    velocity = d.cvel[b, 3:] + np.cross(d.cvel[b, :3], arm)
                    slip[t, j, idmap[g][0]] += out[0] * np.linalg.norm(velocity[:2])
        mj.mj_fwdPosition(m, d)
        pos[t] = d.xpos
        rot[t] = d.xmat.reshape(-1, 3, 3)
        z[t] = (
            d.geom_xpos[ids, 2]
            - abs(d.geom_xmat[ids, 8]) * m.geom_size[ids, 1]
            - m.geom_size[ids, 0]
        ).min(-1)
    np.testing.assert_allclose(sub_q[:, -1], fr["qpos"][:, 7:], atol=1e-9, rtol=0)
    root = rot[:, m.body("robot/pelvis").id]
    yaw = np.unwrap(np.arctan2(root[:, 1, 0], root[:, 0, 0]))
    hand_x = (
        (pos[:, hands] - fr["qpos"][:, None, :3])
        * np.stack((np.cos(yaw), np.sin(yaw), np.zeros(n)), -1)[:, None]
    ).sum(-1)
    local = (pos[:, feet] - fr["qpos"][:, None, :3]) @ root

    def angles(r):
        return np.rad2deg(
            np.stack(
                (
                    np.arctan2(r[..., 2, 1], r[..., 2, 2]),
                    np.arcsin((-r[..., 2, 0]).clip(-1, 1)),
                ),
                -1,
            )
        )

    def relative_yaw(r):
        angle = np.arctan2(r[..., 1, 0], r[..., 0, 0]) - yaw[:, None]
        return np.rad2deg((angle + np.pi) % (2 * np.pi) - np.pi)

    return {
        "foot_yaw": relative_yaw(rot[:, feet]),
        "chest_yaw": relative_yaw(rot[:, [torso]])[:, 0],
        "grf": grf,
        "slip": slip / grf.sum(-1).clip(min=1e-9) if measure_slip else None,
        "limit": limit,
        "sub_q": sub_q,
        "foot": angles(rot[:, feet]),
        "torso": angles(rot[:, torso]),
        "z": z,
        "local": local,
        "hand_x": hand_x,
        "yaw": np.rad2deg(yaw),
        "controls": controls,
    }


def quality(m, fr, a, predict):
    q = fr["qpos"][:, 7:]
    k = (fr["segment"] == 2) & fr["settled"]
    L = a["limit"].reshape(-1, 29)
    lo, hi = m.jnt_range[1:].T
    excess = np.rad2deg(np.maximum(lo - a["sub_q"], a["sub_q"] - hi))
    hist = np.c_[q[:, :4], q[:, 6:10], a["local"].reshape(-1, 6), fr["measured"]]
    pred, _ = predict(
        torch.Tensor(hist[:-1]).unfold(0, 25, 1).transpose(1, 2),
        torch.Tensor(fr["goal"][25:, :3]),
    )
    werr = np.rad2deg(pred.numpy()[:, [7, 14]] - q[25:, [19, 26]])
    grf = a["grf"][k].sum((0, 1))
    share = grf / grf.sum(-1, keepdims=True).clip(min=1)
    stance = a["grf"][k, -1].sum(-1) > 60
    roll = (abs(a["foot"][k, :, 0]) * stance).sum(0) / stance.sum(0).clip(min=1)
    wrist = np.sqrt((werr[k[25:]] ** 2).mean(0))
    tors = a["torso"][k]
    with torch.random.fork_rng(devices=[]):
        net = policy(natural=True)
    scaled = (fr["action"] - net.bias.numpy()) / net.width.numpy()
    return {
        "peak_excess": max(0, float(excess.max())),
        "limit_ms": 5 * max(longest(x > 0) for x in L.T),
        "over_frames": int((excess[:, -1] > 0.5).any(1).sum()),
        "roll": roll.tolist(),
        "edge": np.maximum(share[:, :2].sum(1), share[:, -2:].sum(1)).tolist(),
        "wrist": wrist.tolist(),
        "saturation": float(
            (abs(scaled[:, [19, 20, 21, 26, 27, 28]]) > 3.95 / 4).mean(0).max()
        ),
        "swing": (a["z"][k] > 0.025).mean(0).tolist(),
        "arm": np.ptp(a["hand_x"][k], 0).tolist(),
        "torso_range": np.ptp(tors, 0).tolist(),
        "vx": float(fr["measured"][k, 0].mean()),
        "step_std": float(np.std(a["local"][k, 0, 0] - a["local"][k, 1, 0])),
        "stop": float(
            abs(a["yaw"][-1] - a["yaw"][np.flatnonzero(fr["segment"] == 6)[0] - 1])
        ),
    }


def physical_pass(g):
    return (
        g["peak_excess"] <= 0.5
        and g["limit_ms"] < 40
        and max(g["roll"]) < 5
        and max(g["edge"]) < 0.70
        and g["saturation"] < 0.01
        and max(g["wrist"]) < 25
        and min(g["swing"]) > 0.10
        and g["step_std"] > 0.10
    )


def score(result, g):
    vx, vy, w = result["rmse"]
    return float(
        vx
        + 0.8 * vy
        + 0.4 * w
        + 0.3 * abs(g["vx"] - 0.9)
        + 0.01 * g["stop"]
        + 0.004 * max(g["roll"])
        + 0.003 * max(g["wrist"])
        + 0.004 * sum(g["torso_range"])
        + 0.4 * max(0, 0.11 - min(g["arm"]))
        + 0.4 * max(0, 0.22 - min(g["swing"]))
    )


@torch.inference_mode()
def run_checks(run, watch):
    m = model()
    pred = Predictor(Path("data/psm/g1.pth"))
    path = run / "physical.jsonl"
    done = (
        {
            (r["iteration"], r["weights"])
            for r in map(json.loads, path.read_text().splitlines())
        }
        if path.exists()
        else set()
    )
    while True:
        finished = not watch or "Exit " in run.with_suffix(".log").read_text()[-100:]
        for file in sorted(run.glob("iter_*.pt")):
            it = int(file.stem.split("_")[1])
            for kind in ("actor", "ema"):
                if (it, kind) in done:
                    continue
                net, c = load(file, kind == "actor")
                result, fr = rollout(m, c, torch_runner(net), DEMO)
                row = dict(iteration=it, weights=kind, **result)
                if not result["fall"]:
                    a = physical(m, c, fr)
                    g = quality(m, fr, a, pred)
                    row.update(g=g, passed=physical_pass(g), score=score(result, g))
                with path.open("a") as f:
                    print(json.dumps(row, allow_nan=False), file=f)
                print(
                    it,
                    kind,
                    round(result["seconds"], 1),
                    round(row.get("score", 99), 3),
                    row.get("passed"),
                    flush=True,
                )
                done.add((it, kind))
        if finished:
            break
        time.sleep(8)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    run_checks(args.run, args.watch)
