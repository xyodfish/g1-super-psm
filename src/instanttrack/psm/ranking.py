"""Compare staged G1 checkpoints in the same independent MuJoCo world."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from .deploy import load, model, rollout, screen, torch_runner
from .task import DT


def gait(m, frames):
    """Geometry-based diagnostics over steady 0.8 m/s forward walking."""
    d = mj.MjData(m)
    sides = ("left", "right")
    ids = [m.body(f"robot/{k}_ankle_roll_link").id for k in sides]
    geom = np.array(
        [
            [m.geom(f"robot/{k}_foot{i}_collision").id for i in range(1, 8)]
            for k in sides
        ]
    )
    if not (m.geom_type[geom] == mj.mjtGeom.mjGEOM_CAPSULE).all():
        raise ValueError("Foot geometry changed")
    radius = m.geom_size[geom, 0]
    half = m.geom_size[geom, 1]
    feet, heights, gaps = [], [], []
    for q in frames["qpos"][50:]:
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        feet.append(d.xpos[ids].copy())
        grid = d.geom_xpos[geom, 2] - np.abs(d.geom_xmat[geom, 8]) * half - radius
        heights.append(grid.min(-1))
        forward = d.xmat[m.body("robot/pelvis").id, [0, 3]]
        gaps.append(
            (d.xpos[ids[0], :2] - d.xpos[ids[1], :2])
            @ forward
            / np.linalg.norm(forward)
        )
    z = np.stack(heights)
    low = z < 0.004
    stance = low[1:] & low[:-1]
    v = np.linalg.norm(np.diff(np.stack(feet)[:, :, :2], axis=0), axis=-1) / DT
    return {
        "vx": float(frames["measured"][50:, 0].mean()),
        "yaw_rate": float(frames["measured"][50:, 2].mean()),
        "fore_aft_std": float(np.std(gaps)),
        "swing_fraction": (z > 0.025).mean(0).tolist(),
        "clearance_p90": float(np.percentile(z, 90)),
        "both_low": float(low.all(-1).mean()),
        "stance_ankle_speed": float(v[stance].mean()) if stance.any() else 1.0,
        "arm_std": float(frames["qpos"][50:, [22, 29]].std(0).mean()),
    }


def cost(g):
    # Cap bonuses for swing and step length. Penalize skating and bouncing.
    return (
        0.45 * g["stance_ankle_speed"]
        + 0.4 * abs(g["vx"] - 0.8)
        + 0.25 * abs(g["yaw_rate"])
        + 0.24 * max(0, 1 - min(g["swing_fraction"]) / 0.18)
        + 0.24 * max(0, 1 - g["fore_aft_std"] / 0.12)
        + 0.12 * max(0, g["both_low"] - 0.45)
    )


@torch.inference_mode()
def rank(runs, output, finalists):
    m = model()
    seen = set()
    if output.is_file():
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        seen = {(r["run"], r["iteration"], r["weights"], r["stage"]) for r in rows}
    else:
        rows = []

    def record(r):
        with output.open("a") as out:
            print(json.dumps(r, allow_nan=False), file=out)
        rows.append(r)

    for run in runs:
        for row in map(json.loads, (run / "screen.jsonl").read_text().splitlines()):
            it, kind = row["iteration"], row["weights"]
            if row["falls"] or (run.name, it, kind, "gait") in seen:
                continue
            path = run / row["checkpoint"]
            actor, c = load(path, kind == "actor")
            result, frames = rollout(
                m, c, torch_runner(actor), [(5, 0.8, 0, 0)], phase=1.2
            )
            if result["fall"]:
                continue
            g = gait(m, frames)
            record(
                {
                    "stage": "gait",
                    "run": run.name,
                    "iteration": it,
                    "weights": kind,
                    "gait": g,
                    "track": row["score"],
                    "total": row["score"] + cost(g),
                }
            )
    ranking = sorted(
        (r for r in rows if r["stage"] == "gait"), key=lambda r: r["total"]
    )
    for row in ranking[:finalists]:
        run, it, kind = row["run"], row["iteration"], row["weights"]
        if (run, it, kind, "holdout") in seen:
            continue
        path = next(p for p in runs if p.name == run) / f"iter_{it:06d}.pt"
        more = screen(m, path, [0.7, 2.65, 4.8], kind == "actor")
        record(
            {
                **row,
                "stage": "holdout",
                "extra": more,
                "total": 0.25 * row["track"] + 0.75 * more["score"] + cost(row["gait"]),
            }
        )
    valid = sorted(
        (r for r in rows if r["stage"] == "holdout" and not r["extra"]["falls"]),
        key=lambda r: r["total"],
    )
    for row in (valid or ranking)[:6]:
        print({k: v for k, v in row.items() if k != "extra"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--finalists", type=int, default=8)
    args = p.parse_args()
    rank(args.runs, args.output, args.finalists)
