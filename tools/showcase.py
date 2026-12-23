"""Replay the public G1 controllers on the continuous showcase course."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from instanttrack.psm.replay import DT, IntegratedRunner, rollout

# duration [s], forward [m/s], lateral [m/s], yaw rate [rad/s]
COURSE = [
    [0.6, 0, 0, 0],
    [2.6, 0.55, 0, 0],
    [3.6, 1.05, 0, 0],
    [3.8, 0.72, 0, 0.48],
    [3.8, 0.72, 0, -0.48],
    [3.2, 0.95, 0, 0],
    [2.4, 0, 0, 0],
]
ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("11300", "10900"), default="11300")
    parser.add_argument(
        "--mjb",
        type=Path,
        help="Local G1 compiled by psm.deploy (otherwise build from mjlab)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="New folder for the simulation trace, metrics and G1 scene",
    )
    args = parser.parse_args()
    directory = ROOT / "models" / args.version
    file = directory / "g1_control.onnx"
    contract = json.loads(file.with_suffix(".json").read_text())
    if args.mjb:
        m = mj.MjModel.from_binary_path(str(args.mjb))
    else:
        from instanttrack.psm.deploy import model

        m = model()
    if m.nu != 29 or m.nq != 36 or not np.isclose(m.opt.timestep * 4, DT):
        raise ValueError("Expected the G1 flat task with four 5 ms substeps")
    report, trace = rollout(m, contract, IntegratedRunner(file), COURSE)
    report.update(
        version=args.version,
        frames=len(trace["qpos"]),
        dt=DT,
        commands=COURSE,
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
    )
    if args.output:
        args.output.mkdir(exist_ok=False, parents=True)
        np.savez_compressed(args.output / "trace.npz", **trace)
        mj.mj_saveModel(m, str(args.output / "g1.mjb"))
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if report["fall"] or report["frames"] != round(sum(seg[0] for seg in COURSE) / DT):
        raise SystemExit("Course incomplete")


if __name__ == "__main__":
    main()
