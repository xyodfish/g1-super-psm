"""Run G1 predictive style matching with short-horizon InstantTrack dynamics."""

import argparse
import copy
import json
import math
import tempfile
import time
from collections import deque
from importlib.metadata import version
from pathlib import Path

import torch

from instanttrack.tasks.tracking.mdp import unflatten_state as unpack
from instanttrack.training import networks
from instanttrack.utils import rotations

from .learning import (
    Trainer,
    critic_data,
    critic_loss,
    dynamics,
    imagination,
    model_loss,
    schedule,
    update_average,
)
from .style import DT, HISTORY, LEGS, SHA, UPPER, twist
from .task import OBS, VALUE_DIM, Task, curriculum, policy
from .touchdown import install_load_head

DEFAULTS = {
    "iterations": 10000,
    "steps": 4,
    "horizon": 32,
    "capacity": 256,
    "warmup_steps": 64,
    "wm_only_iters": 500,
    "critic_warmup": 50,
    "wm_window": 8,
    "wm_steps": 10,
    "wm_batch": 2048,
    "imag_batch": 1024,
    "critic_epochs": 5,
    "critic_batch": 8192,
    "save_every": 100,
}
SCHEMA = "g1-psm-shac-v1"


def options():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    for mode in ("check", "train", "eval"):
        sub = modes.add_parser(mode)
        sub.add_argument(
            "--natural",
            action="store_true",
            help="Symmetric bounded controller, adaptive timing and sole objectives",
        )
        sub.add_argument(
            "--guide-until",
            type=int,
            default=0,
            help="Anneal extra gait guidance to zero by this absolute iteration",
        )
        sub.add_argument(
            "--polish",
            action="store_true",
            help="Fine-tune continuous velocity and turn response at a lower actor learning rate",
        )
        sub.add_argument(
            "--extension",
            action="store_true",
            help="Refine stance leg extension in the final tracking phase",
        )
        sub.add_argument(
            "--counter-swing",
            action="store_true",
            help="Coordinate forward wrist motion with the opposite leg",
        )
        sub.add_argument(
            "--mean-tracking",
            action="store_true",
            help="Penalize sustained heading-frame velocity errors over each imagined trajectory",
        )
        sub.add_argument(
            "--stop-practice",
            action="store_true",
            help="Practice immediate stops from moving replay states",
        )
        sub.add_argument(
            "--soft-landing",
            action="store_true",
            help="Reduce horizontal and descending foot velocity just before touchdown",
        )
        sub.add_argument(
            "--joint-smoothness",
            action="store_true",
            help="Reduce abrupt leg target changes and excessive hip rotation",
        )
        sub.add_argument(
            "--contact-refine",
            action="store_true",
            help="Fit substep vertical forces and emphasize touchdown dynamics",
        )
        sub.add_argument(
            "--rhythm",
            type=float,
            default=1.0,
            help="Phase and stance tracking strength during contact refinement",
        )
        sub.add_argument(
            "--load-warmup-until",
            type=int,
            default=0,
            help="Last absolute iteration devoted to contact model calibration",
        )
        sub.add_argument(
            "--cycle-s",
            type=float,
            default=0.0,
            help="Use a fixed stride period in seconds and match foot velocity",
        )
        sub.add_argument(
            "--brake-rollouts",
            action="store_true",
            help="Collect physical walk-to-stop transitions in a quarter of the environments",
        )
        sub.add_argument(
            "--heading-gain",
            type=float,
            default=0.0,
            help="Straight heading feedback in s^-1",
        )
        sub.add_argument(
            "--brake-delta",
            type=float,
            default=0.24,
            help="High-speed forward stop command reduction per control frame in m/s",
        )
        sub.add_argument(
            "--brake-cap",
            type=float,
            default=0.0,
            help="Upper bound for residual forward command while stopping, 0 disables it",
        )
        sub.add_argument(
            "--forward-gain",
            type=float,
            default=1.0,
            help="Forward-only command calibration",
        )
        sub.add_argument(
            "--brake-cutoff",
            type=float,
            default=0.5,
            help="Apply a stop request directly below this forward command in m/s",
        )
        sub.add_argument(
            "--settle-stop",
            action="store_true",
            help="Emphasize residual movement and reloading near the end of braking",
        )
        sub.add_argument(
            "--stride-polish",
            type=float,
            default=0.0,
            help="Strength of pre-contact braking, settling, and mid-stance style refinement",
        )
        sub.add_argument(
            "--landing-weight",
            type=float,
            default=0.0,
            help="Brake the sole before or during the first loaded substep",
        )
        sub.add_argument(
            "--speed-lock",
            type=float,
            default=0.0,
            help="Extra within-stride forward tracking and roll stabilization weight",
        )
        sub.add_argument(
            "--balance-weight",
            type=float,
            default=0.0,
            help="Phase-dependent sole motion, mass-centre tracking and braking",
        )
        sub.add_argument(
            "--posture-weight",
            type=float,
            default=0.0,
            help="Maintain torso alignment and control swing-foot orientation while walking",
        )
        sub.add_argument(
            "--start-from-ema",
            action="store_true",
            help="Initialize a new refinement branch from the deployed EMA, retaining optimizer state",
        )
        sub.add_argument("--refine-lr", type=float, default=1.5e-5)
        sub.add_argument("--predictor", type=Path, default=Path("data/psm/g1.pth"))
        sub.set_defaults(
            overlap=False, pi_ema=0.995, stride_weight=0.0, sole_tracking=False
        )
        sub.add_argument("--seed", type=int, default=1)
        sub.set_defaults(device="cpu", envs=8)
        if mode == "check":
            sub.set_defaults(
                **(
                    DEFAULTS
                    | {
                        "capacity": 32,
                        "warmup_steps": 32,
                        "wm_batch": 16,
                        "imag_batch": 8,
                    }
                ),
                cuda_graph=False,
                compile=False,
                bf16=False,
            )
        if mode != "check":
            sub.add_argument("--device", default="cuda:0" if mode == "train" else "cpu")
            sub.add_argument("--envs", type=int, default=2048 if mode == "train" else 8)
            sub.add_argument("--checkpoint", type=Path, required=mode == "eval")
        if mode == "train":
            sub.add_argument(
                "--reference-ema",
                action="store_true",
                help="Sample the reference checkpoint's EMA during world model calibration",
            )
            sub.add_argument(
                "--calibrate-from",
                type=Path,
                help="Fit only the WM with additional rollouts of an earlier natural G1 actor",
            )
            sub.add_argument(
                "--overlap",
                action=argparse.BooleanOptionalAction,
                default=None,
                help="Parallel WM, actor, critic and collection (default on CUDA)",
            )
            sub.add_argument(
                "--pi-ema",
                type=float,
                default=0.995,
                help="EMA decay for evaluation, 0 uses live policy",
            )
            sub.add_argument(
                "--sole-tracking",
                action="store_true",
                help="Add toe/heel clearance and robust planar velocity tracking",
            )
            sub.add_argument(
                "--stride-weight",
                type=float,
                default=0.0,
                help="Optional swing and stance refinement weight",
            )
            sub.add_argument("--run-dir", type=Path, required=True)
            for key, value in DEFAULTS.items():
                sub.add_argument("--" + key.replace("_", "-"), type=int, default=value)
            sub.add_argument(
                "--cuda-graph",
                action="store_true",
                help="Capture WM sampling, loss and backward",
            )
            sub.add_argument(
                "--compile",
                action="store_true",
                help="Compile the recurrent imagination step",
            )
            sub.add_argument(
                "--bf16",
                action="store_true",
                help="BF16 MLP matmuls on supported CUDA devices",
            )
    a = p.parse_args()
    if a.envs < 8:
        p.error("Use at least 8 environments")
    if a.contact_refine and (not a.natural or a.rhythm < 0 or a.refine_lr <= 0):
        p.error(
            "Contact refinement requires --natural, nonnegative rhythm and positive refine-lr"
        )
    if a.cycle_s and (not a.contact_refine or not 0.5 <= a.cycle_s <= 1.2):
        p.error(
            "--cycle-s requires --contact-refine and a period between 0.5 and 1.2 seconds"
        )
    if a.brake_rollouts and not (
        a.contact_refine and a.stop_practice and a.mode != "eval"
    ):
        p.error(
            "--brake-rollouts requires --contact-refine and --stop-practice in training"
        )
    if (a.brake_cap or a.forward_gain != 1.0) and (
        not a.heading_gain
        or not 0.85 <= a.forward_gain <= 1.15
        or (a.brake_cap and not a.brake_cutoff < a.brake_cap <= 1.5)
    ):
        p.error(
            "Course calibration requires heading control, gain in [0.85, 1.15] and an enabled brake cap above cutoff and at most 1.5"
        )
    min_drop = 0.03 if a.brake_cap else 0.12
    if a.heading_gain and (
        not 0 < a.heading_gain <= 8
        or not a.cycle_s
        or not min_drop <= a.brake_delta <= 1.5
    ):
        p.error(
            f"Heading hold requires cycle-s, gain in (0,8] and brake-delta in [{min_drop},1.5]"
        )
    if a.brake_cutoff != 0.5 and (
        not a.heading_gain or not 0.1 <= a.brake_cutoff <= 0.5
    ):
        p.error("--brake-cutoff requires heading control and a value in [0.1, 0.5]")
    if a.start_from_ema and (a.mode != "train" or not a.checkpoint or a.calibrate_from):
        p.error("--start-from-ema needs a training checkpoint and a policy update")
    if a.balance_weight and (
        not a.posture_weight
        or not a.contact_refine
        or not a.heading_gain
        or not 0 < a.balance_weight <= 5
    ):
        p.error(
            "--balance-weight requires posture, contact refinement, heading control and weight in (0, 5]"
        )
    if a.posture_weight and (not a.stride_polish or not 0 < a.posture_weight <= 5):
        p.error("--posture-weight requires --stride-polish and a weight in (0, 5]")
    if a.settle_stop and not a.stride_polish:
        p.error("--settle-stop requires --stride-polish")
    if a.stride_polish and (
        not a.cycle_s or not a.stop_practice or a.stride_polish < 0
    ):
        p.error("Positive stride-polish requires --cycle-s and --stop-practice")
    if a.landing_weight and (a.landing_weight < 0 or not a.contact_refine):
        p.error("Positive landing-weight requires --contact-refine")
    if a.speed_lock and (a.speed_lock < 0 or not a.cycle_s):
        p.error("Positive speed-lock requires --cycle-s")
    if a.stop_practice and not a.natural:
        p.error("--stop-practice requires --natural")
    if a.soft_landing and not a.natural:
        p.error("--soft-landing requires --natural")
    if a.joint_smoothness and not a.natural:
        p.error("--joint-smoothness requires --natural")
    if a.mean_tracking and not a.natural:
        p.error("--mean-tracking requires --natural")
    if a.counter_swing and not a.extension:
        p.error("--counter-swing requires --extension")
    if a.extension and not a.polish:
        p.error("--extension requires --polish")
    if a.polish and not a.natural:
        p.error("--polish requires --natural")
    if a.mode == "train":
        if a.reference_ema and not a.calibrate_from:
            p.error("--reference-ema requires --calibrate-from")
        if a.calibrate_from and a.envs % 8:
            p.error("Calibration requires a multiple of 8 environments")
        if a.calibrate_from and not (a.checkpoint and a.contact_refine):
            p.error("--calibrate-from requires --contact-refine and --checkpoint")
        if a.guide_until and not a.natural:
            p.error("--guide-until requires --natural")
        if a.natural and (a.sole_tracking or a.stride_weight):
            p.error("--natural replaces the older stride and sole objectives")
        if a.overlap is None:
            a.overlap = a.device.startswith("cuda")
        if not 0 <= a.stride_weight <= 2:
            p.error("Expected 0 <= stride-weight <= 2")
        if not 0 <= a.pi_ema < 1:
            p.error("Expected 0 <= pi-ema < 1")
        for key in DEFAULTS:
            if getattr(a, key) < (
                0 if key in ("wm_only_iters", "critic_warmup") else 1
            ):
                p.error("Invalid value for " + key)
        if not (
            max(HISTORY, a.wm_window) <= a.warmup_steps <= a.capacity
            and a.capacity >= a.horizon
            and a.horizon <= 32
        ):
            p.error(
                "Require max(25,wm-window) <= warmup-steps <= capacity, horizon <= min(capacity,32)"
            )
        if (a.cuda_graph or a.bf16 or a.overlap) and not a.device.startswith("cuda"):
            p.error("Overlap, CUDA Graph and BF16 require a CUDA device")
        if a.run_dir.exists():
            p.error("Choose a fresh run directory, including when resuming")
    return a


def config(a):
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}


def save(path, task, models, i, args):
    blob = dict(
        schema=SCHEMA,
        progress=schedule(i, args)[1],
        iteration=i,
        contract=task.contract,
        predictor=SHA,
        config=config(args),
        mjlab=version("mjlab"),
        rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(args.device)
        if args.device.startswith("cuda")
        else None,
        **{k: v.state_dict() for k, v in models.items()},
    )
    tmp = path.with_suffix(".partial")
    torch.save(blob, tmp)
    tmp.replace(path)


def restore(path, task, models, args):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if (
        blob.get("schema") != SCHEMA
        or (
            blob["contract"] != task.contract
            and not (
                args.mode == "train"
                and args.contact_refine
                and args.cycle_s
                and {
                    **blob["contract"],
                    "cycle_s": args.cycle_s,
                    **(
                        {"course": task.contract["course"]} if args.heading_gain else {}
                    ),
                }
                == task.contract
            )
            and not (
                args.mode == "train"
                and args.natural
                and "gait" not in blob["contract"]
                and {**blob["contract"], "gait": "natural-v1"}
                == {**task.contract, "phase_step": 2 * math.pi * DT / 0.76}
            )
        )
        or blob["predictor"] != SHA
        or blob["mjlab"] != version("mjlab")
    ):
        raise ValueError("Incompatible G1 task, predictor or mjlab version")
    if args.mode != "eval":
        if schedule(blob["iteration"], args)[1] != blob["progress"]:
            raise ValueError(
                "Checkpoint curriculum does not match the requested warmup"
            )
        for key in ("wm_only_iters", "critic_warmup", "horizon", "wm_window"):
            if getattr(args, key) != blob["config"][key]:
                raise ValueError(f"Cannot change {key} while resuming this curriculum")
        if args.pi_ema != blob["config"].get("pi_ema", args.pi_ema):
            raise ValueError(
                "Changing EMA decay would change the resumed evaluation policy"
            )
    if (
        "wm" in models
        and args.contact_refine
        and not blob["config"].get("contact_refine")
    ):
        # Only the new load head starts fresh. The rest must still load strictly.
        fresh = models["wm"].load_head.state_dict()
        blob["wm"].update({"load_head." + k: t for k, t in fresh.items()})
        blob["wm_opt"]["param_groups"].append(
            models["wm_opt"].state_dict()["param_groups"][1]
        )
    for k, v in models.items():
        source = k
        if k == "ema" and k not in blob:
            source = "actor"
        if k == "actor" and args.mode == "eval" and "ema" in blob:
            source = "ema"
        v.load_state_dict(blob[source])
        if isinstance(v, torch.optim.Optimizer):
            for group in v.param_groups:
                group["fused"] = args.device.startswith("cuda")
    torch.set_rng_state(blob["rng"])
    if args.device.startswith("cuda") and blob["cuda_rng"] is not None:
        torch.cuda.set_rng_state(blob["cuda_rng"], args.device)
    return blob["progress"] if args.mode == "eval" else blob["iteration"]


@torch.no_grad()
def metrics(data):
    mask = ~data["done"]
    state = unpack(data["y"])
    error = twist(state) - data["cmd"]
    feet = data["contact"].bool()
    count = mask.sum().clamp_min(1)
    adjacent = mask[1:] & mask[:-1]
    strikes = ((feet[1:] & ~feet[:-1]) & adjacent.unsqueeze(-1)).sum()
    left, right = [
        (LEGS + UPPER).index(side + "_shoulder_pitch_joint")
        for side in ("left", "right")
    ]
    arms = (state[4][..., left] - state[4][..., right]) * 0.5
    centered = arms - (arms * mask).sum(0) / mask.sum(0).clamp_min(1)
    rmse = (
        (error.square() * mask.unsqueeze(-1)).sum((0, 1)) / mask.sum().clamp_min(1)
    ).sqrt()
    return {
        "double_support": ((feet.all(-1) & mask).sum() / count).item(),
        "flight": ((~feet.any(-1) & mask).sum() / count).item(),
        "strikes_per_s": (strikes / (DT * adjacent.sum().clamp_min(1))).item(),
        "arm_swing_rms_rad": ((centered.square() * mask).sum() / count).sqrt().item(),
        "vx_rmse": rmse[0].item(),
        "vy_rmse": rmse[1].item(),
        "yaw_rmse": rmse[2].item(),
        "valid_steps": mask.sum().item(),
        "falls": data["fall"].sum().item(),
        "reward": data["reward"].mean().item(),
        "match": data["match"].mean().item(),
    }


def check(task, models, args):
    """Actual simulator and gradients, including asynchronous auto-reset. No optimizer steps."""
    trainer = Trainer(task, models, args)
    actor, wm, critic = models["actor"], models["wm"], models["critic"]
    replay = trainer.replay
    task.env.episode_length_buf[0] = task.env.max_episode_length - 1
    task.age[0] = HISTORY
    task.history[0] = 1
    data = task.collect(actor, 32, 3000, torch.tensor([0.55, 0.0, 0.0]))
    replay.ingest(data, actor, wm)
    assert data["done"][0, 0] and not data["fall"][0, 0]
    assert data["age"][1, 0] == 0 and data["match"].max() > 0
    _, hist = replay.starts_at(torch.tensor([1]), torch.tensor([0]), HISTORY)
    torch.testing.assert_close(
        hist["o"][0, :, :OBS], data["obs"][1, 0].expand(HISTORY, -1)
    )
    w = replay.sample_windows(8, 8)
    w["cut"][:, 0] = True
    w["mask"][:, 1:] = 0
    assert model_loss(wm, w)[0].item() == 0
    assert replay.sample_windows(8, 8, validation=True)["s"].shape[:2] == (8, 8)
    state = task.read()
    feet, _ = task.style.feet(state[4])
    torch.testing.assert_close(feet, task.foot_local(state), atol=1e-5, rtol=1e-5)
    q = state[4].detach().requires_grad_()
    if args.balance_weight:
        com, chest = task.style.balance_points((*state[:4], q, state[5]))
        grad = torch.autograd.grad((com + chest).sum(), q)[0]
        assert (
            grad.isfinite().all()
            and grad[:, :12].norm() > 0
            and grad[:, 12:].norm() > 0
        )
        torch.testing.assert_close(
            data["cmd"][0, :, 0],
            torch.full_like(data["cmd"][0, :, 0], 0.55 * args.forward_gain),
        )
    score = task.style.reward(
        (*state[:4], q, state[5]),
        task.style.feet(q)[0],
        task.history,
        data["cmd"][-1],
        task.age >= HISTORY,
        1.0,
    )
    grad = torch.autograd.grad(score.sum(), q)[0]
    assert grad.isfinite().all() and grad[:, :12].norm() > 0 and grad[:, 12:].norm() > 0
    # A newly initialized WM predicts zero residuals. Isolate the style path on
    # a disposable copy with a nonzero output head, leaving all live weights intact.
    probe = copy.deepcopy(wm).requires_grad_(False)
    probe.net[-1].reset_parameters()
    starts = replay.starts(8)
    with torch.random.fork_rng(devices=[]):
        seed = torch.get_rng_state()
        base = imagination(actor, probe, critic, task, starts, 5, 0)[0]
        torch.set_rng_state(seed)
        styled = imagination(actor, probe, critic, task, starts, 5, 3000)[0]
        style_grad = torch.autograd.grad(styled - base, actor.dec[-1].weight)[0].norm()
        assert torch.isfinite(style_grad) and style_grad > 0
    fresh = trainer.collect(4, 3000)
    assert replay.ptr == 4
    torch.testing.assert_close(
        replay.data["s"][replay._row(torch.tensor(31))], fresh["x"][-1]
    )
    trainer.publish()
    for frozen, live in (
        (trainer.collector, actor),
        (trainer.wm_imag, wm),
        (trainer.value_imag, critic),
    ):
        torch.testing.assert_close(frozen.state_dict(), live.state_dict())
        assert all(
            a.data_ptr() != b.data_ptr()
            for a, b in zip(frozen.state_dict().values(), live.state_dict().values())
        )
    wm_loss = trainer.world_backward()
    assert (
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0, error_if_nonfinite=True)
        > 0
    )
    wm.zero_grad()
    loss, x, r, d, alive, survival, style = trainer.imagine(32, 3000)
    assert style > 0 and not x.requires_grad and not r.requires_grad
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        actor.parameters(), 1.0, error_if_nonfinite=True
    )
    assert norm > 0 and all(
        p.grad is None for net in (wm, critic) for p in net.parameters()
    )
    inputs, targets, weights = critic_data(critic, trainer.value_imag, x, r, d, alive)
    torch.testing.assert_close(
        targets.view_as(r)[-1],
        (r[-1] + 0.99 * (1 - d[-1]) * trainer.value_imag(x[-1]).clamp(-5, 20)).clamp(
            -5, 20
        ),
    )
    assert critic.norm.count == x.shape[1] and trainer.value_imag.norm.count == 0
    vloss = critic_loss(critic, inputs, targets, weights)
    torch.testing.assert_close(
        vloss,
        ((critic(x[:-1]).flatten() - targets).square() * weights).sum() / weights.sum(),
    )
    update_average(models["ema"], actor, 0.0)
    torch.testing.assert_close(models["ema"].state_dict(), actor.state_dict())
    vloss.backward()
    assert (
        torch.nn.utils.clip_grad_norm_(
            critic.parameters(), 1.0, error_if_nonfinite=True
        )
        > 0
    )
    assert schedule(500, args) == ("wm", 0, 5) and schedule(550, args) == (
        "critic",
        0,
        5,
    )
    assert schedule(551, args) == ("actor", 1, 5) and schedule(2150, args) == (
        "actor",
        1600,
        32,
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "check.pt"
        save(path, task, models, 3000, args)
        copied = build("cpu", args.natural, args.contact_refine)
        iteration = restore(path, task, copied, args)
        assert iteration == 3000
        for k in models:
            torch.testing.assert_close(models[k].state_dict(), copied[k].state_dict())
    print(
        json.dumps(
            dict(
                **metrics(data),
                wm_loss=wm_loss.item(),
                imag_return=-loss.item(),
                actor_grad=norm.item(),
                probe_style_grad=style_grad.item(),
                value_loss=vloss.item(),
                imag_style=style.item(),
                survival=survival.item(),
                optimizer_steps=0,
            ),
            allow_nan=False,
        )
    )


def build(device, natural=False, contact_refine=False):
    actor = policy(natural).to(device)
    wm = dynamics().to(device)
    critic = networks.Critic(VALUE_DIM).to(device)

    def adam(net, lr):
        return torch.optim.Adam(
            net.parameters(), lr=lr, fused=device.startswith("cuda")
        )

    wm_opt = adam(wm, 2e-4)
    if contact_refine:
        install_load_head(wm, wm_opt)
    return {
        "actor": actor,
        "ema": copy.deepcopy(actor).requires_grad_(False),
        "wm": wm,
        "critic": critic,
        "pi_opt": adam(actor, 2e-4),
        "wm_opt": wm_opt,
        "value_opt": adam(critic, 3e-4),
    }


def train(task, models, args):
    start = restore(args.checkpoint, task, models, args) if args.checkpoint else 0
    if args.start_from_ema:
        models["actor"].load_state_dict(models["ema"].state_dict())
    if args.polish:
        for group in models["pi_opt"].param_groups:
            group["lr"] = 3e-5 if args.extension else 6e-5
    if args.contact_refine:
        models["wm_opt"].param_groups[0]["lr"] = 5e-5
        models["pi_opt"].param_groups[0]["lr"] = args.refine_lr
    if start >= args.iterations:
        raise ValueError("--iterations must exceed checkpoint iteration")
    if args.calibrate_from:
        ref = torch.load(args.calibrate_from, map_location="cpu", weights_only=True)
        contract = dict(ref["contract"])
        source_cycle = contract.pop("cycle_s", 0.0)
        contract.pop("course", None)
        if (
            contract
            != {
                k: v for k, v in task.contract.items() if k not in ("cycle_s", "course")
            }
            or ref["predictor"] != SHA
            or ref["schema"] != SCHEMA
        ):
            raise ValueError("Incompatible reference actor")
        reference = copy.deepcopy(models["actor"]).requires_grad_(False)
        reference.load_state_dict(ref["ema" if args.reference_ema else "actor"])
        task.calibration = (reference, source_cycle, models["ema"])
        models["wm_opt"].param_groups[0]["lr"] = 3e-5
        models["wm_opt"].param_groups[1]["lr"] = 2e-4
    elif args.contact_refine:
        models["wm_opt"].param_groups[1]["lr"] = 6e-4
    if args.stride_polish:
        models["wm_opt"].param_groups[0]["lr"] = 2e-5
        models["wm_opt"].param_groups[1]["lr"] = 2e-4
    trainer = Trainer(task, models, args)
    progress = schedule(start, args)[1]
    task.set_range(progress)
    task.env.reset()
    task.env.episode_length_buf.random_(0, task.env.max_episode_length)
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=False)
    (run / "config.json").write_text(
        json.dumps(
            dict(
                **config(args),
                contract=task.contract,
                mjlab=version("mjlab"),
                predictor_sha=SHA,
            ),
            indent=2,
        )
    )
    print(
        f"Filling {args.warmup_steps} replay rows, starting after completed iteration {start}",
        flush=True,
    )
    trainer.collect(args.warmup_steps, progress)
    durations = deque(maxlen=100)
    previous = None
    last = time.monotonic()
    with (run / "metrics.jsonl").open("x", buffering=1) as log:
        for i in range(start + 1, args.iterations + 1):
            t = time.monotonic()
            progress = schedule(i, args)[1]
            data, stats = trainer.iteration(i)
            row = dict(
                iteration=i,
                progress=progress,
                style_weight=curriculum(progress)[0],
                **metrics(data),
                **stats,
            )
            row["steps_per_s"] = round(args.envs * args.steps / (time.monotonic() - t))
            # Include checkpoint/log I/O from the previous iteration. Do not
            # extrapolate the short WM warmup to the much longer full rollout.
            now = time.monotonic()
            stage = (stats["stage"], stats["horizon"], progress > 300)
            if stage != previous:
                durations.clear()
                previous = stage
            else:
                durations.append(now - last)
            last = now
            if durations:
                rate = len(durations) / sum(durations)
                row["it_per_s"] = round(rate, 3)
                if stage == ("actor", args.horizon, True) and len(durations) >= 50:
                    row["eta_minutes"] = round((args.iterations - i) / rate / 60, 1)
            line = json.dumps(row, allow_nan=False)
            print(line, flush=True)
            print(line, file=log)
            if i % args.save_every == 0 or i == args.iterations:
                save(run / f"iter_{i:06d}.pt", task, models, i, args)


def main():
    args = options()
    if args.mode == "check" and not __debug__:
        raise RuntimeError("Run check with Python assertions enabled")
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device if ":" in args.device else "cuda:0")
        networks.RunningNorm.no_sync = True
        rotations.ELEMENTWISE = getattr(args, "compile", False)
        torch.set_float32_matmul_precision("high")
        if getattr(args, "bf16", False):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("BF16 is unsupported on the selected device")
            networks.AMP_DTYPE = torch.bfloat16
    torch.manual_seed(args.seed)
    if args.mode == "eval":
        contract = torch.load(args.checkpoint, map_location="cpu", weights_only=True)[
            "contract"
        ]
        args.natural = contract.get("gait") == "natural-v1"
        args.cycle_s = contract.get("cycle_s", 0.0)
        args.heading_gain = contract.get("course", {}).get("heading_gain", 0.0)
        args.brake_delta = contract.get("course", {}).get("brake_delta", 0.24)
        args.brake_cutoff = contract.get("course", {}).get("brake_cutoff", 0.5)
        args.forward_gain = contract.get("course", {}).get("forward_gain", 1.0)
        args.brake_cap = contract.get("course", {}).get("brake_cap", 0.0)
    task = Task(
        args.envs,
        args.device,
        args.predictor,
        args.seed,
        evaluate=args.mode == "eval",
        natural=args.natural,
        stop_practice=args.stop_practice,
        contact_refine=args.contact_refine,
        cycle_s=args.cycle_s,
        brake_rollouts=args.brake_rollouts,
        heading_gain=args.heading_gain,
        brake_delta=args.brake_delta,
        brake_cutoff=args.brake_cutoff,
        forward_gain=args.forward_gain,
        brake_cap=args.brake_cap,
    )
    try:
        if args.mode == "eval":
            actor = policy(args.natural).to(args.device).eval()
            i = restore(args.checkpoint, task, {"actor": actor}, args)
            for cmd in (
                (0.45, 0.0, 0.0),
                (1.1, 0.0, 0.0),
                (0.6, 0.0, 0.7),
                (0.0, 0.35, 0.0),
                (-0.35, 0.0, 0.0),
                (0.0, 0.0, 0.0),
            ):
                data = task.collect(
                    actor, 150, i, torch.tensor(cmd, device=args.device)
                )
                print(
                    json.dumps(dict(command=cmd, **metrics(data)), allow_nan=False),
                    flush=True,
                )
        elif args.mode == "check":
            check(task, build(args.device, args.natural, args.contact_refine), args)
        else:
            train(task, build(args.device, args.natural, args.contact_refine), args)
    finally:
        task.env.close()


if __name__ == "__main__":
    main()
