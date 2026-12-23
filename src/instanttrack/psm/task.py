"""G1 data collection. Each row owns its pre-action state and its effective command."""

import hashlib
import math
from functools import wraps
from pathlib import Path

import torch

from instanttrack.tasks.tracking.mdp import flatten_state
from instanttrack.training.networks import Policy
from instanttrack.utils.rotations import mv3, quat_to_mat

from .natural import NaturalPolicy, period
from .style import DT, FEET, HISTORY, G1Style, twist

PHASE_STEP = 2 * math.pi * DT / 0.76
OBS = 3 + 3 + 29 * 3
HIST = 10
GOAL = 5
VALUE_DIM = OBS + GOAL + 4


def policy(natural=False):
    return (NaturalPolicy if natural else Policy)(
        OBS, GOAL, 29, hist=HIST, enc_hidden=(128, 64), dec_hidden=(512, 256, 128)
    )


def bounded(raw, actor=None):
    if isinstance(actor, NaturalPolicy):
        return actor.constrain(raw)
    return 4.0 * torch.tanh(raw / 4.0)


def goal(cmd, phase):
    moving = cmd.norm(dim=-1, keepdim=True) > 0.1
    return torch.cat((cmd, torch.stack((phase.sin(), phase.cos()), -1) * moving), -1)


def observe(state, prev, default):
    _, R, _, w, q, qd = state
    return torch.cat(
        (
            0.25 * mv3(R.transpose(-1, -2), w),
            -R[..., 2, :],
            q - default,
            0.05 * qd,
            prev,
        ),
        -1,
    )


def privileged(state, obs, target):
    return torch.cat((obs, target, twist(state), state[0][..., 2:3]), -1)


def history_push(hist, features):
    return torch.cat((hist[:, 1:], features[:, None]), 1)


def ramp(i, start, end):
    return min(1.0, max(0.0, (i - start) / (end - start)))


def curriculum(i):
    return 1.6 * ramp(i, 300, 1800), ramp(i, 1400, 2800)


def clearance(state, feet, phase, cmd):
    # Soft swing cue in both simulation metrics and imagined returns.
    z = state[0][:, 2:3] + (feet * state[1][:, None, 2, :]).sum(-1) - 0.035
    wave = phase.sin()
    swing = torch.stack((wave, -wave), -1).relu()
    moving = (cmd.norm(dim=-1) / 0.4).clamp(0, 1)
    return moving * (-((z - 0.085 * swing) / 0.045).square()).exp().mean(-1)


class Task:
    def __init__(
        self,
        n,
        device,
        predictor: Path,
        seed,
        evaluate=False,
        natural=False,
        stop_practice=False,
        contact_refine=False,
        cycle_s=0.0,
        brake_rollouts=False,
        heading_gain=0.0,
        brake_delta=0.24,
        brake_cutoff=0.5,
        brake_cap=0.0,
        forward_gain=1.0,
    ):
        self.natural = natural
        from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg

        cfg = unitree_g1_flat_env_cfg(play=evaluate)
        self.contact_refine = contact_refine
        if contact_refine:
            sensor = next(
                s for s in cfg.scene.sensors if s.name == "feet_ground_contact"
            )
            assert cfg.decimation == 4 and sensor.reduce == "netforce"
            sensor.history_length = 4
        cfg.scene.num_envs = n
        cfg.seed = seed
        cfg.curriculum.clear()
        cfg.scale_rewards_by_dt = True
        cmd = cfg.commands["twist"]
        cmd.heading_command = False
        cmd.ranges.heading = None
        cmd.rel_heading_envs = 0.0
        cmd.init_velocity_prob = 0.0
        cmd.rel_standing_envs = 0.20 if stop_practice else 0.12
        cmd.resampling_time_range = (2.5, 5.0)
        # Keep the stock contact, limit, disturbance and stability terms. Free the arms in motion.
        for mode in ("std_walking", "std_running"):
            for key in cfg.rewards["pose"].params[mode]:
                if any(k in key for k in ("shoulder", "elbow", "waist")):
                    cfg.rewards["pose"].params[mode][key] = 0.55
        cfg.rewards["action_rate_l2"].weight = -0.035
        self.pushed = torch.zeros(n, device=device, dtype=torch.bool)
        self.explore = (torch.arange(n, device=device) % 4 != 0)[:, None]
        if "push_robot" in cfg.events:
            push = cfg.events["push_robot"].func

            @wraps(push)
            def record_push(env, env_ids, **kwargs):
                self.pushed[env_ids] = True
                return push(env, env_ids, **kwargs)

            cfg.events["push_robot"].func = record_push
        self.env = ManagerBasedRlEnv(cfg, device=device)
        self.robot = self.env.scene["robot"]
        if contact_refine:
            names = self.env.scene["feet_ground_contact"].primary_names
            if tuple(k.split("/")[-1] for k in names) != FEET:
                raise ValueError(f"Unexpected foot sensor order {names}")
        self.command = self.env.command_manager.get_term("twist")
        self.set_range(0)
        self.env.reset()
        action = self.env.action_manager.get_term("joint_pos")
        names = tuple(self.robot.joint_names)
        if tuple(action.target_names) != names or abs(self.env.step_dt - DT) > 1e-7:
            raise ValueError("Expected 29 position targets in G1 joint order at 50 Hz")
        self.style = G1Style(predictor, G1_XML, names, device)
        self.foot_ids = [self.robot.body_names.index(k) for k in FEET]
        self.default = action.offset[0].clone()
        self.action_scale = action.scale[0].clone()
        self.contract = {
            "joints": names,
            "offset": self.default.tolist(),
            "scale": action.scale[0].tolist(),
            "xml": hashlib.sha256(Path(G1_XML).read_bytes()).hexdigest(),
            "dt": DT,
            "phase_step": PHASE_STEP,
            "obs": OBS,
            "hist": HIST,
            "goal": GOAL,
        }
        if natural:
            self.contract["gait"] = "natural-v1"
            self.contract.pop("phase_step")
            self.style.natural = True
            self.style.cycle_s = cycle_s
            if cycle_s:
                self.contract["cycle_s"] = cycle_s
            m = self.env.sim.mj_model
            order = m.actuator_trnid[:, 0].argsort()
            assert m.nu == 29 and all(
                m.joint(int(m.actuator_trnid[j, 0])).name.endswith(k)
                for j, k in zip(order, names)
            )
            self.style.kp = torch.as_tensor(
                m.actuator_gainprm[order, 0], device=device, dtype=torch.float32
            )
            self.style.kd = torch.as_tensor(
                -m.actuator_biasprm[order, 2], device=device, dtype=torch.float32
            )
            self.style.offset_q = self.default
            self.style.scale_q = self.action_scale
        self.prev = torch.zeros(n, 29, device=device)
        self.phase = torch.rand(n, device=device) * 2 * math.pi
        self.sensors = torch.zeros(n, HIST, OBS, device=device)
        self.history = torch.zeros(n, HISTORY, 17, device=device)
        self.age = torch.zeros(n, dtype=torch.long, device=device)
        self.noise = torch.tensor(
            [0.035] * 3 + [0.025] * 3 + [0.01] * 29 + [0.05] * 29 + [0.0] * (OBS - 64),
            device=device,
        )
        self.evaluate = evaluate
        self.calibration = None
        self.heading_gain = heading_gain
        if heading_gain:
            self.contract["course"] = {
                "heading_gain": heading_gain,
                "brake_delta": brake_delta,
            }
            if brake_cutoff != 0.5:
                self.contract["course"]["brake_cutoff"] = brake_cutoff
            if brake_cap:
                self.contract["course"]["brake_cap"] = brake_cap
            if forward_gain != 1.0:
                self.contract["course"]["forward_gain"] = forward_gain
            self.brake_cap = brake_cap
            self.forward_gain = forward_gain
            self.brake_cutoff = brake_cutoff
            self.last_vx = torch.zeros(n, device=device)
            self.holding = torch.zeros(n, device=device, dtype=torch.bool)
            self.desired_heading = torch.zeros(n, device=device)
            self.brake_delta = brake_delta
        self.brake_rollouts = brake_rollouts
        if brake_rollouts:
            self.brake_offset = torch.randint(180, (n // 4,), device=device)
            self.brake_speed = torch.empty(n // 4, device=device).uniform_(0.65, 1.35)

    def set_range(self, i):
        a = ramp(i, 200, 2600)
        ranges = self.command.cfg.ranges
        ranges.lin_vel_x = (-0.1 - 0.45 * a, 0.65 + 0.85 * a)
        ranges.lin_vel_y = (-0.15 - 0.40 * a, 0.15 + 0.40 * a)
        ranges.ang_vel_z = (-0.35 - 0.9 * a, 0.35 + 0.9 * a)

    def read(self):
        d = self.robot.data
        return (
            d.root_link_pos_w,
            quat_to_mat(d.root_link_quat_w),
            d.root_link_lin_vel_w,
            d.root_link_ang_vel_w,
            d.joint_pos,
            d.joint_vel,
        )

    def foot_local(self, state):
        p, R = state[:2]
        return (self.robot.data.body_link_pos_w[:, self.foot_ids] - p[:, None]) @ R

    @torch.no_grad()
    def collect(self, actor, steps, i, forced=None):
        self.set_range(i)
        weight, gait = curriculum(i)
        rows = []
        for _ in range(steps):
            if forced is not None:
                self.command.command.copy_(forced)
            elif self.brake_rollouts and not self.calibration:
                # Stagger stops across episodes. Keep the full command range
                # and disturbance distribution on the remaining environments.
                k = len(self.brake_speed)
                tick = (self.age[:k] + self.brake_offset) % 180
                self.brake_speed = torch.where(
                    tick == 0,
                    torch.empty_like(self.brake_speed).uniform_(0.65, 1.35),
                    self.brake_speed,
                )
                self.command.command[:k, 0] = self.brake_speed * (tick < 120)
                self.command.command[:k, 1:] = 0
            cmd = self.command.command.clone()
            if self.calibration:
                # Fresh forward-only trials as well as the full command distribution.
                # Each sub-batch spans all noise levels. Keep the held-out tail separate.
                reference, source_cycle, average = self.calibration
                half = len(cmd) // 2
                split = 3 * len(cmd) // 4
                cmd.view(-1, 8, 3)[:, :4, 1:] = 0
            state = self.read()
            if self.heading_gain and not self.calibration:
                # Mirror replay.CourseControl for real collection. Only the reference
                # is modified; replay stores the actual goal consumed by the actor.
                if not self.evaluate and forced is None:
                    cmd[: len(cmd) // 4, 1:] = 0
                yaw = torch.atan2(state[1][:, 1, 0], state[1][:, 0, 0])
                line = (cmd[:, 0] > 0.15) & (cmd[:, 1:].abs().amax(-1) < 1e-3)
                self.desired_heading = torch.where(
                    line & self.holding & (self.age > 0), self.desired_heading, yaw
                )
                self.holding = line
                err = (self.desired_heading - yaw + math.pi) % (2 * math.pi) - math.pi
                cmd[:, 2] += (err * self.heading_gain).clamp(-0.24, 0.24)
                stop = (
                    (cmd.square().sum(-1) <= 0.01)
                    & (self.last_vx > self.brake_cutoff)
                    & (self.age > 0)
                )
                slower = (self.last_vx - self.brake_delta).relu()
                if self.brake_cap:
                    slower = slower.clamp_max(self.brake_cap)
                forward = cmd[:, 0] + (self.forward_gain - 1) * cmd[:, 0].relu()
                self.last_vx = torch.where(stop, slower, forward)
                cmd[:, 0] = self.last_vx
            x = flatten_state(state)
            features = self.style.features(state, self.foot_local(state))
            self.history = history_push(self.history, features)
            obs = observe(state, self.prev, self.default)
            if not self.evaluate:
                obs = obs + (torch.rand_like(obs) * 2 - 1) * self.noise
            # Pad a fresh episode with its first observation, like ReplayBuffer.starts_at.
            self.sensors = torch.where(
                (self.age == 0)[:, None, None],
                obs[:, None],
                history_push(self.sensors, obs),
            )
            target = goal(cmd, self.phase)
            if self.calibration:
                raw = torch.cat(
                    (
                        reference(self.sensors[:half], target[:half]),
                        average(self.sensors[half:split], target[half:split]),
                        actor(self.sensors[split:], target[split:]),
                    )
                )
            else:
                raw = actor(self.sensors, target)
            if not self.evaluate:
                # Leave a quarter of collectors noise-free to cover the deterministic policy.
                raw = raw + self.explore * torch.randn_like(raw) * (
                    0.38 - 0.26 * ramp(i, 0, 2000)
                )
            self.pushed.zero_()
            a = bounded(raw, actor)
            _, base, fall, timeout, _ = self.env.step(a)
            done = fall | timeout
            new = self.read()
            feet = self.foot_local(new)
            valid = (self.age + 1 >= HISTORY) & ~done
            match = (
                self.style.reward(new, feet, self.history, cmd, valid, gait)
                if weight
                else torch.zeros_like(base)
            )
            advance = (
                2 * math.pi * DT / period(cmd, self.style.cycle_s)
                if self.natural
                else PHASE_STEP
            )
            if self.calibration:
                advance[:half] = 2 * math.pi * DT / period(cmd[:half], source_cycle)
            cue = clearance(new, feet, self.phase + advance, cmd) * (~done)
            reward = base + DT * (weight * match + 0.4 * cue) - 0.5 * fall.float()
            contact = (
                self.env.scene["feet_ground_contact"].data.found.reshape(len(a), 2) > 0
            )
            rows.append(
                {
                    "x": x,
                    "y": flatten_state(new),
                    "prev": self.prev,
                    "a": a,
                    "cmd": cmd,
                    "phase": self.phase,
                    "age": self.age,
                    "obs": obs,
                    "features": features,
                    "reward": reward,
                    "match": match,
                    "done": done,
                    "cut": done | self.pushed,
                    "fall": fall.clone(),
                    "contact": contact.float(),
                }
            )
            if self.contact_refine:
                forces = self.env.scene["feet_ground_contact"].data.force_history
                # Sensor histories are newest first, expressed in world coordinates.
                rows[-1]["loads"] = forces[..., 2].flip(-1).abs().flatten(1)
            self.prev = a.masked_fill(done[:, None], 0)
            self.phase = torch.where(
                done,
                torch.rand_like(self.phase) * 2 * math.pi,
                (self.phase + advance) % (2 * math.pi),
            )
            self.age = torch.where(done, 0, self.age + 1)
            self.history = self.history.masked_fill(done[:, None, None], 0.0)
        return {k: torch.stack([row[k] for row in rows]) for k in rows[0]}
