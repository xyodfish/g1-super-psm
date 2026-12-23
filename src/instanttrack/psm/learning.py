"""InstantTrack replay, open-loop system identification and differentiable G1 control."""

import copy
import math

import torch
import torch.nn.functional as F

from instanttrack.tasks.tracking.mdp import unflatten_state as unpack
from instanttrack.training.buffer import ReplayBuffer
from instanttrack.training.networks import WorldModel, run_mlp
from instanttrack.training.objective import actor_objective
from instanttrack.utils.rotations import mv3

from .natural import natural_prior, natural_reward, period
from .style import DT, HISTORY, twist
from .task import (
    HIST,
    OBS,
    PHASE_STEP,
    bounded,
    clearance,
    curriculum,
    goal,
    history_push,
    observe,
    privileged,
)
from .touchdown import cycle_cost, fit_events, footwork

GAMMA = 0.99
LAMBDA = 0.95


def dynamics():
    wm = WorldModel(
        29,
        0,
        use_prev_action=True,
        hidden=(768, 768, 768),
        structured=True,
        dt=DT,
        contact_modes=True,
    )
    # Same physical floors as the X1 trainer, adapted to G1 joint count.
    wm.register_buffer(
        "error_floor",
        torch.tensor(
            [0.003] * 3
            + [0.005] * 3
            + [0.02] * 3
            + [0.05] * 3
            + [0.003] * 29
            + [0.05] * 29
        ),
        persistent=False,
    )
    return wm


class Replay(ReplayBuffer):
    def __init__(self, capacity, n, device, contact_refine=False):
        # G1 has no X1 motor context. Use the window metadata slot xi for contact
        # labels and optional substep force targets. The dynamics input always has zero context dimensions.
        super().__init__(
            capacity,
            n,
            device,
            29,
            10 if contact_refine else 2,
            obs_dim=OBS + 17,
            obs_state_dim=4,
            train_envs=n - n // 8,
        )

    @torch.no_grad()
    def ingest(self, data, actor, wm):
        n = self.train_envs
        labels = data["contact"]
        if "loads" in data:
            labels = torch.cat((labels, data["loads"]), -1)
        for t in range(len(data["x"])):
            done = data["done"][t]
            self.add(
                {
                    "s": data["x"][t],
                    "s1": data["y"][t],
                    "a": data["a"][t],
                    "a_prev": data["prev"][t],
                    "xi": labels[t],
                    "r": data["reward"][t],
                    "f": data["age"][t],
                    "ep_step": data["age"][t],
                    "done": done,
                    "cut": data["cut"][t],
                    "o": torch.cat((data["obs"][t], data["features"][t]), -1),
                    "obs_state": torch.cat(
                        (data["cmd"][t], data["phase"][t, :, None]), -1
                    ),
                }
            )
        if actor is not None:
            actor.obs_norm.update(data["obs"][:, :n])
            actor.goal_norm.update(goal(data["cmd"][:, :n], data["phase"][:, :n]))
        valid = ~data["cut"][:, :n]
        a = data["a"][:, :n][valid]
        if not len(a):
            raise RuntimeError(
                "Every collected transition reset or had an external push. Cannot fit dynamics."
            )
        x = unpack(data["x"][:, :n][valid])
        y = unpack(data["y"][:, :n][valid])
        wm.update_input_norm(wm.inputs(x, a, data["prev"][:, :n][valid], a[..., :0]))
        wm.out_norm.update(wm.targets(x, y))
        wm.inc_norm.update(wm.increments(x, y))

    def starts(self, batch):
        # Leave enough history in the ring. ep_step clips history at actual resets.
        age = torch.randint(HISTORY - 1, self.size, (batch,), device=self.device)
        env = torch.randint(self.train_envs, (batch,), device=self.device)
        return self.starts_at(age, env, HISTORY)


def model_loss(wm, w):
    # The base mask includes the cut transition. MJLab already returned the
    # reset state on that step, so exclude the cut itself as well.
    mask = w["mask"] * (~w["cut"])
    initial = unpack(w["s"][:, 0])
    state = initial
    states, contacts = [], []
    for t in range(mask.shape[1]):
        a = w["a"][:, t]
        state, logits = wm.step_c(state, a, w["a_prev"][:, t], a[:, :0])
        states.append(state)
        contacts.append(logits)
    # Keep the sequential dynamics, vectorize rotations and losses over B x H.
    pred = tuple(torch.stack(seq, 1) for seq in zip(*states))
    y = unpack(w["s1"])
    error = wm.state_error(pred, y) / torch.maximum(wm.inc_norm.std(), wm.error_floor)
    contact = F.binary_cross_entropy_with_logits(
        torch.stack(contacts, 1), w["xi"][..., :2], reduction="none"
    ).mean(-1)
    steps = torch.arange(1, mask.shape[1] + 1, device=mask.device)
    step = (
        F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none").mean(-1)
        / steps
        + 0.1 * contact
    )
    delta = (
        wm.targets(initial, states[0]) - wm.targets(initial, tuple(z[:, 0] for z in y))
    ) / wm.out_norm.std()
    residual = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none").mean(
        -1
    )
    loss = (step * mask).sum() + (residual * mask[:, 0]).sum()
    if hasattr(wm, "load_head"):
        loss = loss + fit_events(wm, w, mask) * mask.sum()
    last = mask[:, -1]

    def rmse(diff):
        return (
            ((diff.square().mean(-1) * last).sum() / last.sum().clamp_min(1))
            .sqrt()
            .detach()
        )

    return (
        loss / mask.sum().clamp_min(1),
        rmse(state[4] - y[4][:, -1]),
        rmse(state[2] - y[2][:, -1]),
        last.sum(),
    )


def world_feet(state, feet):
    return state[0][:, None] + feet @ state[1].transpose(-1, -2)


def reward_terms(
    state, feet, previous_feet, logits, action, prev, cmd, phase, default, limits
):
    p, R, v, w, q, qd = state
    vb = mv3(R.transpose(-1, -2), v)
    wb = mv3(R.transpose(-1, -2), w)
    linear = (vb[:, :2] - cmd[:, :2]).square().sum(-1) + vb[:, 2].square()
    angular = (wb[:, 2] - cmd[:, 2]).square() + wb[:, :2].square().sum(-1)
    reward = 2 * (-linear / 0.25).exp() + 2 * (-angular / 0.5).exp()
    reward = (
        reward
        + (-R[:, 2, :2].square().sum(-1) / 0.2).exp()
        + 0.4 * clearance(state, feet, phase, cmd)
    )
    # Penalize ankle sliding under load. Stop gradients through contact weights
    # so the policy cannot reduce the cost by suppressing the contact logits.
    xyz = world_feet(state, feet)
    velocity = (xyz - previous_feet) / DT
    slip = velocity[:, :, :2].square().sum(-1)
    impact = (-velocity[:, :, 2] - 0.5).relu().square()
    load = logits.detach().sigmoid()
    reward = reward - ((0.18 * slip + 0.08 * impact) * load).sum(-1)
    reward = reward - 40 * (0.03 - xyz[:, :, 2]).relu().square().sum(-1)
    lo, hi = limits.unbind(-1)
    reward = reward - (q - q.clamp(lo, hi)).abs().sum(-1) - 0.0002 * qd.square().sum(-1)
    reward = (
        reward
        - 0.035 * (action - prev).square().sum(-1)
        - 0.005 * action.square().sum(-1)
    )
    # Gentle posture prior and leg separation when no forward style target applies.
    reward = (
        reward
        - 0.07 * (q - default).square().sum(-1)
        - 12 * (0.10 - feet[:, 0, 1] + feet[:, 1, 1]).relu().square()
    )
    end = 1 - torch.sigmoid((p[:, 2] - 0.53) * 32) * torch.sigmoid(
        (R[:, 2, 2] - 0.5) * 20
    )
    return reward, end


def rollout_step(actor, wm, state, sensors, prev, target, z, default, noise):
    action = bounded(actor(sensors, target, z), actor)
    state, logits = wm.step_c(state, action, prev, action[:, :0])
    obs = observe(state, action, default)
    sensors = history_push(sensors, obs + noise)
    return state, sensors, action, logits, obs


def stride_reward(state, feet, previous_feet, cmd, phase, action, prev):
    """Shape actual displacement and flight, independent of learned contact labels."""
    xyz = world_feet(state, feet)
    speed = cmd[:, :2].norm(dim=-1) + 0.30 * cmd[:, 2].abs()
    moving = ((speed - 0.05) / 0.35).clamp(0, 1)
    wave = phase.sin()
    swing = torch.stack((wave, -wave), -1).relu()
    stance = 1.0 - (swing * 4).clamp(0, 1) * moving[:, None]
    goal_z = 0.035 + 0.085 * swing.square() * moving[:, None]
    lift = ((xyz[:, :, 2] - goal_z) / 0.045).square().mean(-1)
    # In the heading frame the forward separation reverses every half-cycle.
    dx = feet[:, 0, 0] - feet[:, 1, 0]
    stride = (dx + 0.36 * cmd[:, 0] * phase.cos()).square() / 0.15**2
    velocity = (xyz - previous_feet) / DT
    skid = (stance * velocity[:, :, :2].square().sum(-1)).sum(-1)
    impact = velocity[:, :, 2].abs().sub(1.0).relu().square().sum(-1)
    smooth = (action - prev).square().sum(-1)
    return (
        1.6 / (1 + lift)
        + 1.6 / (1 + stride)
        - 0.8 * skid
        - 0.18 * impact
        - 0.09 * smooth
    )


def sole_reward(state, feet, rotation, cmd, phase):
    """Track clearance at the two ends of G1's central foot capsule."""
    xyz = world_feet(state, feet)
    vertical = (state[1][:, None, 2:3, :] @ rotation).squeeze(-2)
    # Local capsule endpoints at x = -0.054, +0.132, z = -0.025, radius 0.010.
    z = xyz[..., 2] - 0.025 * vertical[..., 2] - 0.010
    height = torch.minimum(z - 0.054 * vertical[..., 0], z + 0.132 * vertical[..., 0])
    speed = cmd[:, :2].norm(dim=-1) + 0.30 * cmd[:, 2].abs()
    moving = ((speed - 0.05) / 0.35).clamp(0, 1)
    wave = phase.sin()
    swing = torch.stack((wave, -wave), -1).relu().square() * moving[:, None]
    shortfall = (0.075 * swing - height).relu()
    # Keep the tracking gradient at larger errors where the Gaussian saturates.
    planar = mv3(state[1].transpose(-1, -2), state[2])[:, :2]
    error = (planar - cmd[:, :2]).square().sum(-1)
    return 2.5 - 650 * shortfall.square().sum(-1) - 3 * (0.04 + error).sqrt()


def stride_prior(action, cmd, phase, scale):
    # Training-only regularizer on a single actor call from an observed state.
    # Opposed hip motion follows commanded speed, knees flex during swing.
    # Unconstrained axes, ankle feedback and torso remain policy-controlled.
    moving = ((cmd[:, :2].norm(dim=-1) + 0.3 * cmd[:, 2].abs() - 0.05) / 0.35).clamp(
        0, 1
    )
    theta = phase + 0.48
    swing = torch.cat((theta.sin(), -theta.sin()), -1).relu().square()
    bend = 0.58 * moving[:, None] * swing
    shift = 0.25 * cmd[:, :1] * torch.cat((theta.cos(), -theta.cos()), -1)
    delta = action * scale
    hips = delta[:, [0, 6]] - (shift - 0.5 * bend)
    knees = delta[:, [3, 9]] - bend
    arms = delta[:, [15, 22]] + 0.85 * shift
    return (hips.square() + 0.65 * knees.square() + 0.3 * arms.square()).mean()


def imagination(
    actor,
    wm,
    critic,
    task,
    starts,
    horizon,
    i,
    step=rollout_step,
    stride_weight=0.0,
    sole_tracking=False,
    guidance=0.0,
    polish=False,
    extension=False,
    counter_swing=False,
    mean_tracking=False,
    stop_practice=False,
    soft_landing=False,
    joint_smoothness=False,
    rhythm=None,
    speed_lock=0.0,
    landing_weight=0.0,
    stride_polish=0.0,
    anchor=None,
    settle_stop=False,
    posture_weight=0.0,
    balance_weight=0.0,
):
    """Closed-loop BPTT. Freeze WM and critic parameters, not their input derivatives."""
    s, h = starts
    state = unpack(s["s"])
    sensors = h["o"][:, -HIST:, :OBS]
    history = h["o"][:, :, OBS:]
    prev = s["a_prev"]
    cmd, phase = s["obs_state"].split((3, 1), -1)
    b = len(cmd)
    if stop_practice:
        # Relabel only the future goal. The replayed state, momentum, contact
        # history and previous action at the command transition stay intact.
        vx = twist(state)[:, 0]
        p_stop = 0.26
        if task.brake_rollouts:
            p_stop = p_stop + 0.30 * (vx > 0.85)
        braking = (vx > 0.5) & (torch.rand(b, device=cmd.device) < p_stop)
        cmd = torch.where(braking[:, None], 0.0, cmd)
    if stride_polish:
        # Re-label a fraction of goal changes with straight walking. Never
        # override a braking request or feed privileged state to the policy.
        forward = (torch.rand(b, device=cmd.device) < 0.36) & ~braking
        if posture_weight:
            # Practice starts from low horizontal speeds at arbitrary phases.
            resting = state[2][:, :2].norm(dim=-1) < 0.10
            forward = forward | (resting & (torch.rand_like(vx) < 0.60))
        pace = 0.28 + 0.91 * torch.rand(b, device=cmd.device)
        line = torch.stack((pace, torch.zeros_like(pace), torch.zeros_like(pace)), -1)
        cmd = torch.where(forward[:, None], line, cmd)
    times = torch.arange(horizon + 1, device=cmd.device)[:, None]
    advance = (
        2 * math.pi * DT / period(cmd, task.style.cycle_s)
        if task.natural
        else PHASE_STEP
    )
    phases = phase.T + advance * times
    commands = cmd.expand(horizon + 1, b, 3)
    policy_commands = commands
    if balance_weight:
        # Simulate the deployed ramp on synthetic stops. Keep scoring against
        # the external zero request. Only replay states with forward momentum
        # and an actual forward command can trigger a ramp.
        speed0 = s["obs_state"][:, 0]
        if task.brake_cap:
            speed0 = speed0.clamp_max(task.brake_cap + task.brake_delta)
        before = speed0 - task.brake_delta * times
        ramp = torch.where(
            braking & (before > task.brake_cutoff),
            (before - task.brake_delta).relu(),
            0.0,
        )
        policy_commands = torch.cat(
            (commands[:, :, :1] + ramp[..., None], commands[:, :, 1:]), -1
        )
    if task.heading_gain and task.forward_gain != 1.0:
        # Replay and relabelled goals use actor units. Score forward tracking
        # in requested units, keeping the zero target on synthetic stops.
        vx = cmd[:, :1]
        cmd = torch.cat(
            (torch.where(vx > 0, vx / task.forward_gain, vx), cmd[:, 1:]), -1
        )
        commands = cmd.expand(horizon + 1, b, 3)
    targets = goal(policy_commands, phases)
    latent = actor.encode(targets[:-1])
    noise = (torch.rand(horizon, b, OBS, device=cmd.device) * 2 - 1) * task.noise
    x = [privileged(state, observe(state, prev, task.default), targets[0])]
    states = [state]
    actions = [prev]
    contacts = []
    recovery_inputs = []
    for t in range(horizon):
        if posture_weight and t % 4 == 0:
            recovery_inputs.append(sensors.detach())
        state, sensors, prev, logits, obs = step(
            actor,
            wm,
            state,
            sensors,
            prev,
            targets[t],
            latent[t],
            task.default,
            noise[t],
        )
        states.append(state)
        actions.append(prev)
        contacts.append(logits)
        x.append(privileged(state, obs, targets[t + 1]))
    # Vectorize FK and rewards over all H*B states, as in InstantTrack.
    flat = tuple(torch.cat(seq, 0) for seq in zip(*states[1:]))
    feet, rotation = task.style.feet(flat[4])
    xyz = world_feet(flat, feet)
    first_feet, first_axes = task.style.feet(states[0][4])
    first = world_feet(states[0], first_feet)
    previous_feet = torch.cat((first, xyz[:-b]))
    cmd_flat = commands[:-1].reshape(-1, 3)
    reward, end = reward_terms(
        flat,
        feet,
        previous_feet,
        torch.cat(contacts),
        torch.cat(actions[1:]),
        torch.cat(actions[:-1]),
        cmd_flat,
        phases[1:].flatten(),
        task.default,
        task.style.limits,
    )
    if task.natural:
        previous = (
            tuple(torch.cat((initial, x[:-b])) for initial, x in zip(states[0], flat)),
            torch.cat((first_feet, feet[:-b])),
            torch.cat((first_axes, rotation[:-b])),
        )
        reward = reward + natural_reward(
            flat,
            feet,
            rotation,
            previous,
            cmd_flat,
            phases[1:].flatten(),
            torch.cat(actions[1:]),
            torch.cat(actions[:-1]),
            torch.cat(contacts),
            task.style,
            soft_landing,
            posture_weight,
        )
    if rhythm is not None:
        reward = reward - footwork(
            wm,
            task.style,
            previous,
            flat,
            feet,
            rotation,
            torch.cat(actions[1:]),
            torch.cat(actions[:-1]),
            cmd_flat,
            phases[1:].flatten(),
            torch.cat(contacts),
            rhythm,
            landing_weight,
            stride_polish,
            balance_weight,
        )
        if task.style.cycle_s:
            reward = reward - cycle_cost(
                flat,
                xyz,
                previous_feet,
                cmd_flat,
                phases[1:].flatten(),
                torch.cat(contacts),
                speed_lock,
            )
    if balance_weight:
        # Finite differences in world space include the moving limbs. Compare
        # with the requested velocity in heading coordinates, never absolute XY.
        com, chest = task.style.balance_points(flat)
        com0, chest0 = task.style.balance_points(states[0])

        def velocity(points, first):
            return (points - torch.cat((first, points[:-b]))) / DT

        cv = velocity(com, com0)
        tv = velocity(chest, chest0)
        front = torch.nn.functional.normalize(flat[1][:, :2, 0], dim=-1)
        side = torch.stack((-front[:, 1], front[:, 0]), -1)
        lateral = (cv[:, :2] * side).sum(-1) - cmd_flat[:, 1]
        upper = (tv[:, :2] * side).sum(-1) - cmd_flat[:, 1]
        ahead = (cv[:, :2] * front).sum(-1) - cmd_flat[:, 0]
        wave = phases[1:].flatten()
        # Small lateral weight transfer synchronized with the support foot.
        ref = (0.058 * wave.sin() - 0.065 * wave.cos()) * (0.68 / task.style.cycle_s)
        line = (cmd_flat[:, 0] / 0.38).clamp(0, 1) * torch.exp(
            -5 * cmd_flat[:, 1].square() - 1.5 * cmd_flat[:, 2].square()
        )
        body = (
            28 * (lateral - ref).square()
            + 5 * (upper - ref).square()
            + 4 * cv[:, 2].square()
        )
        error = twist(flat) - cmd_flat
        # Soften rapid waist roll and ankle reversal across the whole swing.
        joints = flat[4]
        rates = flat[5]
        ankle = rates[:, [4, 5, 10, 11]]
        body = body + 105 * joints[:, 13].square() + 0.15 * rates[:, 13].square()
        body = body + 0.035 * ankle.square().sum(-1)
        # Limit large waist commands and ankle reversals during walking. A
        # recovery step keeps its full range and is handled by the anchor.
        controls = torch.cat(actions[1:]) * task.action_scale
        delta = controls - torch.cat(actions[:-1]) * task.action_scale
        body = (
            body
            + 38 * controls[:, 13].square()
            + 4 * delta[:, [4, 5, 10, 11]].square().sum(-1)
        )
        body = body + 13 * controls[:, [5, 11]].square().sum(-1)
        tracking = (
            140 * error[:, 1].square()
            + 12 * error[:, 2].square()
            + 20 * error[:, 0].square()
        )
        brake = (cmd_flat.norm(dim=-1) < 0.1).float()
        reward = reward - balance_weight * (
            line * body * ((1.15 - cmd_flat[:, 0]) / 0.2).clamp(0, 1)
            + tracking
            + (3 + 5 * brake) * ahead.square()
            + 9 * brake * lateral.square()
        )
    if polish:
        # Root angular velocity in the WM is world-frame. Avoid a near-zero
        # derivative for large yaw errors when the Gaussian term saturates.
        yaw_err = flat[3][:, 2] - cmd_flat[:, 2]
        planar = mv3(flat[1].transpose(-1, -2), flat[2])[:, :2] - cmd_flat[:, :2]
        reward = reward - 3.2 * ((yaw_err.square() + 0.04).sqrt() - 0.2)
        reward = reward - 3.8 * ((planar.square().sum(-1) + 0.025).sqrt() - 0.025**0.5)
        reward = reward - 2.5 * rotation[:, :, 1, 0].square().sum(-1)
    if extension:
        # Penalize prolonged crouching at midstance. Keep both landing
        # and swing free to flex, without rewarding locked knees.
        load = torch.cat(contacts).detach().sigmoid()
        wave = phases[1:].flatten().sin()
        mid = torch.stack((-wave, wave), -1).relu()
        stance = (0.35 + 0.65 * mid) * load
        knee = flat[4][:, [3, 9]]
        flex = (stance * (knee - 0.31).square()).sum(-1)
        height = flat[0][:, 2]
        lean = flat[1][:, 2, :2].square().sum(-1)
        flight = (world_feet(flat, feet)[:, :, 2].amin(-1) - 0.060).relu()
        reward = (
            reward
            - 11 * flex
            - 165 * (height - 0.795).square()
            - 8 * lean
            - 350 * flight.square()
        )
        reward = (
            reward
            - 2.5 * planar[:, 1].square()
            - 1.1 * (planar[:, 0].square() + 0.01).sqrt()
        )
    if counter_swing:
        # Compare actual wrist and foot excursions in the same heading frame.
        # The target is detached so shortening steps cannot reduce this loss.
        R = flat[1]
        heading = torch.nn.functional.normalize(R[:, :2, 0], dim=-1)
        axis = (heading[:, :, None] * R[:, :2]).sum(1).detach()
        hand_gap = (task.style.wrist_delta(flat[4]) * axis).sum(-1)
        foot_gap = ((feet[:, 0] - feet[:, 1]) * axis).sum(-1).detach()
        target = (-0.74 * foot_gap).clamp(-0.28, 0.28)
        forward = (cmd_flat[:, 0] / 0.5).clamp(0, 1)
        reward = reward - 21 * forward * (hand_gap - target).square()
    if stop_practice:
        # Encourage a recovery step ahead of the moving pelvis. Approximate
        # the forward capture distance using the pendulum time at ~0.77 m.
        heading = torch.nn.functional.normalize(flat[1][:, :2, 0], dim=-1)
        speed = (heading * flat[2][:, :2]).sum(-1)
        reach = ((xyz[:, :, :2] - flat[0][:, None, :2]) * heading[:, None]).sum(-1)
        ahead = (0.28 * speed - reach.amax(-1) - 0.065).relu()
        lean = flat[1][:, 2, :2].square().sum(-1)
        reward = reward - braking.repeat(horizon) * (145 * ahead.square() + 22 * lean)
        if settle_stop:
            # Leave room for the first recovery step. Once the centre slows,
            # removing load from a settled foot should have little value.
            stop = (cmd_flat.norm(dim=1) < 0.1).float()
            elapsed = (times[1:] / horizon).expand(-1, b).flatten()
            pace = flat[2][:, :2].square().sum(-1)
            quiet = ((0.45 - pace.detach().sqrt()) / 0.28).clamp(0, 1)
            load = torch.cat(contacts).sigmoid()
            motion = (xyz - previous_feet) / DT
            fidget = motion.square().sum((-1, -2)) + 2 * (1 - load).square().sum(-1)
            reward = reward - stop * (
                elapsed.square() * (12 * pace + 18 * lean) + quiet * 0.85 * fidget
            )
    if joint_smoothness:
        # Penalize excessive slew in radians, including the real-to-imagined
        # boundary. Legs may still move quickly during corrective steps.
        scale = task.action_scale[:12]
        legs = torch.stack(actions)[:, :, :12] * scale
        slew = (legs[1:] - legs[:-1]).abs()
        fast = (slew - 0.105).relu()
        hip_yaw = legs[1:, :, [2, 8]]
        rotation_cost = (hip_yaw.abs() - 0.19).relu().square().sum(-1)
        motion = 5 * fast.square().sum(-1) + 1.8 * rotation_cost
        rates = (flat[5][:, :12].abs() - 4.5).relu()
        reward = reward - motion.flatten() - 0.02 * rates.square().sum(-1)
    if stride_weight:
        reward = reward + stride_weight * stride_reward(
            flat,
            feet,
            previous_feet,
            cmd_flat,
            phases[1:].flatten(),
            torch.cat(actions[1:]),
            torch.cat(actions[:-1]),
        )
    if sole_tracking:
        reward = reward + sole_reward(
            flat, feet, rotation, cmd_flat, phases[1:].flatten()
        )
    weight, gait = curriculum(i)
    score = torch.zeros_like(reward)
    if weight:
        # For reward t+1 use exactly t-24..t. Build windows from detached
        # predictions to avoid optimizing the target or leaking future poses.
        features = task.style.features(flat, feet).detach().view(horizon, b, -1)
        sequence = torch.cat((history, features[:-1].transpose(0, 1)), 1)
        windows = (
            sequence.unfold(1, HISTORY, 1).permute(1, 0, 3, 2).reshape(-1, HISTORY, 17)
        )
        valid = (s["f"][None] + times[:-1] + 1 >= HISTORY).flatten()
        scores = []
        for j in range(0, len(windows), 4096):
            k = slice(j, j + 4096)
            scores.append(
                task.style.reward(
                    tuple(v[k] for v in flat),
                    feet[k],
                    windows[k],
                    cmd_flat[k],
                    valid[k],
                    gait,
                )
            )
        score = torch.cat(scores)
        reward = reward + weight * score
    r = (DT * reward - 0.5 * end).view(horizon, b)
    d = end.view(horizon, b)
    boot = critic(x[-1]).clamp(-5, 20)
    J, alive, survival = actor_objective(r, d, boot, GAMMA, loop_cumprod=True)
    objective = -J.mean()
    if joint_smoothness:
        objective = (
            objective
            + (1.4 * fast[0].square().sum(-1) + 0.45 * rotation_cost[0]).mean()
        )
    if mean_tracking:
        # Suppress sustained speed bias without chasing intra-stride oscillations.
        # Detach survival so early termination cannot lower the tracking penalty.
        error = (twist(flat) - cmd_flat).view(horizon, b, 3)
        valid = (alive * (1 - d)).detach()
        duration = valid.sum(0)
        mean = (error * valid[..., None]).sum(0) / duration.clamp_min(1)[:, None]
        cost = 8 * ((mean[:, 0].square() + 0.0036).sqrt() - 0.06)
        cost = cost + 3 * ((mean[:, 1].square() + 0.0064).sqrt() - 0.08)
        cost = cost + 1.6 * ((mean[:, 2].square() + 0.01).sqrt() - 0.1)
        objective = objective + DT * (cost * duration).mean()
    if stride_polish:
        # Match the previously stable braking response at identical states, while
        # leaving steady walking free to change. This never runs in deployment.
        with torch.no_grad():
            reference = bounded(anchor(h["o"][:, -HIST:, :OBS], targets[0]), anchor)
            stop = (cmd.norm(dim=1) < 0.1).float()
            protect = 0.08 + stop * (0.22 + 1.7 * (twist(states[0])[:, 0] > 0.42))
            if posture_weight:
                # Preserve recovery actions under a stop command. The posture
                # penalty should not restrict a protective step during braking.
                protect = protect + 4 * stop
        drift = ((actions[1] - reference) * task.action_scale)[:, :15]
        objective = objective + 20 * (protect * drift.square().sum(-1)).mean()
        if posture_weight:
            # Braking takes multiple control frames. Compare at the same
            # imagined observations throughout the response, not just t=0.
            samples = torch.cat(recovery_inputs)
            goals = targets[:horizon:4].flatten(0, 1)
            with torch.no_grad():
                ref = bounded(anchor(samples, goals), anchor)
                if balance_weight:
                    # Constrain the high-speed gait as well as the stop. Losing
                    # balance at cruise cannot be repaired by a slower stop.
                    fast = ((cmd[:, 0] - 0.88) / 0.22).clamp(0, 1)
                    stop = 0.09 + 1.4 * stop + 4.0 * fast
                mask = stop.repeat(len(recovery_inputs))
            error = ((torch.cat(actions[1::4]) - ref) * task.action_scale)[:, :15]
            objective = objective + 90 * (mask * error.square().sum(-1)).mean()
        # Integrate the heading and lateral error over the imagined stride.
        # This also covers starts after a period of standing, at arbitrary phase.
        error = (twist(flat) - cmd_flat).view(horizon, b, 3)
        valid = (alive * (1 - d)).detach()
        integral = (error * valid[..., None]).cumsum(0) * DT
        straight = ((cmd[:, 0] > 0.18) & (cmd[:, 1:].abs().amax(-1) < 0.05)).float()
        path = 74 * integral[:, :, 1].square() + 58 * integral[:, :, 2].square()
        objective = objective + DT * ((path * valid).sum(0) * straight).mean()
    if task.natural:
        # Direct gradient even when a wrist or shoulder is already in tanh's tails.
        raw = actor(h["o"][:, -HIST:, :OBS], targets[0])
        normalized = raw * actor.gain / actor.width
        objective = (
            objective
            + 0.004 * (normalized.abs() - 1.3).relu().square().sum(-1).mean()
            + 0.0006 * raw[:, 15:].square().sum(-1).mean()
        )
        if polish:
            objective = (
                objective
                + 0.055 * (normalized.abs() - 1.1).relu().square().sum(-1).mean()
            )
            objective = objective + 0.006 * raw[:, 15:].square().sum(-1).mean()
        objective = objective + (4.0 + guidance) * natural_prior(
            actions[1], cmd, phase, task.action_scale, task.style.cycle_s
        )
    if stride_weight:
        objective = objective + stride_weight * 1.8 * stride_prior(
            actions[1], cmd, phase, task.action_scale
        )
    return (
        objective,
        torch.stack(x).detach(),
        r.detach(),
        d.detach(),
        alive.detach(),
        survival.detach().mean(),
        score.detach().mean(),
    )


@torch.no_grad()
def value_targets(critic, x, r, d):
    # Same imagined lambda returns as InstantTrack's _gae_targets.
    values = critic(x).clamp(-5, 20)
    target = values[-1]
    out = []
    for t in reversed(range(len(r))):
        target = r[t] + GAMMA * (1 - d[t]) * (
            (1 - LAMBDA) * values[t + 1] + LAMBDA * target
        )
        out.append(target)
    return torch.stack(out[::-1]).clamp(-5, 20)


def critic_loss(critic, normalized_x, y, alive):
    estimate = run_mlp(critic.net, normalized_x).squeeze(-1)
    return ((estimate - y).square() * alive).sum() / alive.sum().clamp_min(1)


@torch.no_grad()
def critic_data(critic, reference, x, r, d, alive):
    # Bootstrap with the exact parameters and normalization used by the actor.
    targets = value_targets(reference, x, r, d)
    # Only observed start states enter the running statistics. Do not count
    # hundreds of thousands of predicted frames past soft termination.
    critic.norm.update(x[0])
    return critic.norm(x[:-1]).flatten(0, 1), targets.flatten(), alive.flatten()


class WorldBackward:
    """InstantTrack-style capture of replay sampling + WM forward/backward.

    Keep clipping and Adam outside capture for non-finite checks. Captured
    gradient buffers must retain their addresses across policy updates.
    """

    def __init__(self, wm, replay, args):
        self.wm, self.replay, self.args = wm, replay, args
        self.graph = None
        if args.cuda_graph:
            replay.use_device_ptr(device_size=True)
            self.stream = torch.cuda.Stream()
            self.warmup = 3

    def backward(self):
        self.wm.zero_grad(set_to_none=True)
        w = self.replay.sample_windows(self.args.wm_batch, self.args.wm_window)
        loss = model_loss(self.wm, w)[0]
        loss.backward()
        return loss.detach()

    def __call__(self):
        if not self.args.cuda_graph:
            return self.backward()
        if self.warmup:
            self.warmup -= 1
            main = torch.cuda.current_stream()
            self.stream.wait_stream(main)
            with torch.cuda.stream(self.stream):
                out = self.backward()
            main.wait_stream(self.stream)
            out.record_stream(main)
            return out
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.out = self.backward()
        self.graph.replay()
        return self.out.clone()


def schedule(i, args):
    after_wm = i - args.wm_only_iters
    progress = max(0, after_wm - args.critic_warmup)
    phase = "wm" if after_wm <= 0 else "critic" if progress == 0 else "actor"
    horizon = min(
        args.horizon,
        5 if progress < 300 else 8 if progress < 800 else 16 if progress < 1600 else 32,
    )
    return phase, progress, horizon


def optimize(net, opt, *, actor=False):
    # Same fused Adam skip contract as InstantTrack. Do not synchronize the
    # host inside each minibatch; report invalid gradients at the join.
    fused = opt.param_groups[0]["fused"]
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), 1.0, error_if_nonfinite=not fused
    )
    if actor:
        torch.nn.utils.clip_grad_value_(net.parameters(), 0.1)
    if fused:
        opt.found_inf = (~torch.isfinite(norm)).float()
        try:
            opt.step()
        finally:
            opt.found_inf = None
    else:
        opt.step()
    return norm


@torch.no_grad()
def snapshot(dst, src):
    # Fetch current buffers each time: RunningNorm can replace its tensors.
    torch._foreach_copy_(list(dst.parameters()), list(src.parameters()))
    torch._foreach_copy_(list(dst.buffers()), list(src.buffers()))


@torch.no_grad()
def update_average(average, actor, decay):
    torch._foreach_lerp_(
        list(average.parameters()), list(actor.parameters()), 1.0 - decay
    )
    torch._foreach_copy_(list(average.buffers()), list(actor.buffers()))


class Trainer:
    def __init__(self, task, models, args):
        self.args = args
        self.task = task
        self.models = models
        self.anchor = (
            copy.deepcopy(models["actor"]).requires_grad_(False)
            if args.stride_polish
            else None
        )
        self.replay = Replay(args.capacity, args.envs, args.device, args.contact_refine)
        self.world_backward = WorldBackward(models["wm"], self.replay, args)
        self.step = (
            torch.compile(rollout_step, dynamic=False) if args.compile else rollout_step
        )
        self.fit_loss = (
            torch.compile(critic_loss, dynamic=False) if args.compile else critic_loss
        )
        # Same iteration-start semantics in serial and parallel modes.
        self.wm_imag = copy.deepcopy(models["wm"]).requires_grad_(False)
        self.value_imag = copy.deepcopy(models["critic"]).requires_grad_(False)
        self.collector = copy.deepcopy(models["actor"]).requires_grad_(False)
        self.wm_stream = self.pi_stream = self.value_stream = None
        if args.overlap:
            self.wm_stream = torch.cuda.Stream()
            self.pi_stream = torch.cuda.Stream(priority=-1)
            self.value_stream = torch.cuda.Stream()

    def collect(self, steps, progress):
        m = self.models
        data = self.task.collect(m["actor"], steps, progress)
        self.replay.ingest(data, None if self.task.calibration else m["actor"], m["wm"])
        return data

    def publish(self):
        snapshot(self.collector, self.models["actor"])
        snapshot(self.wm_imag, self.models["wm"])
        snapshot(self.value_imag, self.models["critic"])

    def imagine(self, horizon, progress):
        iteration = progress + self.args.wm_only_iters + self.args.critic_warmup
        guidance = 19.0 * max(0, min(1, (self.args.guide_until - iteration) / 1700))
        return imagination(
            self.models["actor"],
            self.wm_imag,
            self.value_imag,
            self.task,
            self.replay.starts(self.args.imag_batch),
            horizon,
            progress,
            self.step,
            self.args.stride_weight,
            self.args.sole_tracking,
            guidance,
            self.args.polish,
            self.args.extension,
            self.args.counter_swing,
            self.args.mean_tracking,
            self.args.stop_practice,
            self.args.soft_landing,
            self.args.joint_smoothness,
            self.args.rhythm if self.args.contact_refine else None,
            self.args.speed_lock,
            self.args.landing_weight,
            self.args.stride_polish,
            self.anchor,
            self.args.settle_stop,
            self.args.posture_weight,
            self.args.balance_weight,
        )

    def fit_world(self):
        losses, norms = [], []
        for _ in range(self.args.wm_steps):
            losses.append(self.world_backward())
            norms.append(optimize(self.models["wm"], self.models["wm_opt"]))
        return {
            "wm_loss": torch.stack(losses).mean(),
            "wm_grad_max": torch.stack(norms).max(),
        }

    @torch.no_grad()
    def validate(self, i, horizon):
        args = self.args
        out = {}

        def audit(length, batch, prefix):
            w = self.replay.sample_windows(batch, length, validation=True)
            val, q, v, count = model_loss(self.models["wm"], w)
            out[prefix + "valid_windows"] = count
            out[prefix + "q_rmse"] = q
            out[prefix + "v_rmse"] = v
            out[prefix + "val_loss"] = val

        audit(args.wm_window, args.wm_batch, "")
        if horizon > args.wm_window and i % 25 == 0 and self.replay.size >= horizon:
            audit(horizon, min(512, args.wm_batch), "long_")
        return out

    def fit_value(self, x, r, d, alive):
        critic = self.models["critic"]
        opt = self.models["value_opt"]
        inputs, targets, weights = critic_data(critic, self.value_imag, x, r, d, alive)
        losses, norms = [], []
        for _ in range(self.args.critic_epochs):
            order = torch.randperm(len(inputs), device=x.device)
            for idx in order.split(self.args.critic_batch):
                loss = self.fit_loss(critic, inputs[idx], targets[idx], weights[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                norms.append(optimize(critic, opt))
                losses.append(loss.detach())
        return {
            "value_loss": torch.stack(losses).mean(),
            "value_grad_max": torch.stack(norms).max(),
        }

    def iteration(self, i):
        # The current stream owns MJLab, snapshots, normalization and replay
        # writes. The three workers only read the previous complete replay.
        phase, progress, horizon = schedule(i, self.args)
        if self.task.calibration or (
            self.args.contact_refine and i <= self.args.load_warmup_until
        ):
            phase = "wm"
        main = torch.cuda.current_stream() if self.args.overlap else None
        workers = (
            (self.wm_stream, self.pi_stream, self.value_stream)
            if main is not None
            else ()
        )
        self.publish()
        for stream in workers:
            stream.wait_stream(main)
        m = self.models
        try:
            with torch.cuda.stream(self.wm_stream):
                values = self.fit_world()
                values.update(self.validate(i, horizon if phase != "wm" else 0))
            if phase != "wm":
                with torch.cuda.stream(self.pi_stream):
                    with torch.set_grad_enabled(phase == "actor"):
                        loss, x, r, d, alive, survival, score = self.imagine(
                            horizon, progress
                        )
                    values.update(
                        imag_return=-loss.detach(), survival=survival, imag_style=score
                    )
                    # Record the dependency before BPTT. The value worker can
                    # consume detached trajectories while the actor backprops.
                    if workers:
                        self.value_stream.wait_stream(self.pi_stream)
                        for tensor in (x, r, d, alive):
                            tensor.record_stream(self.value_stream)
                    if phase == "actor":
                        m["pi_opt"].zero_grad(set_to_none=True)
                        loss.backward()
                        values["actor_grad"] = optimize(
                            m["actor"], m["pi_opt"], actor=True
                        )
                with torch.cuda.stream(self.value_stream):
                    values.update(self.fit_value(x, r, d, alive))
            # MJLab/Warp retains its original stream. No simulation state is
            # aliased by the imagination inputs or written to replay yet.
            data = self.task.collect(self.collector, self.args.steps, progress)
        finally:
            for stream in workers:
                main.wait_stream(stream)
        if workers:
            for tensor in values.values():
                tensor.record_stream(main)
        # One host read after the joins. No writes/checkpoints on invalid updates.
        stats = dict(zip(values, torch.stack(list(values.values())).tolist()))
        for key, value in stats.items():
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite {key} at iteration {i}")
        for prefix in ("", "long_"):
            if stats.get(prefix + "valid_windows") == 0:
                stats[prefix + "q_rmse"] = stats[prefix + "v_rmse"] = None
        self.replay.ingest(data, None if self.task.calibration else m["actor"], m["wm"])
        if not self.task.calibration:
            update_average(
                m["ema"], m["actor"], self.args.pi_ema if progress > 1 else 0.0
            )
        stats.update(
            stage=phase,
            horizon=0 if phase == "wm" else horizon,
            replay_rows=self.replay.size,
        )
        return data, stats
