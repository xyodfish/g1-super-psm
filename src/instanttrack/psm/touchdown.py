"""G1 substep supervision and differentiable landing costs for InstantTrack."""

import torch
from torch.nn import functional as F

from instanttrack.training.networks import mlp, run_mlp

from .natural import period


def install_load_head(wm, optimizer):
    # Keep the dimensions, weights and Adam slots of the original transition model.
    wm.load_head = mlp(
        wm.base_in_dim + wm.out_dim + 2, [256, 256], 8, act=torch.nn.SiLU
    ).to(wm.error_floor.device)
    optimizer.add_param_group({"params": wm.load_head.parameters(), "lr": 0.0006})


def forces(wm, x, a, prev, y, logits):
    """Reconstruct the four vertical loads from a simulated transition, never the label."""
    u = wm.normalize_inputs(wm.inputs(x, a, prev, a[..., :0]))
    d = wm.out_norm(wm.targets(x, y))
    features = torch.cat((u, d, logits.clamp(-8, 8) * 0.25), -1)
    return run_mlp(wm.load_head, features).unflatten(-1, (2, 4))


def fit_events(wm, w, mask):
    from instanttrack.tasks.tracking.mdp import unflatten_state

    a = w["a"].flatten(0, 1)
    prev = w["a_prev"].flatten(0, 1)
    x = unflatten_state(w["s"].flatten(0, 1))
    y = unflatten_state(w["s1"].flatten(0, 1))
    f = w["xi"][..., 2:].reshape(-1, 2, 4)
    load = f.amax(-1)
    # Use chronological, within-step jumps plus high loads as event weights.
    jump = (f[..., 1:] - f[..., :-1]).abs().amax(-1)
    event = ((jump > 120) | (load > 460)).any(-1)
    valid = mask.flatten()
    weight = valid * (1 + 3 * event.float())
    est, logit = wm.step_c(x, a, prev, a[:, :0])
    err = wm.state_error(est, y) / torch.maximum(wm.inc_norm.std(), wm.error_floor)
    focus = torch.cat((err[:, 6:12], err[:, 41:53]), -1)
    loss = F.smooth_l1_loss(focus, torch.zeros_like(focus), reduction="none").mean(-1)
    contact = F.binary_cross_entropy_with_logits(
        logit, (f[..., -1] > 20).float(), reduction="none"
    ).mean(-1)
    # Do not distort the state estimate to encode the auxiliary force target.
    prediction = forces(wm, x, a, prev, tuple(z.detach() for z in est), logit.detach())
    ferr = F.smooth_l1_loss(
        prediction, (f / 350).clamp(0, 5), beta=0.20, reduction="none"
    ).mean((-1, -2))
    return (
        weight * (0.38 * loss + 0.12 * contact + 0.32 * ferr)
    ).sum() / weight.sum().clamp_min(1)


def footwork(
    wm,
    style,
    previous,
    state,
    feet,
    rot,
    action,
    prev,
    cmd,
    phase,
    logits,
    strength,
    landing_weight,
    stride_polish,
    balance_weight=0.0,
):
    x, old_feet, old_rot = previous
    p, R, _, _, _, qd = state
    force = forces(wm, x, action, prev, state, logits)
    load = force.mean(-1)
    peak = force.amax(-1)
    heading = F.normalize(R[:, :2, 0], dim=-1)
    center = p[:, None] + feet @ R.transpose(-1, -2)
    axes = R[:, None] @ rot
    prev_center = x[0][:, None] + old_feet @ x[1].transpose(-1, -2)
    prev_axes = x[1][:, None] @ old_rot
    z = center[:, :, 2, None] + (axes[:, :, 2, None, :] * style.ends).sum(-1) - 0.01
    height = z.amin(-1)
    # A smooth contact point avoids switching between heel and toe for flat soles.
    point = ((-350 * z.detach()).softmax(-1)[..., None] * style.ends).sum(
        -2
    ) - 0.01 * axes[:, :, 2].detach()
    velocity = (
        center - prev_center + ((axes - prev_axes) @ point[..., None]).squeeze(-1)
    ) / 0.02
    wave = torch.stack((phase.sin(), -phase.sin()), -1)
    swing = (wave * 1.8).clamp(0, 1)
    support = (-wave * 2.5).clamp(0, 1)
    forward = (cmd[:, 0] / 0.38).clamp(0, 1) * torch.exp(
        -cmd[:, 1].square() * 4 - cmd[:, 2].square() * 0.7
    )
    target = (0.032 + 0.032 * cmd[:, 0:1].clamp(0, 1.1)) * wave.relu()
    dz = (height - target).clamp(-0.09, 0.09)
    track = (
        900 * dz.square()
        + 2.1 * support * (1 - load).square()
        + 2.5 * swing * load.square()
    )
    gap = ((center[:, 0, :2] - center[:, 1, :2]) * heading).sum(-1)
    stride = gap + 0.44 * period(cmd, style.cycle_s) * cmd[:, 0] * phase.cos()
    pattern = track.sum(-1) + 19 * stride.square()
    # A short braking step should not incur the full steady-gait loss.
    planted = (load.detach() * 1.6).clamp(0, 1)
    skid = planted * velocity[:, :, :2].square().sum(-1)
    hard = (peak - 1.26).relu().square()
    impact = planted * (-velocity[:, :, 2] - 0.45).relu().square()
    slew = ((action - prev)[:, :12] * style.scale_q[:12]).square().sum(-1)
    excess = (qd[:, :12].abs() - 4.5).relu().square().sum(-1)
    penalty = (
        (0.54 * skid + 1.5 * hard + 0.65 * impact).sum(-1)
        + 0.65 * slew
        + 0.024 * excess
    )
    if landing_weight:
        # A strike in substep 4 can have a small mean load but a large peak.
        # Include descending soles just before first contact. Detach this gate
        # to prevent the policy from evading the cost through load or height.
        near = ((0.021 - height) / 0.018).clamp(0, 1)
        descending = (-velocity[:, :, 2] / 0.22).clamp(0, 1)
        gate = torch.maximum((peak * 1.8).clamp(0, 1), near * descending).detach()
        slide = velocity[:, :, :2].square().sum(-1)
        strike = (-velocity[:, :, 2] - 0.24).relu().square()
        penalty = penalty + landing_weight * (
            gate * (slide + 0.8 * strike) + (peak - 1.18).relu().square()
        ).sum(-1)
    cost = forward * (strength * pattern + penalty)
    if stride_polish:
        # Slow the descending material point before force builds up. In
        # particular, front-load the swing and keep the toe-off unconstrained.
        cos = torch.stack((phase.cos(), -phase.cos()), -1)
        approach = ((0.055 - height) * 25).clamp(0, 1) * (-cos * 1.6).clamp(0, 1)
        gate = (approach * ((-velocity[:, :, 2] + 0.05) * 3.5).clamp(0, 1)).detach()
        slide = velocity[:, :, :2].square().sum(-1)
        strike = (-velocity[:, :, 2] - 0.27).relu().square()
        slow = (gate * (slide + 0.55 * strike)).sum(-1)
        # Lengthen the loaded leg in midstance and permit knee flexion at impact.
        q = state[4]
        mid = planted * (-wave).relu()
        flex = (mid * (q[:, [3, 9]] - 0.22).square()).sum(-1)
        # Track a contralateral shoulder swing with a delayed elbow bend.
        # Joint angles below are in radians in G1's native joint coordinates.
        reach = cmd[:, 0:1].clamp(0, 1.1)
        shoulder = q[:, [15, 22]] - (0.08 - 0.36 * reach * (0.62 * cos + 0.78 * wave))
        elbow = q[:, [18, 25]] - (0.97 - 0.19 * reach * (0.88 * cos - 0.47 * wave))
        arm = (17 * shoulder.square() + 7 * elbow.square()).sum(-1)
        walk = 1.35 * slow + 17 * flex + arm + 120 * (p[:, 2] - 0.808).square()
        # Require quiet double support only after forward momentum dissipates.
        rest = (cmd.norm(dim=-1) < 0.10).float() * (
            1 - state[2][:, :2].detach().norm(dim=-1) / 0.36
        ).clamp(0, 1)
        settle = (
            3 * (load - 0.47).square() + 550 * height.relu().square() + 0.75 * slide
        ).sum(-1)
        settle = (
            settle
            + 0.025 * qd[:, :12].square().sum(-1)
            + 18 * state[2][:, :2].square().sum(-1)
        )
        cost = cost + stride_polish * (forward * walk + rest * settle)
    if balance_weight:
        # The stance boundary is phase pi. Toe down just after toe-off, swing
        # through neutral, heel leading at touchdown. Use continuous lobes.
        cosine = torch.stack((phase.cos(), -phase.cos()), -1)
        toe = (0.84 * cosine + 0.54 * wave).relu().pow(4)
        heel = (-0.90 * cosine + 0.44 * wave).relu().pow(4)
        desired = cmd[:, :1].clamp(0, 1.15) * (0.16 * toe - 0.088 * heel)
        pitch = -axes[:, :, 2, 0]
        bank = axes[:, :, 2, 1]
        rate = (axes[:, :, 2, :2] - prev_axes[:, :, 2, :2]) / 0.02
        sole = (
            92 * (pitch - desired).square()
            + 124 * bank.square()
            + 0.08 * rate.square().sum(-1)
        ).sum(-1)
        # Penalise shocks even during deceleration, when forward is zero.
        descending = ((0.044 - height) * 30).clamp(0, 1).detach()
        drop = descending * (-velocity[:, :, 2] - 0.19).relu().square()
        shock = 3.6 * (peak - 1.18).relu().square() + 1.1 * (
            force.diff(dim=-1).abs() - 0.55
        ).relu().square().sum(-1)
        sole = sole * ((1.16 - cmd[:, 0]) / 0.22).clamp(0, 1)
        cost = cost + balance_weight * (forward * sole + (shock + 3.0 * drop).sum(-1))
    return cost


def cycle_cost(state, feet, old_feet, cmd, phase, logits, speed_lock):
    """Follow a smooth ground-relative swing speed; recover full tracking accuracy."""
    from .style import twist

    heading = F.normalize(state[1][:, :2, 0], dim=-1)
    signed = torch.stack((phase.sin(), -phase.sin()), -1)
    speed = (((feet - old_feet)[:, :, :2] / 0.02) * heading[:, None]).sum(-1)
    # Integral of 4 sin² over half a cycle gives a full stride per foot.
    desired = 4 * cmd[:, 0:1] * signed.relu().square()
    sweep = F.smooth_l1_loss(speed, desired, beta=0.48, reduction="none").sum(-1)
    support = F.softplus(logits * signed.sign()) * signed.abs()
    err = twist(state) - cmd
    cost = (
        6 * ((err[:, 0].square() + 0.0049).sqrt() - 0.07)
        + 5 * ((err[:, 1].square() + 0.0036).sqrt() - 0.06)
        + 3.5 * ((err[:, 2].square() + 0.0064).sqrt() - 0.08)
    )
    walking = (cmd[:, 0] / 0.42).clamp(0, 1) * torch.exp(
        -4 * cmd[:, 1].square() - 0.9 * cmd[:, 2].square()
    )
    if speed_lock:
        # Track the pelvis inside the stride, including when the support leg changes.
        # Saturate the slope on abrupt switches; leave stopping to the braking loss.
        vx = (err[:, 0].square() + 0.0025).sqrt() - 0.05
        roll = state[1][:, 2, 1]
        cost = cost + speed_lock * walking * (16 * vx + 28 * roll.square())
    return cost + walking * (1.15 * sweep + 0.19 * support.sum(-1))
