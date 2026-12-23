"""Symmetric G1 controller and differentiable foot/torso objectives."""

import torch

from instanttrack.training.networks import Policy

from .style import DT


def speed(cmd):
    return cmd[..., :2].norm(dim=-1) + 0.30 * cmd[..., 2].abs()


def period(cmd, cycle_s=0.0):
    if cycle_s:
        return torch.full_like(cmd[..., 0], cycle_s)
    return (1.12 - 0.29 * speed(cmd)).clamp(0.74, 1.12)


class NaturalPolicy(Policy):
    """Same learned parameters as InstantTrack. Symmetry is imposed in actuator space."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        permutation = [
            *range(6, 12),
            *range(6),
            12,
            13,
            14,
            *range(22, 29),
            *range(15, 22),
        ]
        signs = [1, -1, -1, 1, 1, -1] * 2 + [-1, -1, 1] + [1, -1, -1, 1, -1, 1, -1] * 2
        keep = [1] * 15 + [1, 1, 1, 1, 0, 0, 0] * 2
        obs_ids = list(range(6)) + [i + j for i in (6, 35, 64) for j in permutation]
        # IMU angular rate is an axial vector, gravity is polar.
        obs_sign = [-1, 1, -1, 1, -1, 1] + signs * 3
        # The action still means (target - default) / original_scale in the WM.
        # Bound ankle roll to 11.6 degrees. Keep small residuals about relaxed wrists.
        width = (
            [2.4, 1.3, 1.3, 2.9, 1.11, 0.46] * 2
            + [0.67, 0.43, 0.47]
            + [0.96, 0.36, 0.50, 0.68, 0.43, 1.25, 1.0] * 2
        )
        gain = (
            [1, 1, 1, 1, 1, 0.78] * 2
            + [0.7, 0.55, 0.6]
            + [0.45, 0.32, 0.32, 0.38, 0.32, 0.30, 0.30] * 2
        )
        bias = [0.0] * 15 + [
            -0.15,
            0.0,
            -0.14,
            0.60,
            0.74,
            0.25,
            0.0,
            -0.15,
            0.0,
            0.14,
            0.60,
            -0.74,
            0.25,
            0.0,
        ]
        for name, values in {
            "permutation": permutation,
            "signs": signs,
            "obs_ids": obs_ids,
            "obs_sign": obs_sign,
            "keep": [1] * 6 + keep * 3,
            "mirror_goal": [1, -1, -1, -1, -1],
            "width": width,
            "gain": gain,
            "bias": bias,
        }.items():
            self.register_buffer(name, torch.tensor(values), persistent=False)

    def encode(self, goal):
        return super().encode(torch.cat((goal, goal * self.mirror_goal), -2))

    def forward(self, obs_hist, goal, z=None):
        if z is None:
            z = self.encode(goal)
        obs = obs_hist * self.keep
        other = obs.index_select(-1, self.obs_ids) * self.obs_sign
        raw = super().forward(torch.cat((obs, other), 0), goal, z)
        a, b = raw.chunk(2, 0)
        return (a + b.index_select(-1, self.permutation) * self.signs) * 0.5

    def constrain(self, raw):
        return self.bias + self.width * torch.tanh(raw * self.gain / self.width)


def profile(cmd, phase):
    v = speed(cmd)
    moving = ((v - 0.08) / 0.24).clamp(0, 1)
    amplitude = v.clamp(0, 1.15)
    wave = phase.sin()
    swing = torch.stack((wave, -wave), -1).relu().square() * moving[:, None]
    return swing, moving, amplitude


def natural_prior(action, cmd, phase, scale, cycle_s=0.0):
    """Small direct action cues at real start states keep useful gradients at contact."""
    theta = phase + 0.45
    swing, moving, v = profile(cmd, theta)
    bend = (0.26 + 0.34 * v[:, None]) * swing
    shift = (0.39 * period(cmd, cycle_s) * cmd[:, 0])[:, None] * torch.stack(
        (theta.cos(), -theta.cos()), -1
    )
    delta = action * scale
    hips = delta[:, [0, 6]] - (shift - 0.5 * bend + 0.07)
    knees = delta[:, [3, 9]] - (bend - 0.14)
    arms = delta[:, [15, 22]] + 0.85 * shift + 0.07
    elbow = delta[:, [18, 25]] - (0.48 - 0.25 * moving[:, None])
    return (
        hips.square()
        + 0.7 * knees.square()
        + 1.35 * arms.square()
        + 0.5 * elbow.square()
        + 0.3 * delta[:, [2, 8]].square()
        + 0.3 * delta[:, [16, 23]].square()
    ).mean()


def natural_reward(
    state,
    feet,
    rotation,
    previous,
    cmd,
    phase,
    action,
    prev,
    logits,
    style,
    soft_landing=False,
    posture_weight=0.0,
):
    """All 14 capsule endpoints per foot. Speed is evaluated on the contacting material."""
    p, R, v, _w, q, qd = state
    last, old_feet, old_rotation = previous
    centers = p[:, None] + feet @ R.transpose(-1, -2)
    axes = R[:, None] @ rotation
    old_centers = last[0][:, None] + old_feet @ last[1].transpose(-1, -2)
    old_axes = last[1][:, None] @ old_rotation
    ends = style.ends
    z = (axes[:, :, 2, None, :] * ends).sum(-1) + centers[:, :, 2, None] - 0.01
    height = z.amin(-1)
    # Use the same local point for both timesteps, to avoid penalizing heel-to-toe roll.
    weights = (-z.detach() * 350).softmax(-1)
    bottom = (ends * weights[:, :, :, None]).sum(-2) - 0.01 * axes[:, :, 2].detach()
    foot_vel = (
        centers - old_centers + ((axes - old_axes) @ bottom[..., None]).squeeze(-1)
    ) / DT
    swing, moving, amp = profile(cmd, phase)
    planted = (1 - 4 * swing).clamp(0, 1)
    support = 0.5 * planted + 0.5 * logits.detach().sigmoid()
    goal_z = (0.034 + 0.043 * amp[:, None]) * swing
    lift = (goal_z - height).relu().square().sum(-1)
    roll = axes[:, :, 2, 1]
    tilt = (support * roll.square()).sum(-1)
    skid = (support * foot_vel[:, :, :2].square().sum(-1)).sum(-1)
    impact = (support * (-foot_vel[:, :, 2] - 0.6).relu().square()).sum(-1)
    landing = 0.0
    if soft_landing:
        # The contact classifier may switch after the first impact. Slow the
        # moving sole before touchdown, independently of that classification.
        near = ((0.022 - height.detach()) * 175).sigmoid()
        down = (-foot_vel[:, :, 2] - 0.16).relu()
        tangent = foot_vel[:, :, :2].square().sum(-1)
        landing = (near * (1.5 * tangent + 3.2 * down.square())).sum(-1)
        legs = (action[:, :12] - prev[:, :12]).square().sum(-1)
        landing = landing + 0.48 * v[:, 2].square() + 0.045 * legs
    # Transform velocity to the same heading frame used by the deployment metrics.
    heading = torch.nn.functional.normalize(R[:, :2, 0], dim=-1)
    side = torch.stack((-heading[:, 1], heading[:, 0]), -1)
    vel = torch.stack(((heading * v[:, :2]).sum(-1), (side * v[:, :2]).sum(-1)), -1)
    linear = (vel - cmd[:, :2]).square().sum(-1)
    gap = ((centers[:, 0, :2] - centers[:, 1, :2]) * heading).sum(-1)
    dx = gap + 0.43 * period(cmd, style.cycle_s) * cmd[:, 0] * phase.cos()
    stance_width = ((centers[:, 0, :2] - centers[:, 1, :2]) * side).sum(-1)
    # Torso vertical from G1 waist yaw/roll/pitch.
    yaw, r, pitch = q[:, 12:15].unbind(-1)
    a = pitch.sin()
    b = -r.sin() * pitch.cos()
    up = torch.stack(
        (
            yaw.cos() * a - yaw.sin() * b,
            yaw.sin() * a + yaw.cos() * b,
            r.cos() * pitch.cos(),
        ),
        -1,
    )
    torso = (R @ up[..., None]).squeeze(-1)
    trunk = (torso[:, :2] - 0.06 * heading * cmd[:, :1]).square().sum(-1)
    posture = 0.0
    if posture_weight:
        # Project the full torso up vector and each sole's longitudinal axis
        # into the pelvis heading frame. Joint angles alone miss waist lean
        # and the contribution of hip rotation to foot progression.
        lateral = (torso[:, :2] * side).sum(-1)
        lean = (torso[:, :2] * heading).sum(-1)
        toe = (axes[:, :, :2, 0] * side[:, None]).sum(-1)
        outward = torch.stack((toe[:, 0], -toe[:, 1]), -1)
        line = torch.exp(-4 * cmd[:, 1].square() - 2 * cmd[:, 2].square())
        walk = (cmd[:, 0] / 0.32).clamp(0, 1)
        yaw_loss = (outward - 0.035).square().sum(-1)
        # Keep the sole level laterally through swing. Preserve sagittal
        # toe-off and heel contact rather than requiring a flat whole foot.
        ankle_dv = (qd - last[5])[:, [4, 5, 10, 11]]
        ankle = 34 * roll.square().sum(-1) + 0.085 * ankle_dv.square().sum(-1)
        backward = (0.015 - lean).relu()
        posture = (
            posture_weight
            * walk
            * (
                120 * lateral.square()
                + 6 * yaw.square()
                + 45 * (vel[:, 1] - cmd[:, 1]).square()
                + 205 * backward.square()
                + line * 32 * yaw_loss
                + ankle
            )
        )
    lo, hi = style.limits.unbind(-1)
    guard = 0.08 * (hi - lo)
    margin = (q - (q.clamp(lo + guard, hi - guard))).square().sum(-1)
    torque = style.kp * (style.offset_q + style.scale_q * action - q) - style.kd * qd
    power = (torque * qd).abs().sum(-1)
    accel = (qd - last[5]).square().sum(-1)
    smooth = (action - prev).square().sum(-1)
    return (
        2.6
        - 3.6 * (0.02 + linear).sqrt()
        + 2.25 / (1 + (dx / 0.16).square())
        - 1550 * lift
        - 1.5 * q[:, [2, 8]].square().sum(-1)
        - 1.2 * (q[:, [1, 7]]).square().sum(-1)
        - 30 * (0.16 - stance_width).relu().square()
        - 3 * (q[:, [3, 9]] - 0.52 - 0.58 * swing).square().mean(-1)
        - 2.0 * dx.square()
        - 45 * (height - 0.012 - goal_z).relu().square().sum(-1)
        - 25 * tilt
        - 0.34 * skid
        - 0.15 * impact
        - landing
        - 12 * (stance_width - 0.20).square()
        - 125 * margin
        - 13 * trunk
        - posture
        - 0.00045 * power
        - 0.002 * accel
        - 0.045 * smooth
        - (1 - moving)
        * (0.6 * qd.square().mean(-1) + 1.5 * q[:, 12:15].square().sum(-1))
    )
