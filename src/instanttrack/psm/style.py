"""G1 inference contract for Nedelchev et al., Predictive Style Matching, 7b171f3."""

import hashlib
from pathlib import Path

import mujoco
import torch
from torch import nn

from instanttrack.utils.rotations import axis_angle_to_mat, mv3, quat_to_mat, yaw_mat

SHA = "3cc4467a795a299d07e1d6c59f8e05962c84da996e1151a382002b95e5b7e1e3"
HISTORY = 25
DT = 0.02
SIDES = ("left", "right")
LEGS = tuple(
    f"{side}_{joint}_joint"
    for side in SIDES
    for joint in (
        "hip_pitch",
        "hip_roll",
        "hip_yaw",
        "knee",
        "ankle_pitch",
        "ankle_roll",
    )
)
UPPER = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint") + tuple(
    f"{side}_{joint}_joint"
    for side in SIDES
    for joint in (
        "shoulder_pitch",
        "shoulder_roll",
        "shoulder_yaw",
        "elbow",
        "wrist_roll",
        "wrist_pitch",
        "wrist_yaw",
    )
)
FEET = tuple(f"{s}_ankle_roll_link" for s in SIDES)


def command_features(cmd):
    x, y, w = cmd.unbind(-1)
    parts = [cmd]
    for t in (0.3, 0.6, 0.9):
        angle = w * t
        a = t * torch.sinc(angle / torch.pi)
        b = t * 0.5 * angle * torch.sinc(angle / (2 * torch.pi)).square()
        parts.append(
            torch.stack(
                (x * a - y * b, x * b + y * a, angle.cos(), angle.sin(), angle), -1
            )
        )
    return torch.cat(parts, -1)


class Predictor(nn.Module):
    def __init__(self, path: Path):
        super().__init__()
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
            raise ValueError(
                "Expected the pinned 50 Hz G1 PSM predictor (see docs/psm_g1.md)"
            )
        state = torch.load(path, weights_only=True, map_location="cpu")
        self._gru = nn.GRU(14, 128, batch_first=True)
        self._head = nn.Sequential(
            nn.Linear(152, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 300),
        )
        for name, tensor in state.items():
            if not name.startswith("_"):
                self.register_buffer(name, tensor)
        self.load_state_dict(state, strict=True)
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, hist, cmd):
        # [t-24..t] -> first forecast at t+1. Output is two time-major blocks.
        legs, feet, vel = hist.split((8, 6, 3), -1)
        x = torch.cat(
            (
                (legs - self.leg_pos_mean) / self.leg_pos_std,
                (feet - self.foot_pos_mean) / self.foot_pos_std,
            ),
            -1,
        )
        vel = (vel - self.body_vel_mean) / self.body_vel_std
        c = (command_features(cmd) - self.cmd_mean) / self.cmd_std
        z = self._gru(x)[1][-1]
        y = (
            self._head(torch.cat((z, vel.mean(1), vel[:, -1], c), -1)) * self.y_std
            + self.y_mean
        )
        return y[:, :17], y[:, 170:183]


def twist(state):
    _, R, v, w, _, _ = state
    planar = mv3(yaw_mat(R).transpose(-1, -2), v)[..., :2]
    return torch.cat((planar, w[..., 2:3]), -1)


class G1Style:
    def __init__(self, path, xml, names, device):
        if tuple(names) != LEGS + UPPER:
            raise ValueError(f"Unexpected G1 joint order: {names}")
        self.predict = Predictor(path).to(device)
        # Parallel left/right FK, ending at the ankle roll link origin, not the sole.
        m = mujoco.MjModel.from_xml_path(str(xml))
        ids = [m.joint(n).id for n in LEGS]
        bodies = m.jnt_bodyid[ids]
        for i, b in enumerate(bodies):
            parent = m.body("pelvis").id if i % 6 == 0 else bodies[i - 1]
            if m.body_parentid[b] != parent or m.jnt_pos[ids[i]].any():
                raise ValueError("Unexpected G1 leg kinematics")

        def tensor(x):
            return torch.as_tensor(x, device=device, dtype=torch.float32)

        self.natural = False
        geom = [
            [m.geom(f"{s}_foot{i}_collision").id for i in range(1, 8)] for s in SIDES
        ]
        center = tensor(m.geom_pos[geom])
        axis = (
            quat_to_mat(tensor(m.geom_quat[geom]))[..., 2]
            * tensor(m.geom_size[geom])[..., 1:2]
        )
        self.ends = torch.cat((center - axis, center + axis), 1)
        self.offset = tensor(m.body_pos[bodies]).reshape(2, 6, 3)
        self.rot = quat_to_mat(tensor(m.body_quat[bodies]).reshape(2, 6, 4))
        self.axis = tensor(m.jnt_axis[ids]).reshape(2, 6, 3)
        upper_ids = [m.joint(n).id for n in UPPER]
        upper_bodies = m.jnt_bodyid[upper_ids]
        for i, b in enumerate(upper_bodies):
            parent = m.body("pelvis").id if i == 0 else upper_bodies[i - 1]
            if i == 10:
                parent = upper_bodies[2]
            if m.body_parentid[b] != parent or m.jnt_pos[upper_ids[i]].any():
                raise ValueError("Unexpected G1 upper body kinematics")
        self.upper_rot = quat_to_mat(tensor(m.body_quat[upper_bodies]))
        self.upper_axis = tensor(m.jnt_axis[upper_ids])
        self.arm_offset = tensor(m.body_pos[upper_bodies[3:]]).reshape(2, 7, 3)
        # Constant first moments for subtree reduction in the G1 joint tree.
        ids = [m.body("pelvis").id, *bodies, *upper_bodies]
        total = m.body_mass.sum()
        self.mass_arm = tensor(m.body_ipos[ids] * (m.body_mass[ids, None] / total))
        self.mass_link = tensor(
            m.body_pos[ids] * (m.body_subtreemass[ids, None] / total)
        )
        self.chest = tensor([0.0, 0.0, 0.28])
        self.waist_offset = tensor(m.body_pos[upper_bodies[:3]])
        self.limits = tensor(m.jnt_range[[m.joint(n).id for n in names]])
        self.std = tensor(
            [0.15, 0.12, 0.12] + [0.32, 0.24, 0.32, 0.40, 1.0, 1.0, 1.0] * 2
        )
        self.weight = tensor([1.0] * 3 + [1.0, 1.0, 1.0, 0.55, 0.0, 0.0, 0.0] * 2)

    def feet(self, q):
        a = q[..., :12].unflatten(-1, (2, 6))
        local = self.rot @ axis_angle_to_mat(self.axis, a)
        R = local[..., 0, :, :]
        p = self.offset[:, 0]
        for i in range(1, 6):
            p = p + mv3(R, self.offset[:, i])
            R = R @ local[..., i, :, :]
        return p, R

    def balance_points(self, state):
        """Whole-body mass centre and upper chest in world coordinates."""
        p, R, _, _, q, _ = state
        leg = self.rot @ axis_angle_to_mat(self.axis, q[:, :12].reshape(-1, 2, 6))
        local = self.upper_rot @ axis_angle_to_mat(self.upper_axis, q[:, 12:])
        arm = local[:, 3:].reshape(-1, 2, 7, 3, 3)

        def limbs(rot, first, end):
            joint = self.mass_link[first:end].reshape(2, -1, 3)
            com = self.mass_arm[first:end].reshape(2, -1, 3)
            moment = 0.0
            for i in reversed(range(rot.shape[2])):
                moment = joint[:, i] + mv3(rot[:, :, i], com[:, i] + moment)
            return moment.sum(1)

        moment = limbs(arm, 16, 30)
        chest = self.chest
        for i in (2, 1, 0):
            moment = self.mass_link[13 + i] + mv3(
                local[:, i], self.mass_arm[13 + i] + moment
            )
            chest = self.waist_offset[i] + mv3(local[:, i], chest)
        com = self.mass_arm[0] + moment + limbs(leg, 1, 13)
        return p + mv3(R, com), p + mv3(R, chest)

    def wrist_delta(self, q):
        """Left minus right wrist yaw link origin, in the pelvis frame."""
        local = self.upper_rot @ axis_angle_to_mat(self.upper_axis, q[..., 12:])
        waist = local[..., 0, :, :] @ local[..., 1, :, :] @ local[..., 2, :, :]
        arms = local[..., 3:, :, :].unflatten(-3, (2, 7))
        p = self.arm_offset[:, -1]
        for i in range(5, -1, -1):
            p = self.arm_offset[:, i] + mv3(arms[..., i, :, :], p)
        return mv3(waist, p[..., 0, :] - p[..., 1, :])

    def features(self, state, feet):
        q = state[4]
        return torch.cat((q[..., :4], q[..., 6:10], feet.flatten(-2), twist(state)), -1)

    def reward(self, state, feet, history, cmd, valid, gait):
        # Only the target is detached. Predicted joints/feet retain the WM gradients.
        upper, body = self.predict(history, cmd)
        q = state[4][:, 12:]
        lo, hi = self.limits[12:].unbind(-1)
        err = (q - upper.clamp(lo, hi)) / self.std
        pose = (-(err.square() * self.weight).sum(-1) / self.weight.sum()).exp()
        if self.natural:
            # Group-wise robust tracking keeps gradients on outlying arms.
            upper_error = q - upper.clamp(lo, hi)
            arm = upper_error[:, 3:].reshape(-1, 2, 7)

            def match(e, scale):
                return (1 - (1 + (e / scale).square()).sqrt()).mean(-1)

            pose = (
                1
                + 0.45 * match(upper_error[:, :3], 0.18)
                + 0.58 * match(arm[:, :, :4].flatten(1), 0.31)
                + 0.4 * match(arm[:, :, 4:].flatten(1), 0.24)
            )
            _, axes = self.feet(state[4])
            pitch_sin = -axes[:, :, 2, 0]
            yaw_sin = axes[:, :, 1, 0]
            orientation = (pitch_sin - body[:, 4:6].sin()).square() + 1.5 * (
                yaw_sin - body[:, 6:8].clamp(-0.19, 0.19).sin()
            ).square()
            pose = pose - 0.42 * orientation.sum(-1)
        width = (feet[:, 0, 1] - feet[:, 1, 1]).abs()
        width_score = (-((width - body[:, 9].clamp(0.10, 0.32)) / 0.09).square()).exp()
        # Pelvis gravity components avoid angle wrapping at large tilt.
        roll, pitch = body[:, :2].clamp(-0.25, 0.25).unbind(-1)
        tilt = torch.stack((-pitch.sin(), roll.sin() * pitch.cos()), -1)
        pelvis_score = (-((state[1][:, 2, :2] - tilt) / 0.13).square().mean(-1)).exp()
        height_score = (
            -((state[0][:, 2] - body[:, 12].clamp(0.70, 0.81)) / 0.06).square()
        ).exp()
        # Do not force a forward-walking prior onto standing, turns or recovery.
        confidence = (cmd[:, 0] / 0.35).clamp(0, 1) * (
            -cmd[:, 1].square() / 0.36 - cmd[:, 2].square() / 2.25
        ).exp()
        return (
            valid.float()
            * confidence
            * (
                pose
                + gait
                * (0.25 * width_score + 0.15 * pelvis_score + 0.15 * height_score)
            )
        )
