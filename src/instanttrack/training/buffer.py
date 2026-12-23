"""Fixed-size GPU replay buffer of simulator transitions, laid out as (time, env)."""

from __future__ import annotations

import torch

from instanttrack.tasks.tracking.mdp import state_dim


def fields(
    num_j: int,
    xi_dim: int,
    obs_dim: int | None = None,
    obs_state_dim: int | None = None,
    contact_labels: bool = False,
    gate_context_dim: int = 0,
    contact_observation: bool = False,
    state_joints: int | None = None,
) -> dict:
    state_width = state_dim(num_j if state_joints is None else state_joints)
    out = {
        "s": (state_width, torch.float32),
        "s1": (state_width, torch.float32),
        "a": (num_j, torch.float32),
        "a_prev": (num_j, torch.float32),
        "xi": (xi_dim, torch.float32),
        "r": ((), torch.float32),
        "f": ((), torch.long),
        "ep_step": ((), torch.int32),
        "done": ((), torch.bool),
        "cut": ((), torch.bool),
    }
    if contact_observation:
        if not contact_labels:
            raise ValueError("Contact-estimator replay requires measured labels")
        out.update(
            contact_features=(96, torch.float32),
            contact_current=(4, torch.uint8),
            contact_valid=((), torch.bool),
        )
    if gate_context_dim:
        out["gate_context"] = (gate_context_dim, torch.float32)
        out["push_next"] = (6, torch.float32)
    if contact_labels:
        out["contact_last"] = (
            4,
            torch.uint8,
        )  # left heel/forefoot, right heel/forefoot
        out["ref_lift"] = (2, torch.uint8)  # reference phase at f+1, not actual support
    if (
        obs_dim is not None
    ):  # stateful sensing: the observation as seen and the sensing state after it
        out["o"] = (obs_dim, torch.float32)
        out["obs_state"] = (obs_state_dim, torch.float32)
    return out


class ReplayBuffer:
    def __init__(self, T: int, N: int, device: str, num_j: int, xi_dim: int, obs_dim: int | None = None,
                 obs_state_dim: int | None = None, contact_labels: bool = False, gate_context_dim: int = 0, train_envs: int | None = None, contact_observation: bool = False, state_joints: int | None = None):  # fmt: skip
        self.T, self.N, self.device = T, N, device
        self.fields = fields(
            num_j,
            xi_dim,
            obs_dim,
            obs_state_dim,
            contact_labels,
            gate_context_dim,
            contact_observation,
            state_joints,
        )
        self.train_envs = N if train_envs is None else train_envs
        if not 0 < self.train_envs <= N:
            raise ValueError("Invalid training environment partition")
        self.data = {}
        for k, (shape, dt) in self.fields.items():
            shp = (T, N) + ((shape,) if isinstance(shape, int) else shape)
            self.data[k] = torch.zeros(shp, dtype=dt, device=device)
        self.ptr, self.size = 0, 0
        # --cuda_graph: a device copy of ``ptr``, so that sampling captured in a CUDA graph follows the write head
        self.ptr_t = None
        # --graph_early: a device copy of ``size`` too; sampling bounds follow it (uniform draws scaled by the fill level
        # instead of randint with a host bound), so the captured updates stay valid while the buffer fills
        self.size_t = None
        # train.py --exam_frac: (n0, p) device scalars; imagination starts come with probability p from worlds [0, n0)
        self.start_split = None
        # train.py --exposure_log: optional side tensor storing per-transition episode source (0=pri,1=fail,2=unif,3=prac)
        self.exp_src = None

    def enable_exposure(self):
        self.exp_src = torch.full(
            (self.T, self.N), 3, dtype=torch.int8, device=self.device
        )

    def use_device_ptr(self, device_size: bool = False):
        self.ptr_t = torch.full((), self.ptr, dtype=torch.long, device=self.device)
        if device_size:
            self.size_t = torch.full(
                (), self.size, dtype=torch.long, device=self.device
            )

    def _randint(self, n, B: int) -> torch.Tensor:
        """Uniform integers in [0, n) with n a host int, or (--graph_early) a device tensor."""
        if self.size_t is None:
            return torch.randint(0, n, (B,), device=self.device)
        return torch.minimum((torch.rand(B, device=self.device) * n).long(), n - 1)

    def add(self, tr: dict):
        for k in self.fields:
            self.data[k][self.ptr] = tr[k]
        if self.exp_src is not None and "exp_src" in tr:
            self.exp_src[self.ptr] = tr["exp_src"]
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)
        if self.ptr_t is not None:
            self.ptr_t.fill_(self.ptr)
        if self.size_t is not None:
            self.size_t.fill_(self.size)

    def add_device(self, tr: dict):
        """add() at the device-side write head (train.py --collect_graph: capturable). Advances ptr_t / size_t on the
        device; the host-side ptr / size are advanced by advance_host() after each replay."""
        row = self.ptr_t.view(1)
        for k in self.fields:
            self.data[k].index_copy_(
                0, row, tr[k].unsqueeze(0).to(self.data[k].dtype)
            )  # add() casts the same way
        if self.exp_src is not None and "exp_src" in tr:
            self.exp_src.index_copy_(0, row, tr["exp_src"].unsqueeze(0))
        self.ptr_t.copy_((self.ptr_t + 1) % self.T)
        self.size_t.copy_(torch.clamp(self.size_t + 1, max=self.T))

    def advance_host(self):
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        """Map age-ordered time index (0 = oldest) to the storage row."""
        ptr = self.ptr_t if self.ptr_t is not None else self.ptr
        size = self.size_t if self.size_t is not None else self.size
        return (ptr - size + age) % self.T

    def sample_windows(
        self,
        B: int,
        k: int,
        validation: bool = False,
        indices=None,
        metadata: bool = False,
        env_stop: int | None = None,
        recent: int | None = None,
        exposure: bool = False,
    ):
        """k-step windows; returns dict of (B, k, ...) tensors and a validity mask (B, k)."""
        if validation and self.train_envs == self.N:
            raise ValueError("No held-out environments configured")
        if recent is not None and recent < k:
            raise ValueError("recent must cover a full requested window")
        size = self.size_t if self.size_t is not None else self.size
        lower = (
            (size - recent).clamp_min(0)
            if recent is not None and torch.is_tensor(size)
            else max(0, size - recent)
            if recent is not None
            else 0
        )
        t0 = lower + self._randint(size - k + 1 - lower, B)
        lo, hi = (self.train_envs, self.N) if validation else (0, self.train_envs)
        if env_stop is not None:
            if validation or not 0 < env_stop <= self.train_envs:
                raise ValueError(
                    "Real value samples must remain in training environments"
                )
            hi = env_stop
        env = torch.randint(lo, hi, (B,), device=self.device)
        if indices is not None:
            if not validation:
                raise ValueError(
                    "Explicit validation windows cannot enter training sampling"
                )
            t0, env = indices
            if (
                t0.shape != (B,)
                or env.shape != (B,)
                or bool(((env < lo) | (env >= hi)).any())
            ):
                raise ValueError("Invalid held-out window indices")
        ages = t0.unsqueeze(-1) + torch.arange(k, device=self.device)
        rows = self._row(ages)
        e = env.unsqueeze(-1).expand_as(rows)
        out = {
            key: self.data[key][rows, e]
            for key in ("s", "s1", "a", "a_prev", "xi", "cut")
        }
        if "contact_last" in self.data:
            out["contact_last"] = self.data["contact_last"][rows, e]
            out["ref_lift"] = self.data["ref_lift"][rows, e]
        if validation or metadata:
            for key in ("f", "r", "done", "gate_context", "push_next"):
                if key in self.data:
                    out[key] = self.data[key][rows, e]
        if exposure:
            if "f" not in out:
                out["f"] = self.data["f"][rows, e]
            if self.exp_src is not None:
                out["exp_src"] = self.exp_src[rows[:, 0], env]
        # transition j is valid if the state stayed continuous (no episode end, no push) after 0..j-1
        d = out["cut"].float()
        mask = torch.cumprod(
            torch.cat((torch.ones(B, 1, device=self.device), 1 - d[:, :-1]), -1), -1
        )
        out["mask"] = mask
        return out

    def sample_starts(self, B: int, hist: int, exposure: bool = False):
        """Start points for imagination plus the indices of their observation history (oldest first)."""
        age = self._randint(self.size_t if self.size_t is not None else self.size, B)
        if self.start_split is None:
            env = torch.randint(0, self.train_envs, (B,), device=self.device)
        else:  # train.py --exam_phase split: share p of the starts from worlds [0, n0) (practice), the rest from [n0, N)
            n0, p = self.start_split
            u = torch.rand(B, device=self.device)
            e0 = (u * n0).long().clamp(max=n0 - 1)
            e1 = n0 + (u * (self.N - n0)).long().clamp(max=self.N - n0 - 1)
            env = torch.where(torch.rand(B, device=self.device) < p, e0, e1).clamp(
                max=self.N - 1
            )
        return self.starts_at(age, env, hist, exposure=exposure)

    def starts_at(
        self, age: torch.Tensor, env: torch.Tensor, hist: int, exposure: bool = False
    ):
        """Start points at the transitions (age, env) (age 0 = oldest) plus their observation history (oldest first)."""
        row = self._row(age)
        ep_step = self.data["ep_step"][row, env].long()
        back = torch.arange(hist - 1, -1, -1, device=self.device)  # hist-1 ... 0
        back = torch.minimum(
            back.unsqueeze(0), ep_step.unsqueeze(-1)
        )  # stay inside the episode
        back = torch.minimum(back, age.unsqueeze(-1))  # stay inside the buffer
        hrows = self._row(age.unsqueeze(-1) - back)
        henv = env.unsqueeze(-1).expand_as(hrows)
        stateful = "o" in self.data
        start = {
            k: self.data[k][row, env]
            for k in ("s", "a_prev", "xi", "f") + (("obs_state",) if stateful else ())
        }
        if "gate_context" in self.data:
            start["gate_context"] = self.data["gate_context"][row, env]
        if exposure and self.exp_src is not None:
            start["exp_src"] = self.exp_src[row, env]
        hist_d = {
            k: self.data[k][hrows, henv]
            for k in ("s", "a_prev", "xi", "f") + (("o",) if stateful else ())
        }
        return start, hist_d


def contact_examples(data, age, env, ptr, size):
    """Current sensor histories; first solved frame repeats across left padding.

    Episode step 0 has no measured current contact and is masked. Pushes remain
    valid examples; only an actual reset / missing history cuts this sequence.
    """
    capacity = data["contact_features"].shape[0]
    row = (ptr - size + age) % capacity
    steps = data["ep_step"][row, env].long()
    back = torch.arange(3, -1, -1, device=age.device)[None]
    back = torch.minimum(back, (steps - 1).clamp_min(0)[:, None])
    back = torch.minimum(back, age[:, None])
    rows = (ptr - size + age[:, None] - back) % capacity
    mask = (
        data["contact_valid"][row, env]
        & data["contact_valid"][rows, env[:, None]].all(-1)
        & (age >= (steps - 1).clamp(0, 3))
    )
    return (
        data["contact_features"][rows, env[:, None]],
        data["contact_current"][row, env],
        mask,
    )
