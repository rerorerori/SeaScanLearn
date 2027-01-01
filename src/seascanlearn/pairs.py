"""Positive pairs for self-supervised learning. The policy that was asked for is checked against what was drawn."""
from dataclasses import dataclass, field

import numpy as np

POLICIES = ("same_view", "second_pass", "wrong_place", "same_habitat", "same_habitat_matched")


@dataclass(frozen=True)
class Views:
    """One row per (ground block, survey line, side): what the sonar saw of one place in one pass."""
    block: np.ndarray            # id of the ground block
    line: np.ndarray             # id of the survey line (pass)
    side: np.ndarray             # 0 port, 1 starboard
    xy: np.ndarray               # block centre, metres, shape (n, 2)
    range_m: np.ndarray
    altitude_m: np.ndarray
    look_deg: np.ndarray         # direction of view, clockwise from north
    setting: np.ndarray          # range setting of the instrument
    habitat: np.ndarray | None = None   # expert class, negative where unknown

    def __post_init__(self):
        n = len(self.block)
        for name in ("line", "side", "xy", "range_m", "altitude_m", "look_deg", "setting"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} has {len(getattr(self, name))} rows, expected {n}")
        if self.habitat is not None and len(self.habitat) != n:
            raise ValueError("habitat has the wrong length")

    def __len__(self):
        return len(self.block)


def second_pass_pairs(v: Views) -> np.ndarray:
    """All (a, b), a < b in sorting order, that show the same block from two different lines."""
    order = np.lexsort((v.line, v.block))
    b = v.block[order]
    cut = np.r_[0, np.flatnonzero(b[1:] != b[:-1]) + 1, len(b)]
    out = [(order[x], order[y]) for i, j in zip(cut[:-1], cut[1:]) for x in range(i, j) for y in range(x + 1, j)
           if v.line[order[x]] != v.line[order[y]]]
    return np.array(out, int).reshape(-1, 2)


def look_difference(v: Views, a, b):
    return np.abs((v.look_deg[a] - v.look_deg[b] + 180) % 360 - 180)


def candidates(v: Views, a: int, b: int, policy: str, far_m=400.0, tol_range_m=5.0, tol_altitude_m=1.0, tol_look_deg=15.0):
    """Rows that may replace b, the true second look at the place of a. An empty result is returned, never relaxed."""
    if policy == "same_view":
        return np.array([a])
    if policy == "second_pass":
        return np.array([b])
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; choose from {POLICIES}")
    ok = (v.line != v.line[a]) & (np.hypot(*(v.xy - v.xy[a]).T) >= far_m)
    if policy.startswith("same_habitat"):
        if v.habitat is None:
            raise ValueError("this policy needs habitat labels")
        ok &= (v.habitat == v.habitat[a]) & (v.habitat >= 0)
    if policy == "same_habitat_matched":     # replacement looks at its ground the way b looked at the ground of a
        ok &= (v.side == v.side[b]) & (v.setting == v.setting[b])
        ok &= np.abs(v.range_m - v.range_m[b]) <= tol_range_m
        ok &= np.abs(v.altitude_m - v.altitude_m[b]) <= tol_altitude_m
        ok &= np.abs((v.look_deg - v.look_deg[b] + 180) % 360 - 180) <= tol_look_deg
    return np.flatnonzero(ok)


def sample_partner(v: Views, a: int, b: int, policy: str, rng, **tolerances) -> int:
    c = candidates(v, a, b, policy, **tolerances)
    if not len(c):
        raise LookupError(f"no partner for row {a} under {policy!r}")
    return int(rng.choice(c))


@dataclass
class PairAudit:
    """Record every pair that enters the loss, then compare the record with the policy that was promised."""
    views: Views
    policy: str
    far_m: float = 400.0
    seen: list = field(default_factory=list)

    def add(self, a, b):
        self.seen.append((int(a), int(b)))

    def summary(self) -> dict:
        if not self.seen:
            raise AssertionError("no pair was recorded")
        v, (a, b) = self.views, np.array(self.seen).T
        out = dict(pairs=len(a), same_line=float((v.line[a] == v.line[b]).mean()),
                   same_block=float((v.block[a] == v.block[b]).mean()),
                   far=float((np.hypot(*(v.xy[a] - v.xy[b]).T) >= self.far_m).mean()),
                   unique_views=int(len(np.unique(np.r_[a, b]))))
        if v.habitat is not None:
            out["same_habitat"] = float(((v.habitat[a] == v.habitat[b]) & (v.habitat[a] >= 0)).mean())
        return out

    def verify(self) -> dict:
        s = self.summary()
        want = {"same_view": dict(same_line=1.0, same_block=1.0), "second_pass": dict(same_line=0.0, same_block=1.0),
                "wrong_place": dict(same_line=0.0, far=1.0),
                "same_habitat": dict(same_line=0.0, far=1.0, same_habitat=1.0),
                "same_habitat_matched": dict(same_line=0.0, far=1.0, same_habitat=1.0)}[self.policy]
        bad = {k: (s.get(k), x) for k, x in want.items() if s.get(k) != x}
        if bad:
            raise AssertionError(f"policy {self.policy!r} was promised, but the drawn pairs differ (found, expected): {bad}")
        return s
