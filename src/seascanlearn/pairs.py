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
        for name in ("block", "line", "side", "setting", "habitat"):   # a list == a number is one answer, not one per row
            if getattr(self, name) is not None:
                value = np.asarray(getattr(self, name))
                if value.ndim != 1:
                    raise ValueError(f"{name} has shape {value.shape}, expected one value per row")
                object.__setattr__(self, name, value)
        for name in ("line", "side", "xy", "range_m", "altitude_m", "look_deg", "setting"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} has {len(getattr(self, name))} rows, expected {n}")
        if self.habitat is not None and len(self.habitat) != n:
            raise ValueError("habitat has the wrong length")
        for name in ("xy", "range_m", "altitude_m", "look_deg"):       # differences of unsigned or short integers wrap around
            value = np.array(getattr(self, name), float)
            if not np.isfinite(value).all():
                raise ValueError(f"{name} contains NaN or infinity")
            object.__setattr__(self, name, value)
        if self.xy.shape != (n, 2):
            raise ValueError(f"xy has shape {self.xy.shape}, expected ({n}, 2)")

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


def _check_second_look(v: Views, a: int, b: int):
    if v.block[a] != v.block[b] or v.line[a] == v.line[b]:
        raise ValueError(f"row {b} is not a second look at the place of row {a}: "
                         "same block and another line are needed")


def candidates(v: Views, a: int, b: int, policy: str, far_m=400.0, tol_range_m=5.0, tol_altitude_m=1.0, tol_look_deg=15.0):
    """Rows that may replace b, the true second look at the place of a. An empty result is returned, never relaxed."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; choose from {POLICIES}")
    _check_second_look(v, a, b)
    if policy == "same_view":
        return np.array([a])
    if policy == "second_pass":
        return np.array([b])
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
    """Record every pair that enters the loss, then compare the record with the policy that was promised.

    add(a, b, partner): a and b see one place from two lines, partner is the view that was used in place of b.
    Every partner is looked up again among candidates(a, b), with the distance and tolerances given here.
    They must be those used for drawing.
    """
    views: Views
    policy: str
    far_m: float = 400.0
    tolerances: dict = field(default_factory=dict)      # tol_range_m, tol_altitude_m, tol_look_deg; defaults of candidates()
    seen: list = field(default_factory=list)            # (a, partner)
    second: list = field(default_factory=list)          # b

    def add(self, a, b, partner):
        self.seen.append((int(a), int(partner)))
        self.second.append(int(b))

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
        """Raise AssertionError unless every recorded pair was allowed by the policy."""
        s = self.summary()
        want = {"same_view": dict(same_line=1.0, same_block=1.0), "second_pass": dict(same_line=0.0, same_block=1.0),
                "wrong_place": dict(same_line=0.0, far=1.0),
                "same_habitat": dict(same_line=0.0, far=1.0, same_habitat=1.0),
                "same_habitat_matched": dict(same_line=0.0, far=1.0, same_habitat=1.0)}[self.policy]
        bad = {k: (s.get(k), x) for k, x in want.items() if s.get(k) != x}
        if bad:
            raise AssertionError(f"policy {self.policy!r} was promised, but the drawn pairs differ (found, expected): {bad}")
        wrong = [(a, b, p) for (a, p), b in zip(self.seen, self.second)
                 if p not in candidates(self.views, a, b, self.policy, far_m=self.far_m, **self.tolerances)]
        if wrong:
            raise AssertionError(f"policy {self.policy!r} was promised, but {len(wrong)} of {len(self.seen)} partners are not "
                                 f"allowed by it; first (a, b, partner): {wrong[0]}")
        return s
