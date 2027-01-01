"""Experiment record and caches that refuse to serve the wrong experiment."""
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

REQUIRED = ("pair_identity", "spatial_leakage", "label_budget", "class_map", "cache_integrity")


class CacheError(RuntimeError):
    pass


def file_digest(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


@dataclass
class Experiment:
    name: str
    pair_policy: str
    data: dict                     # file name -> sha256
    settings: dict                 # everything that changes the result: steps, seed, budget, classes, code digest ...
    checks: dict = field(default_factory=dict)     # check name -> what was measured

    def key(self) -> str:
        body = dict(name=self.name, pair_policy=self.pair_policy, data=self.data, settings=self.settings)
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def write(self, path):
        """Refuses to write a record whose checks were not all run."""
        missing = [c for c in REQUIRED if c not in self.checks]
        if missing:
            raise AssertionError(f"checks not run: {missing}")
        Path(path).write_text(json.dumps(asdict(self) | dict(key=self.key()), indent=1), encoding="utf8")


def save_cached(path, experiment: Experiment, **arrays):
    np.savez(path, _key=np.array(experiment.key()), **arrays)


def load_cached(path, experiment: Experiment) -> dict:
    with np.load(path) as z:
        if "_key" not in z.files or str(z["_key"]) != experiment.key():
            raise CacheError(f"{path} belongs to a different experiment")
        return {k: z[k] for k in z.files if k != "_key"}
