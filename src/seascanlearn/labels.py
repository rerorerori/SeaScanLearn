"""Raw habitat codes to training classes. The mapping travels with the result."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClassMap:
    name: str
    classes: tuple                 # names, in index order
    from_raw: dict                 # raw code -> class name, or None for "left out"

    def __post_init__(self):
        unknown = {c for c in self.from_raw.values() if c is not None} - set(self.classes)
        if unknown:
            raise ValueError(f"mapped to classes that do not exist: {sorted(unknown)}")
        if len(set(self.classes)) != len(self.classes):
            raise ValueError("class names repeat")

    def apply(self, raw) -> np.ndarray:
        raw = np.asarray(raw)
        missing = [c for c in np.unique(raw).tolist() if c not in self.from_raw]
        if missing:
            raise KeyError(f"raw codes without a rule: {missing}")
        out = np.full(raw.shape, -1, int)
        for code, c in self.from_raw.items():
            if c is not None:
                out[raw == code] = self.classes.index(c)
        return out
