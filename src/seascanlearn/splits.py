"""Held-out areas and label budgets."""
import numpy as np


class LeakageError(AssertionError):
    pass


def check_separation(train_xy, test_xy, min_distance_m: float) -> float:
    """Smallest distance between training and test ground; raises if it is below the promised distance."""
    train_xy, test_xy = (np.unique(np.asarray(q, float), axis=0) for q in (train_xy, test_xy))
    if not len(train_xy) or not len(test_xy):
        raise ValueError("empty split")
    if train_xy.shape[1:] != (2,) or test_xy.shape[1:] != (2,):
        raise ValueError(f"positions must be (n, 2), got {train_xy.shape} and {test_xy.shape}")
    if not (np.isfinite(train_xy).all() and np.isfinite(test_xy).all() and np.isfinite(min_distance_m)):
        raise ValueError("positions and distance must be finite, otherwise an overlap goes unnoticed")
    if min_distance_m < 0:
        raise ValueError("a negative distance allows every overlap")
    best = min(float(np.hypot(*(train_xy[:, None] - part[None]).transpose(2, 0, 1)).min())
               for part in np.array_split(test_xy, max(1, len(test_xy) // 500)))
    if best < min_distance_m:
        raise LeakageError(f"training ground comes within {best:.1f} m of the test ground (promised {min_distance_m} m)")
    return best


def draw_budget(cell_id, block_id, total: int, blocks: int, seed: int) -> np.ndarray:
    """Exactly `total` labelled cells, spread evenly over `blocks` spatial blocks, without looking at the class.

    Cells are ordered by id first, so two models that keep the same cells also get the same labels.
    Blocks that are too small are not used. Raises when the promised number cannot be reached.
    """
    if total < 1 or blocks < 1 or total % blocks:
        raise ValueError("total must be a positive multiple of blocks")
    each, rng = total // blocks, np.random.default_rng(seed)
    cell_id, block_id = np.asarray(cell_id), np.asarray(block_id)
    if cell_id.ndim != 1 or cell_id.shape != block_id.shape:
        raise ValueError(f"each cell needs one id and one block, got shapes {cell_id.shape} and {block_id.shape}")
    if len(np.unique(cell_id)) != len(cell_id):
        raise ValueError("cell ids repeat, so labels would be counted twice")
    ids, n = np.unique(block_id, return_counts=True)
    ids = ids[n >= each]
    if len(ids) < blocks:
        raise ValueError(f"only {len(ids)} blocks hold {each} cells, {blocks} needed")
    order = np.argsort(cell_id)
    out = [rng.choice(order[block_id[order] == b], each, replace=False) for b in rng.choice(ids, blocks, replace=False)]
    return np.concatenate(out)
