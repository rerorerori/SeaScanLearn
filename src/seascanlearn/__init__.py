"""Tested building blocks for learning seabed habitat from side-scan sonar."""
from .labels import ClassMap
from .masks import masked_mean
from .metrics import auroc, average_precision, confusion, macro_f1, nll
from .pairs import POLICIES, PairAudit, Views, sample_partner, second_pass_pairs
from .record import CacheError, Experiment, file_digest, load_cached, save_cached
from .splits import LeakageError, check_separation, draw_budget

__version__ = "0.0.1"
__all__ = ["POLICIES", "CacheError", "ClassMap", "Experiment", "LeakageError", "PairAudit", "Views", "auroc",
           "average_precision", "check_separation", "confusion", "draw_budget", "file_digest", "load_cached",
           "macro_f1", "masked_mean", "nll", "sample_partner", "save_cached", "second_pass_pairs"]
