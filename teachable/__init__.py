"""teachable: teach a robot new objects from a few images, with a calibrated "I don't know"."""
from .calibrate import calibrate, taught_scores
from .memory import ObjectMemory, conformal_lower, object_scores, shipped_threshold

__all__ = ["ObjectMemory", "calibrate", "taught_scores", "conformal_lower", "object_scores", "shipped_threshold"]
__version__ = "2.0.0"
