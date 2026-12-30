"""Measure how fast a Mixture-of-Experts model that does not fit into RAM can possibly run."""
from .cache import RULES, Predictor, curve, one_hot, perfect
from .forage import Forager
from .speed import Model, ceiling

__version__ = "0.1.0"
__all__ = ["RULES", "Predictor", "curve", "one_hot", "perfect", "Forager", "Model", "ceiling", "__version__"]
