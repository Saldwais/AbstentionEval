"""Offline evaluation of confidence and abstention on labeled predictions."""
from .metrics import Prediction, load_predictions, evaluate, evaluate_split

__version__ = "0.2.0"
__all__ = ["Prediction", "load_predictions", "evaluate", "evaluate_split"]
