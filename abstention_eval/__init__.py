"""Offline evaluation of confidence and abstention on labeled predictions."""
from .metrics import Prediction, load_predictions, evaluate

__version__ = "0.1.0"
__all__ = ["Prediction", "load_predictions", "evaluate"]
