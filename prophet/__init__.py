"""
Prophet: Neural Expert Prediction for Mixture-of-Experts Inference
"""

from .model import ProphetPredictor, ProphetTrainer
from .configs import MODEL_CONFIGS, get_model_config

__version__ = "1.0.0"
__all__ = ["ProphetPredictor", "ProphetTrainer", "MODEL_CONFIGS", "get_model_config"]
