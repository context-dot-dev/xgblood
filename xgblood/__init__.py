"""CPU inference for saved XGBoost tree models."""

from .inference import Predictor, load_model, prepare

__all__ = ["Predictor", "load_model", "prepare"]
