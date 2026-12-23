"""Steering-движок, каталог S3AE и эксперименты."""

from app.ml.catalog import (
    DEFAULT_MODEL_NAME,
    DEFAULT_STRENGTH,
    SUPPORTED_MODELS,
    FeatureInfo,
    ModelInfo,
    get_feature,
    get_model,
    is_feature_compatible,
    list_features,
)
from app.ml.engine import S3AESteeringEngine, select_device
from app.ml.exceptions import (
    EngineNotReadyError,
    InvalidSteeringError,
    SteeringEngineError,
    UnknownFeatureError,
    UnsupportedModelError,
)
from app.ml.experiments import SAEExperimentRunner
from app.ml.metrics import SentimentClassifier, calculate_metrics
from app.ml.s3ae import S3AE, load_s3ae_checkpoints

__all__ = [
    "DEFAULT_MODEL_NAME",
    "DEFAULT_STRENGTH",
    "S3AE",
    "SUPPORTED_MODELS",
    "EngineNotReadyError",
    "FeatureInfo",
    "InvalidSteeringError",
    "ModelInfo",
    "S3AESteeringEngine",
    "SAEExperimentRunner",
    "SentimentClassifier",
    "SteeringEngineError",
    "UnknownFeatureError",
    "UnsupportedModelError",
    "calculate_metrics",
    "get_feature",
    "get_model",
    "is_feature_compatible",
    "list_features",
    "load_s3ae_checkpoints",
    "select_device",
]
