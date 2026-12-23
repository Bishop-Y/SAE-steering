"""ML-модуль №1: steering-движок, каталог и загрузка S3AE."""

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
    "SteeringEngineError",
    "UnknownFeatureError",
    "UnsupportedModelError",
    "get_feature",
    "get_model",
    "is_feature_compatible",
    "list_features",
    "load_s3ae_checkpoints",
    "select_device",
]
