"""Ошибки движка. Backend маппит их на HTTP-статусы (503/400/422)."""

from __future__ import annotations


class SteeringEngineError(Exception):
    """Базовая ошибка steering-движка."""


class EngineNotReadyError(SteeringEngineError):
    """Движок используется до завершения load() либо загрузка не удалась."""


class UnsupportedModelError(SteeringEngineError):
    """Запрошенная модель не поддерживается движком."""


class UnknownFeatureError(SteeringEngineError):
    """feature_id вне диапазона supervised-юнитов загруженных S3AE."""


class InvalidSteeringError(SteeringEngineError):
    """Недопустимые параметры интервенции: сила или слои."""
