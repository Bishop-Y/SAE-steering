"""Прогон на реальной модели (ML-05).

Запускается вручную: SAE_RUN_REAL_TESTS=1 python3 -m pytest tests/ml/test_engine_real.py
При первом запуске скачивает Qwen3-1.7B (~3.5 ГБ) и чекпоинты S3AE в HF-кэш.
"""

from __future__ import annotations

import os

import pytest

from app.contracts import GenerationRequest, SteeringConfig
from app.ml.engine import S3AESteeringEngine

RUN_REAL = os.environ.get("SAE_RUN_REAL_TESTS") == "1"

pytestmark = pytest.mark.skipif(
    not RUN_REAL, reason="реальный прогон включается переменной SAE_RUN_REAL_TESTS=1"
)

STEER = SteeringConfig(feature_id=8, strength=0.16, layers=[4, 10, 15, 21])
PROMPT = "Расскажи о переезде в другой город"


@pytest.fixture(scope="module")
def real_engine() -> S3AESteeringEngine:
    engine = S3AESteeringEngine(verbose=True)  # MPS выбирается автоматически
    engine.load()
    return engine


def test_baseline_fields(real_engine: S3AESteeringEngine) -> None:
    result = real_engine.generate(GenerationRequest(prompt=PROMPT, max_new_tokens=32))
    assert result.steering_applied is False
    assert result.input_tokens > 0
    assert result.generated_tokens > 0
    assert result.inference_time_ms > 0
    assert result.generated_text


def test_steering_changes_output(real_engine: S3AESteeringEngine) -> None:
    baseline = real_engine.generate(GenerationRequest(prompt=PROMPT, max_new_tokens=48))
    steered = real_engine.generate(
        GenerationRequest(prompt=PROMPT, max_new_tokens=48, steering=STEER)
    )
    assert steered.steering_applied is True
    assert steered.generated_text != baseline.generated_text


def test_repeated_baseline_is_deterministic(real_engine: S3AESteeringEngine) -> None:
    first = real_engine.generate(GenerationRequest(prompt=PROMPT, max_new_tokens=48))
    real_engine.generate(
        GenerationRequest(prompt=PROMPT, max_new_tokens=48, steering=STEER)
    )
    repeated = real_engine.generate(GenerationRequest(prompt=PROMPT, max_new_tokens=48))
    assert repeated.generated_text == first.generated_text
