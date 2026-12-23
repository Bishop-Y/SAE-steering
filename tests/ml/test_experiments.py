"""Тесты ExperimentRunner (EXP-01, EXP-03) без загрузки весов."""

from __future__ import annotations

import pytest

from app.contracts import (
    ExperimentRequest,
    GenerationRequest,
    GenerationResult,
    SteeringConfig,
)
from app.ml.exceptions import (
    InvalidSteeringError,
    UnknownFeatureError,
    UnsupportedModelError,
)
from app.ml.experiments import SAEExperimentRunner
from app.ml.metrics import Sentiment

STEER = SteeringConfig(feature_id=8, strength=0.16, layers=[4, 10, 15, 21])
ZERO = SteeringConfig(feature_id=8, strength=0.0, layers=[4])


class FakeGenerator:
    def __init__(self) -> None:
        self.calls: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.calls.append(request)
        applied = request.steering is not None and request.steering.strength != 0
        return GenerationResult(
            generated_text="Отлично!" if applied else "Нормально.",
            input_tokens=2, generated_tokens=4, inference_time_ms=1000,
            steering_applied=applied,
        )


def predict(text: str) -> tuple[Sentiment, float | None]:
    return ("positive", 0.9) if text == "Отлично!" else ("neutral", 0.2)


def test_experiment_compares_every_prompt_and_configuration() -> None:
    generator = FakeGenerator()
    runner = SAEExperimentRunner(generator, predict)
    request = ExperimentRequest(
        prompts=["Первый", "Второй"], configurations=[STEER, ZERO],
        max_new_tokens=8, seed=7,
    )
    result = runner.run(request)
    assert len(result.items) == len(generator.calls) == 6
    assert [row.steering for row in result.summary] == [None, STEER, ZERO]
    assert [row.metrics.positive_rate for row in result.summary] == [0, 1, 0]
    assert all(row.metrics.total_generations == 2 for row in result.summary)
    assert [item.request for item in result.items] == generator.calls
    assert [call.prompt for call in generator.calls] == request.prompts * 3
    assert all(call.max_new_tokens == 8 and call.seed == 7 for call in generator.calls)
    assert all(call.temperature == 0 for call in generator.calls)
    assert result.items[2].positive_score == 0.9
    assert not result.items[4].result.steering_applied
    assert result.items[4].request.steering == ZERO


def test_experiment_without_baseline() -> None:
    generator = FakeGenerator()
    result = SAEExperimentRunner(generator, predict).run(
        ExperimentRequest(
            prompts=["Промпт"], configurations=[STEER], include_baseline=False
        )
    )
    assert len(result.items) == len(generator.calls) == len(result.summary) == 1
    assert result.summary[0].steering == STEER


@pytest.mark.parametrize(
    ("config", "error"),
    [
        (SteeringConfig(feature_id=99, strength=0.16, layers=[4]), UnknownFeatureError),
        (SteeringConfig(feature_id=8, strength=1.1, layers=[4]), InvalidSteeringError),
        (
            SteeringConfig(feature_id=8, strength=0.16, layers=[99]),
            InvalidSteeringError,
        ),
    ],
)
def test_invalid_configuration_prevents_all_generation(
    config: SteeringConfig, error: type[Exception]
) -> None:
    generator = FakeGenerator()
    with pytest.raises(error):
        SAEExperimentRunner(generator, predict).run(
            ExperimentRequest(prompts=["Промпт"], configurations=[STEER, config])
        )
    assert not generator.calls


def test_unsupported_model_prevents_generation() -> None:
    generator = FakeGenerator()
    with pytest.raises(UnsupportedModelError):
        SAEExperimentRunner(generator, predict).run(
            ExperimentRequest(
                model_name="gpt2", prompts=["Промпт"], configurations=[STEER]
            )
        )
    assert not generator.calls


def test_empty_response() -> None:
    class EmptyGenerator:
        def generate(self, request: GenerationRequest) -> GenerationResult:
            return GenerationResult(
                generated_text=" ", input_tokens=2, generated_tokens=1,
                inference_time_ms=100, steering_applied=True,
            )

    result = SAEExperimentRunner(EmptyGenerator()).run(
        ExperimentRequest(
            prompts=["Промпт"], configurations=[STEER], include_baseline=False
        )
    )
    assert result.items[0].sentiment == "empty"
    assert result.items[0].positive_score is None
    assert result.summary[0].metrics.positive_rate == 0
    assert result.summary[0].metrics.empty_response_rate == 1
