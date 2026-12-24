"""Серия генераций и сравнение конфигураций с baseline (EXP-01, EXP-03)."""

from __future__ import annotations

from collections.abc import Callable

from app.contracts import (
    ConfigurationResult,
    ExperimentItem,
    ExperimentRequest,
    ExperimentResult,
    GenerationRequest,
    Generator,
    SteeringConfig,
)
from app.ml.catalog import get_feature, get_model
from app.ml.engine import MAX_ABS_STRENGTH
from app.ml.exceptions import InvalidSteeringError
from app.ml.metrics import Sentiment, SentimentClassifier, calculate_metrics


def validate_steering(model_name: str, steering: SteeringConfig) -> None:
    """Проверяет параметры по каталогу до начала генерации."""
    model = get_model(model_name)
    feature = get_feature(steering.feature_id)
    if abs(steering.strength) > MAX_ABS_STRENGTH:
        raise InvalidSteeringError(
            f"|strength| не должна превышать {MAX_ABS_STRENGTH}"
        )
    allowed_layers = set(model.steering_layers) & set(feature.layers)
    if not set(steering.layers).issubset(allowed_layers):
        raise InvalidSteeringError(f"Недопустимые слои: {steering.layers}")


class SAEExperimentRunner:
    """Реализует ExperimentRunner поверх переданного Generator.

    Не загружает LLM и не управляет конкурентными запросами. Для тестов
    predict можно заменить функцией, возвращающей (sentiment, positive_score).
    """

    def __init__(
        self,
        generator: Generator,
        predict: Callable[[str], tuple[Sentiment, float | None]] | None = None,
    ) -> None:
        self._generator = generator
        self._predict = (
            predict if predict is not None else SentimentClassifier().predict
        )

    def run(self, request: ExperimentRequest) -> ExperimentResult:
        get_model(request.model_name)
        for configuration in request.configurations:
            validate_steering(request.model_name, configuration)

        configurations: list[SteeringConfig | None] = list(request.configurations)
        if request.include_baseline:
            configurations.insert(0, None)

        items: list[ExperimentItem] = []
        summary: list[ConfigurationResult] = []
        for steering in configurations:
            group: list[ExperimentItem] = []
            for prompt in request.prompts:
                generation_request = GenerationRequest(
                    model_name=request.model_name,
                    prompt=prompt,
                    max_new_tokens=request.max_new_tokens,
                    seed=request.seed,
                    steering=steering,
                )
                result = self._generator.generate(generation_request)
                sentiment, positive_score = self._predict(result.generated_text)
                group.append(
                    ExperimentItem(
                        request=generation_request,
                        result=result,
                        sentiment=sentiment,
                        positive_score=positive_score,
                    )
                )
            items.extend(group)
            summary.append(
                ConfigurationResult(steering=steering, metrics=calculate_metrics(group))
            )
        return ExperimentResult(items=items, summary=summary)
