"""Тесты расчёта метрик (EXP-02) без загрузки классификатора."""

from __future__ import annotations

import pytest

from app.contracts import ExperimentItem, GenerationRequest, GenerationResult
from app.ml.metrics import Sentiment, SentimentClassifier, calculate_metrics


def make_item(
    text: str, sentiment: Sentiment | None, tokens: int, elapsed_ms: float
) -> ExperimentItem:
    return ExperimentItem(
        request=GenerationRequest(prompt="Тест"),
        result=GenerationResult(
            generated_text=text, input_tokens=2, generated_tokens=tokens,
            inference_time_ms=elapsed_ms, steering_applied=False,
        ),
        sentiment=sentiment,
    )


def test_configuration_metrics() -> None:
    metrics = calculate_metrics([
        make_item("Отлично!", "positive", 8, 1000),
        make_item("Нормально.", "neutral", 4, 500),
        make_item("  ", "empty", 0, 500),
    ])
    assert metrics.total_generations == 3
    assert metrics.positive_rate == pytest.approx(1 / 3)
    assert metrics.empty_response_rate == pytest.approx(1 / 3)
    assert metrics.mean_generated_tokens == 4
    assert metrics.mean_inference_time_ms == pytest.approx(2000 / 3)
    assert metrics.tokens_per_second == 6


def test_no_inference_time() -> None:
    metrics = calculate_metrics([make_item("Ответ", None, 2, 0)])
    assert metrics.tokens_per_second is None
    assert metrics.positive_rate is None
    assert metrics.empty_response_rate == 0


def test_empty_group() -> None:
    metrics = calculate_metrics([])
    assert metrics.total_generations == 0
    assert metrics.mean_generated_tokens == 0
    assert metrics.mean_inference_time_ms == 0
    assert metrics.positive_rate is None
    assert metrics.empty_response_rate is None


def test_empty_text_does_not_load_classifier() -> None:
    classifier = SentimentClassifier()
    assert classifier.predict(" \n") == ("empty", None)


@pytest.mark.parametrize("nested", [False, True])
def test_sentiment_predictions(nested: bool) -> None:
    classifier = SentimentClassifier()

    def predict(text: str, **kwargs: object) -> list:
        assert text == "Ответ"
        assert kwargs == {"top_k": None, "truncation": True, "max_length": 512}
        predictions = [
            {"label": "positive", "score": 0.3},
            {"label": "neutral", "score": 0.6},
            {"label": "negative", "score": 0.1},
        ]
        return [predictions] if nested else predictions

    classifier._classifier = predict
    assert classifier.predict("Ответ") == ("neutral", 0.3)
