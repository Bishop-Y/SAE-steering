"""Оценка сентимента и агрегирование метрик (EXP-02)."""

from __future__ import annotations

from typing import Any, Literal, cast

from app.contracts import ExperimentItem, ExperimentMetrics

SENTIMENT_MODEL = "seara/rubert-tiny2-russian-sentiment"
Sentiment = Literal["positive", "neutral", "negative", "empty"]


class SentimentClassifier:
    """Классификатор из evaluation.ipynb. Веса загружаются при первой оценке."""

    def __init__(self) -> None:
        self._classifier: Any = None

    def predict(self, text: str) -> tuple[Sentiment, float | None]:
        if not text.strip():
            return "empty", None
        if self._classifier is None:
            from transformers import pipeline

            self._classifier = pipeline(
                "text-classification", model=SENTIMENT_MODEL, device=-1
            )
        predictions = self._classifier(
            text, top_k=None, truncation=True, max_length=512
        )
        if isinstance(predictions[0], list):
            predictions = predictions[0]
        scores = {p["label"]: float(p["score"]) for p in predictions}
        if set(scores) != {"positive", "neutral", "negative"}:
            raise ValueError(f"Неожиданные метки классификатора: {list(scores)}")
        label = cast(Sentiment, max(scores, key=lambda name: scores[name]))
        return label, scores["positive"]


def calculate_metrics(items: list[ExperimentItem]) -> ExperimentMetrics:
    """Метрики одной конфигурации, включая пустые ответы в знаменатель."""
    count = len(items)
    total_time = sum(item.result.inference_time_ms for item in items)
    total_tokens = sum(item.result.generated_tokens for item in items)
    scored = count > 0 and all(item.sentiment is not None for item in items)
    return ExperimentMetrics(
        total_generations=count,
        mean_inference_time_ms=total_time / count if count else 0.0,
        mean_generated_tokens=total_tokens / count if count else 0.0,
        positive_rate=(
            sum(item.sentiment == "positive" for item in items) / count
            if scored else None
        ),
        empty_response_rate=(
            sum(not item.result.generated_text.strip() for item in items) / count
            if count else None
        ),
        tokens_per_second=total_tokens * 1000 / total_time if total_time else None,
    )
