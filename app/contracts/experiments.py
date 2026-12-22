"""Requests and per-configuration results for steering experiments."""

from typing import Literal

from pydantic import Field, NonNegativeInt

from .generation import (
    Contract,
    GenerationOptions,
    GenerationRequest,
    GenerationResult,
    Prompt,
    SteeringConfig,
)


class ExperimentRequest(GenerationOptions):
    prompts: list[Prompt] = Field(min_length=1)
    configurations: list[SteeringConfig] = Field(min_length=1)
    include_baseline: bool = True


class ExperimentItem(Contract):
    request: GenerationRequest
    result: GenerationResult
    positive_score: float | None = Field(default=None, ge=0, le=1)
    sentiment: Literal["positive", "neutral", "negative", "empty"] | None = None


class ExperimentMetrics(Contract):
    total_generations: NonNegativeInt
    mean_inference_time_ms: float = Field(ge=0)
    mean_generated_tokens: float = Field(ge=0)
    positive_rate: float | None = Field(default=None, ge=0, le=1)
    empty_response_rate: float | None = Field(default=None, ge=0, le=1)
    tokens_per_second: float | None = Field(default=None, ge=0)


class ConfigurationResult(Contract):
    steering: SteeringConfig | None
    metrics: ExperimentMetrics


class ExperimentResult(Contract):
    items: list[ExperimentItem]
    summary: list[ConfigurationResult]
