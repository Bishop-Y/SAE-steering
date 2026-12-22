"""Shared generation types, independent of the inference runtime."""

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, model_validator

Prompt = Annotated[str, Field(pattern=r"\S")]
DEFAULT_MODEL = "Qwen/Qwen3-1.7B"


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class SteeringConfig(Contract):
    feature_id: NonNegativeInt
    strength: float
    layers: list[NonNegativeInt] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_layers(self) -> Self:
        if len(set(self.layers)) != len(self.layers):
            raise ValueError("Each layer must occur only once")
        return self


class GenerationOptions(Contract):
    model_name: str = Field(default=DEFAULT_MODEL, pattern=r"\S")
    max_new_tokens: int = Field(default=192, ge=1, le=512)
    seed: int = 42


class GenerationRequest(GenerationOptions):
    prompt: Prompt
    temperature: float = Field(default=0.0, ge=0, description="Zero selects greedy decoding")
    steering: SteeringConfig | None = None


class GenerationResult(Contract):
    generated_text: str
    input_tokens: NonNegativeInt
    generated_tokens: NonNegativeInt
    inference_time_ms: float = Field(ge=0)
    steering_applied: bool
