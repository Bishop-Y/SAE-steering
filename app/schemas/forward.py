from pydantic import Field

from app.contracts import GenerationResult


class ForwardResponse(GenerationResult):
    generation_id: int
    latency_ms: float = Field(ge=0)
