from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.contracts import GenerationRequest, GenerationResult

GenerationStatus = Literal["success", "failed"]


class HistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    request: GenerationRequest
    result: GenerationResult | None
    status: GenerationStatus
    http_status: int
    error: str | None
    latency_ms: float
    created_at: datetime


class HistoryPage(BaseModel):
    items: list[HistoryItem]
    total: int
    limit: int
    offset: int
