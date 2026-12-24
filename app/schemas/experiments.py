from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.contracts import ConfigurationResult, ExperimentRequest, ExperimentResult

ExperimentStatus = Literal["pending", "running", "completed", "failed"]


class ExperimentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    request: ExperimentRequest
    status: ExperimentStatus
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class ExperimentResponse(ExperimentSummary):
    result: ExperimentResult | None


class ExperimentPage(BaseModel):
    items: list[ExperimentSummary]
    total: int
    limit: int
    offset: int


class ExperimentMetricsResponse(BaseModel):
    id: int
    status: ExperimentStatus
    summary: list[ConfigurationResult] | None
