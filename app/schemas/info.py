from typing import Literal

from pydantic import BaseModel


class InfoResponse(BaseModel):
    name: str
    version: str
    description: str
    model_name: str
    sae_name: str


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    engine_ready: bool
    database_ready: bool
