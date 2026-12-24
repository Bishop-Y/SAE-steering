from pydantic import BaseModel


class StatsResponse(BaseModel):
    total_calls: int
    successful_calls: int
    failed_calls: int
    mean_latency_ms: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    p99_latency_ms: float | None
