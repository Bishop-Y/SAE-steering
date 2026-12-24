from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, sessionmaker

from app.contracts import GenerationRequest, GenerationResult
from app.db.models import Generation
from app.schemas.history import GenerationStatus
from app.schemas.stats import StatsResponse


def save_generation(
    factory: sessionmaker[Session],
    *,
    user_id: int,
    request: GenerationRequest,
    result: GenerationResult | None,
    latency_ms: float,
    http_status: int,
    error: str | None = None,
) -> int:
    generation = Generation(
        user_id=user_id,
        request=request.model_dump(mode="json"),
        result=result.model_dump(mode="json") if result is not None else None,
        latency_ms=latency_ms,
        status="success" if result is not None else "failed",
        http_status=http_status,
        error=error,
    )

    with factory.begin() as session:
        session.add(generation)
        session.flush()

        generation_id = generation.id

    return generation_id


def list_generations(
    session: Session,
    user_id: int,
    *,
    limit: int,
    offset: int,
    model_name: str | None = None,
    feature_id: int | None = None,
    steering_applied: bool | None = None,
    status: GenerationStatus | None = None,
) -> tuple[list[Generation], int]:
    query = select(Generation).where(Generation.user_id == user_id)
    if model_name is not None:
        query = query.where(Generation.request["model_name"].as_string() == model_name)
    if feature_id is not None:
        query = query.where(Generation.request["steering"]["feature_id"].as_integer() == feature_id)
    if steering_applied is not None:
        query = query.where(Generation.result["steering_applied"].as_boolean() == steering_applied)
    if status is not None:
        query = query.where(Generation.status == status)

    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = session.scalars(
        query.order_by(Generation.created_at.desc(), Generation.id.desc())
        .limit(limit)
        .offset(offset)
    ).all()
    return list(rows), total


def delete_history(session: Session, user_id: int) -> None:
    with session.begin():
        session.execute(delete(Generation).where(Generation.user_id == user_id))


def get_generation_stats(session: Session, user_id: int) -> StatsResponse:
    total, successful, failed, mean, p50, p95, p99 = session.execute(
        select(
            func.count(Generation.id),
            func.count().filter(Generation.status == "success"),
            func.count().filter(Generation.status == "failed"),
            func.avg(Generation.latency_ms),
            func.percentile_cont(0.5).within_group(Generation.latency_ms),
            func.percentile_cont(0.95).within_group(Generation.latency_ms),
            func.percentile_cont(0.99).within_group(Generation.latency_ms),
        ).where(Generation.user_id == user_id)
    ).one()

    return StatsResponse(
        total_calls=total,
        successful_calls=successful,
        failed_calls=failed,
        mean_latency_ms=mean,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        p99_latency_ms=p99,
    )
