from datetime import UTC, datetime

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, sessionmaker

from app.contracts import ExperimentRequest, ExperimentResult
from app.db.models import Experiment


def create_experiment(
    factory: sessionmaker[Session], user_id: int, request: ExperimentRequest
) -> Experiment:
    row = Experiment(
        user_id=user_id,
        request=request.model_dump(mode="json"),
        status="pending",
        result=None,
        error=None,
    )
    with factory.begin() as session:
        session.add(row)
        session.flush()
    return row


def mark_running(
    factory: sessionmaker[Session], experiment_id: int
) -> ExperimentRequest | None:
    with factory.begin() as session:
        row = session.get(Experiment, experiment_id)
        if row is None or row.status != "pending":
            return None

        row.status = "running"
        row.started_at = datetime.now(UTC)
        return ExperimentRequest.model_validate(row.request)


def complete_experiment(
    factory: sessionmaker[Session], experiment_id: int, result: ExperimentResult
) -> None:
    with factory.begin() as session:
        row = session.get(Experiment, experiment_id)
        if row is not None:
            row.result = result.model_dump(mode="json")
            row.status = "completed"
            row.finished_at = datetime.now(UTC)


def fail_experiment(
    factory: sessionmaker[Session], experiment_id: int, error: str
) -> None:
    with factory.begin() as session:
        row = session.get(Experiment, experiment_id)
        if row is not None:
            row.status = "failed"
            row.error = error
            row.finished_at = datetime.now(UTC)


def fail_interrupted(factory: sessionmaker[Session]) -> None:
    with factory.begin() as session:
        session.execute(
            update(Experiment)
            .where(Experiment.status.in_(("pending", "running")))
            .values(
                status="failed",
                error="Experiment interrupted by application shutdown or restart",
                finished_at=datetime.now(UTC),
            )
        )


def get_experiment(session: Session, user_id: int, experiment_id: int) -> Experiment | None:
    return session.scalar(
        select(Experiment).where(Experiment.id == experiment_id, Experiment.user_id == user_id)
    )


def list_experiments(
    session: Session, user_id: int, limit: int, offset: int
) -> tuple[list[Experiment], int]:
    query = select(Experiment).where(Experiment.user_id == user_id)
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = session.scalars(
        query.order_by(Experiment.created_at.desc(), Experiment.id.desc()).limit(limit).offset(offset)
    ).all()
    return list(rows), total
