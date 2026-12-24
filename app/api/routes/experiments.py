from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user, get_db_session, get_experiment_manager
from app.contracts import ExperimentRequest
from app.db.repositories.experiments import get_experiment, list_experiments
from app.ml import InvalidSteeringError, UnknownFeatureError, UnsupportedModelError
from app.schemas.auth import UserResponse
from app.schemas.experiments import (
    ExperimentMetricsResponse,
    ExperimentPage,
    ExperimentResponse,
    ExperimentSummary,
)
from app.services.experiments import ExperimentManager

router = APIRouter(prefix="/experiments", tags=["Experiments"])


@router.post("", status_code=202)
def submit_experiment(
    request: ExperimentRequest,
    user: Annotated[UserResponse, Depends(get_current_user)],
    manager: Annotated[ExperimentManager, Depends(get_experiment_manager)],
) -> ExperimentSummary:
    try:
        return manager.submit(user.id, request)
    except (InvalidSteeringError, UnknownFeatureError, UnsupportedModelError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("")
def experiments(
    user: Annotated[UserResponse, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ExperimentPage:
    rows, total = list_experiments(session, user.id, limit, offset)
    return ExperimentPage(
        items=[ExperimentSummary.model_validate(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{experiment_id}")
def experiment(
    experiment_id: int,
    user: Annotated[UserResponse, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> ExperimentResponse:
    row = get_experiment(session, user.id, experiment_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return ExperimentResponse.model_validate(row)


@router.get("/{experiment_id}/metrics")
def experiment_metrics(
    experiment_id: int,
    user: Annotated[UserResponse, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> ExperimentMetricsResponse:
    response = experiment(experiment_id, user, session)
    return ExperimentMetricsResponse(
        id=response.id,
        status=response.status,
        summary=response.result.summary if response.result is not None else None,
    )
