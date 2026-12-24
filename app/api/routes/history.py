from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user, get_db_session
from app.db.repositories.generations import delete_history, list_generations
from app.schemas.auth import UserResponse
from app.schemas.history import GenerationStatus, HistoryItem, HistoryPage

router = APIRouter(tags=["History"])


@router.get("/history")
def history(
    user: Annotated[UserResponse, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    model_name: str | None = None,
    feature_id: Annotated[int | None, Query(ge=0)] = None,
    steering_applied: bool | None = None,
    status: GenerationStatus | None = None,
) -> HistoryPage:
    rows, total = list_generations(
        session,
        user.id,
        limit=limit,
        offset=offset,
        model_name=model_name,
        feature_id=feature_id,
        steering_applied=steering_applied,
        status=status,
    )
    return HistoryPage(
        items=[HistoryItem.model_validate(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.delete("/history", status_code=204)
def clear_history(
    user: Annotated[UserResponse, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> Response:
    delete_history(session, user.id)
    return Response(status_code=204)
