from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user, get_db_session
from app.db.repositories.generations import get_generation_stats
from app.schemas.auth import UserResponse
from app.schemas.stats import StatsResponse

router = APIRouter(tags=["Statistics"])


@router.get("/stats")
def stats(
    user: Annotated[UserResponse, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> StatsResponse:
    return get_generation_stats(session, user.id)
