import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.api.dependencies import (
    get_current_user,
    get_inference_manager,
    get_session_factory,
)
from app.contracts import GenerationRequest
from app.schemas.auth import UserResponse
from app.schemas.forward import ForwardResponse
from app.services.generation import GenerationFailure, generate_and_save
from app.services.inference import InferenceManager

router = APIRouter(tags=["Generation"])
logger = logging.getLogger(__name__)


@router.post("/forward")
def forward(
    request: GenerationRequest,
    user: Annotated[UserResponse, Depends(get_current_user)],
    manager: Annotated[InferenceManager, Depends(get_inference_manager)],
    factory: Annotated[sessionmaker[Session], Depends(get_session_factory)],
) -> ForwardResponse:
    try:
        return generate_and_save(request, manager, factory, user.id)

    except GenerationFailure as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.detail,
        ) from exc

    except SQLAlchemyError as exc:
        logger.exception("Could not save generation history")
        raise HTTPException(
            status_code=503,
            detail="Generation history unavailable",
        ) from exc
