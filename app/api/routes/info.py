from typing import Annotated

from fastapi import APIRouter, Depends, Response
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.dependencies import get_db_session, get_inference_manager, get_settings
from app.core.config import Settings
from app.ml.catalog import DEFAULT_MODEL_NAME, DEFAULT_SAE_REPO
from app.schemas.info import HealthResponse, InfoResponse
from app.services.inference import InferenceManager

router = APIRouter(tags=["Service"])


@router.get("/info")
def info(
    settings: Annotated[Settings, Depends(get_settings)],
) -> InfoResponse:
    return InfoResponse(
        name=settings.app_name,
        version=settings.app_version,
        description="LLM behavior control using SAE steering",
        model_name=DEFAULT_MODEL_NAME,
        sae_name=DEFAULT_SAE_REPO,
    )


@router.get("/health", responses={503: {"model": HealthResponse}})
def health(
    response: Response,
    manager: Annotated[InferenceManager, Depends(get_inference_manager)],
    session: Annotated[Session, Depends(get_db_session)],
) -> HealthResponse:
    engine_ready = manager.is_ready()

    try:
        session.execute(text("SELECT 1"))
        database_ready = True
    except SQLAlchemyError:
        database_ready = False

    ready = engine_ready and database_ready
    if not ready:
        response.status_code = 503

    return HealthResponse(
        status="ok" if ready else "unavailable",
        engine_ready=engine_ready,
        database_ready=database_ready,
    )
