import logging
from time import perf_counter

from sqlalchemy.orm import Session, sessionmaker

from app.contracts import GenerationRequest
from app.db.repositories.generations import save_generation
from app.ml import (
    EngineNotReadyError,
    InvalidSteeringError,
    UnknownFeatureError,
    UnsupportedModelError,
)
from app.schemas.forward import ForwardResponse
from app.services.inference import InferenceManager

logger = logging.getLogger(__name__)


class GenerationFailure(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def generate_and_save(
    request: GenerationRequest,
    manager: InferenceManager,
    factory: sessionmaker[Session],
    user_id: int,
) -> ForwardResponse:
    started = perf_counter()

    try:
        result = manager.generate(request)

    except Exception as exc:
        latency_ms = (perf_counter() - started) * 1000

        if isinstance(exc, EngineNotReadyError):
            status_code = 503
            detail = str(exc)
        elif isinstance(
            exc,
            (InvalidSteeringError, UnknownFeatureError, UnsupportedModelError),
        ):
            status_code = 422
            detail = str(exc)
        else:
            logger.exception("Generation failed")
            status_code = 500
            detail = "Generation failed"

        save_generation(
            factory,
            user_id=user_id,
            request=request,
            result=None,
            latency_ms=latency_ms,
            http_status=status_code,
            error=detail,
        )

        raise GenerationFailure(status_code, detail) from exc

    latency_ms = (perf_counter() - started) * 1000

    generation_id = save_generation(
        factory,
        user_id=user_id,
        request=request,
        result=result,
        latency_ms=latency_ms,
        http_status=200,
    )

    return ForwardResponse(
        **result.model_dump(),
        generation_id=generation_id,
        latency_ms=latency_ms,
    )
