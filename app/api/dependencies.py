from collections.abc import Iterator
from typing import Annotated, cast

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.security import decode_access_token
from app.db.repositories.users import get_user_by_id
from app.schemas.auth import UserResponse
from app.services.experiments import ExperimentManager
from app.services.inference import InferenceManager


def get_settings(request: Request) -> Settings:
    return cast(Settings, request.app.state.settings)


def get_inference_manager(request: Request) -> InferenceManager:
    return cast(InferenceManager, request.app.state.inference_manager)


def get_session_factory(request: Request) -> sessionmaker[Session]:
    return cast(
        sessionmaker[Session],
        request.app.state.session_factory,
    )


def get_db_session(
    factory: Annotated[
        sessionmaker[Session],
        Depends(get_session_factory),
    ],
) -> Iterator[Session]:
    with factory() as session:
        yield session


oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")


def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    settings: Annotated[Settings, Depends(get_settings)],
    factory: Annotated[sessionmaker[Session], Depends(get_session_factory)],
) -> UserResponse:
    try:
        user_id = decode_access_token(token, settings)
    except (jwt.InvalidTokenError, ValueError) as exc:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    try:
        user = get_user_by_id(factory, user_id)
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc

    if user is None:
        raise HTTPException(
            status_code=401,
            detail="User not found",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return UserResponse.model_validate(user)


def get_experiment_manager(request: Request) -> ExperimentManager:
    return cast(ExperimentManager, request.app.state.experiment_manager)
