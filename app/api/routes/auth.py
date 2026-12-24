from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session, sessionmaker

from app.api.dependencies import get_session_factory, get_settings
from app.core.config import Settings
from app.schemas.auth import RegisterRequest, TokenResponse, UserResponse
from app.services.auth import InvalidCredentials, UsernameTaken, authenticate, register_user

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(
    request: RegisterRequest,
    factory: Annotated[sessionmaker[Session], Depends(get_session_factory)],
) -> UserResponse:
    try:
        return register_user(request, factory)
    except UsernameTaken as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/token")
def token(
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
    factory: Annotated[sessionmaker[Session], Depends(get_session_factory)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> TokenResponse:
    try:
        return authenticate(form.username, form.password, factory, settings)
    except InvalidCredentials as exc:
        raise HTTPException(
            status_code=401,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
