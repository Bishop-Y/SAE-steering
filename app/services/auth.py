from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.security import create_access_token, hash_password, verify_password
from app.db.repositories.users import create_user, get_user_by_username
from app.schemas.auth import RegisterRequest, TokenResponse, UserResponse


class UsernameTaken(Exception):
    pass


class InvalidCredentials(Exception):
    pass


def register_user(request: RegisterRequest, factory: sessionmaker[Session]) -> UserResponse:
    password_hash = hash_password(request.password.get_secret_value())
    try:
        user = create_user(factory, request.username, password_hash)
    except IntegrityError as exc:
        raise UsernameTaken("Username already exists") from exc
    return UserResponse.model_validate(user)


def authenticate(
    username: str, password: str, factory: sessionmaker[Session], settings: Settings
) -> TokenResponse:
    user = get_user_by_username(factory, username)
    if user is None or not verify_password(password, user.password_hash):
        raise InvalidCredentials("Incorrect username or password")

    return TokenResponse(access_token=create_access_token(user.id, settings))
