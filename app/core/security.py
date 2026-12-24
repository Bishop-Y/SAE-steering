from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError

from app.core.config import Settings

password_hasher = PasswordHasher()
ALGORITHM = "HS256"


def hash_password(password: str) -> str:
    return password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return password_hasher.verify(password_hash, password)
    except VerificationError:
        return False


def get_jwt_secret(settings: Settings) -> str:
    if settings.jwt_secret is None or len(settings.jwt_secret.get_secret_value()) < 32:
        raise ValueError("SAE_JWT_SECRET must contain at least 32 characters")
    return settings.jwt_secret.get_secret_value()


def create_access_token(user_id: int, settings: Settings) -> str:
    now = datetime.now(UTC)
    return jwt.encode(
        {
            "sub": str(user_id),
            "iat": now,
            "exp": now + timedelta(minutes=settings.jwt_expiration_minutes),
        },
        get_jwt_secret(settings),
        algorithm=ALGORITHM,
    )


def decode_access_token(token: str, settings: Settings) -> int:
    payload = jwt.decode(
        token,
        get_jwt_secret(settings),
        algorithms=[ALGORITHM],
        options={"require": ["sub", "iat", "exp"]},
    )
    subject = payload["sub"]
    if not isinstance(subject, str) or not subject.isascii() or not subject.isdecimal():
        raise jwt.InvalidTokenError("Invalid user ID")

    user_id = int(subject)
    if not 0 < user_id <= 2_147_483_647:
        raise jwt.InvalidTokenError("Invalid user ID")
    return user_id
