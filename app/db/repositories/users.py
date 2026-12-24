from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import User


def create_user(
    factory: sessionmaker[Session], username: str, password_hash: str
) -> User:
    user = User(username=username, password_hash=password_hash)
    with factory.begin() as session:
        session.add(user)
        session.flush()
    return user


def get_user_by_username(factory: sessionmaker[Session], username: str) -> User | None:
    with factory() as session:
        return session.scalar(select(User).where(User.username == username))


def get_user_by_id(factory: sessionmaker[Session], user_id: int) -> User | None:
    with factory() as session:
        return session.get(User, user_id)
