from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


class Settings(BaseSettings):
    app_name: str = "SAE Steering"
    app_version: str = "0.1.0"
    device: str | None = None

    db_host: str = "127.0.0.1"
    db_port: int = 5432
    db_name: str = "sae"
    db_user: str = "sae"
    db_password: SecretStr | None = None

    jwt_secret: SecretStr | None = None
    jwt_expiration_minutes: int = Field(default=60, gt=0)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="SAE_",
        extra="ignore",
    )

    @property
    def database_url(self) -> URL:
        if self.db_password is None:
            raise ValueError("SAE_DB_PASSWORD is required")

        return URL.create(
            drivername="postgresql+psycopg",
            username=self.db_user,
            password=self.db_password.get_secret_value(),
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )
