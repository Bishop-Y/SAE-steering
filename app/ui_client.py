from typing import Any

import httpx
from pydantic import TypeAdapter

from app.contracts import ExperimentRequest, GenerationRequest
from app.schemas.auth import TokenResponse, UserResponse
from app.schemas.catalog import FeatureResponse, ModelResponse
from app.schemas.experiments import ExperimentPage, ExperimentResponse, ExperimentSummary
from app.schemas.forward import ForwardResponse
from app.schemas.history import HistoryPage
from app.schemas.stats import StatsResponse


class BackendError(Exception):
    pass


def registration_error_message(detail: object) -> str:
    translations = {
        ("username", "string_too_short"): "Имя пользователя должно содержать от 3 до 32 символов.",
        ("username", "string_too_long"): "Имя пользователя должно содержать от 3 до 32 символов.",
        ("username", "string_pattern_mismatch"): "Допустимы только латинские буквы, цифры и знак подчёркивания.",
        ("password", "too_short"): "Пароль должен содержать не менее 8 символов.",
        ("password", "too_long"): "Пароль должен содержать не более 128 символов.",
    }
    messages: list[str] = []
    if isinstance(detail, list):
        for error in detail:
            if not isinstance(error, dict):
                continue
            location = error.get("loc")
            error_type = error.get("type")
            if not isinstance(location, list) or not location or not isinstance(error_type, str):
                continue
            field = location[-1]
            if not isinstance(field, str):
                continue
            fallback = {
                "username": "Проверьте имя пользователя.",
                "password": "Проверьте пароль.",
            }.get(field, "Проверьте данные регистрации.")
            message = translations.get((field, error_type), fallback).strip()
            if message not in messages:
                messages.append(message)
    return "\n".join(messages) or "Проверьте данные регистрации."


class BackendClient:
    def __init__(self, base_url: str) -> None:
        self._client = httpx.Client(
            base_url=base_url,
            timeout=httpx.Timeout(600.0, connect=5.0),
            trust_env=False,
        )

    def close(self) -> None:
        self._client.close()

    def _request(
        self, method: str, path: str, token: str | None = None, **kwargs: Any
    ) -> Any:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            response = self._client.request(method, path, headers=headers, **kwargs)
        except httpx.RequestError as exc:
            raise BackendError("Не удалось связаться с бэкендом") from exc

        if response.status_code >= 400:
            try:
                detail = response.json().get("detail")
            except (ValueError, AttributeError):
                detail = None
            if response.status_code == 401 and token:
                raise BackendError("Сессия истекла. Войдите снова.")
            if path == "/auth/register":
                if response.status_code == 422:
                    raise BackendError(registration_error_message(detail))
                if response.status_code == 409:
                    raise BackendError("Такое имя пользователя уже занято.")
            message = detail if isinstance(detail, str) else "Ошибка запроса"
            raise BackendError(f"{response.status_code}: {message}")

        return None if response.status_code == 204 else response.json()

    def register(self, username: str, password: str) -> UserResponse:
        return UserResponse.model_validate(
            self._request("POST", "/auth/register", json={"username": username, "password": password})
        )

    def login(self, username: str, password: str) -> TokenResponse:
        return TokenResponse.model_validate(
            self._request("POST", "/auth/token", data={"username": username, "password": password})
        )

    def models(self) -> list[ModelResponse]:
        return TypeAdapter(list[ModelResponse]).validate_python(self._request("GET", "/models"))

    def features(self, model_name: str) -> list[FeatureResponse]:
        return TypeAdapter(list[FeatureResponse]).validate_python(
            self._request("GET", "/features", params={"model_name": model_name})
        )

    def generate(self, token: str, request: GenerationRequest) -> ForwardResponse:
        return ForwardResponse.model_validate(
            self._request("POST", "/forward", token, json=request.model_dump(mode="json"))
        )

    def submit(self, token: str, request: ExperimentRequest) -> ExperimentSummary:
        return ExperimentSummary.model_validate(
            self._request("POST", "/experiments", token, json=request.model_dump(mode="json"))
        )

    def experiment(self, token: str, experiment_id: int) -> ExperimentResponse:
        return ExperimentResponse.model_validate(
            self._request("GET", f"/experiments/{experiment_id}", token)
        )

    def experiments(self, token: str, limit: int = 50) -> ExperimentPage:
        return ExperimentPage.model_validate(
            self._request("GET", "/experiments", token, params={"limit": limit})
        )

    def history(self, token: str, limit: int = 50, offset: int = 0) -> HistoryPage:
        return HistoryPage.model_validate(
            self._request("GET", "/history", token, params={"limit": limit, "offset": offset})
        )

    def stats(self, token: str) -> StatsResponse:
        return StatsResponse.model_validate(self._request("GET", "/stats", token))

    def clear_history(self, token: str) -> None:
        self._request("DELETE", "/history", token)
