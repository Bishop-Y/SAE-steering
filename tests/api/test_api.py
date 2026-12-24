from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from time import monotonic, sleep
from typing import Literal, cast
from uuid import uuid4

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.contracts import (
    ExperimentRequest,
    GenerationRequest,
    GenerationResult,
    Generator,
    SteeringConfig,
)
from app.core.config import Settings
from app.core.security import get_jwt_secret
from app.db.models import Generation, User
from app.db.repositories.experiments import create_experiment
from app.db.session import create_db_engine, create_session_factory
from app.main import create_app
from app.ml import EngineNotReadyError, SAEExperimentRunner, get_model
from app.ml.catalog import DEFAULT_MODEL_NAME
from app.ml.experiments import validate_steering


class FakeSteeringEngine:
    def __init__(self) -> None:
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def is_ready(self) -> bool:
        return self.loaded

    def generate(self, request: GenerationRequest) -> GenerationResult:
        if not self.loaded:
            raise EngineNotReadyError("Engine is not ready")

        get_model(request.model_name)
        if request.steering is not None:
            validate_steering(request.model_name, request.steering)

        return GenerationResult(
            generated_text=f"[fake] {request.prompt}",
            input_tokens=0,
            generated_tokens=0,
            inference_time_ms=0.0,
            steering_applied=False,
        )


def fake_runner(generator: Generator) -> SAEExperimentRunner:
    return SAEExperimentRunner(generator, predict=lambda _: ("positive", 0.9))


def register_and_login(client: TestClient) -> tuple[dict, str]:
    username = f"u_{uuid4().hex[:20]}"
    password = "test-password-123"
    registration = client.post("/auth/register", json={"username": username, "password": password})
    assert registration.status_code == 201
    token = client.post("/auth/token", data={"username": username, "password": password})
    assert token.status_code == 200
    return registration.json(), token.json()["access_token"]


def headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def authorized(client: TestClient) -> TestClient:
    _, token = register_and_login(client)
    client.headers.update(headers(token))
    return client


@pytest.fixture
def test_settings() -> Settings:
    return Settings(db_name="sae_test")


@pytest.fixture
def client(test_settings: Settings) -> Iterator[TestClient]:
    app = create_app(test_settings, engine=FakeSteeringEngine(), runner_factory=fake_runner)

    with TestClient(app) as test_client:
        yield test_client


def test_info(client: TestClient) -> None:
    response = client.get("/info")

    assert response.status_code == 200
    assert response.json()["model_name"] == DEFAULT_MODEL_NAME


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["engine_ready"] is True
    assert response.json()["database_ready"] is True


def test_health_unavailable(test_settings: Settings) -> None:
    engine = FakeSteeringEngine()
    with TestClient(create_app(test_settings, engine=engine, runner_factory=fake_runner)) as client:
        _, token = register_and_login(client)
        engine.loaded = False
        response = client.get("/health")

        assert response.status_code == 503
        assert response.json()["engine_ready"] is False
        assert response.json()["database_ready"] is True
        assert client.post("/forward", json={"prompt": "Привет"}, headers=headers(token)).status_code == 503


def test_database_unavailable(client: TestClient, test_settings: Settings) -> None:
    _, token = register_and_login(client)
    app = cast(FastAPI, client.app)
    original_factory = app.state.session_factory
    bad_engine = create_db_engine(test_settings.model_copy(update={"db_name": f"missing_{uuid4().hex}"}))
    app.state.session_factory = create_session_factory(bad_engine)

    try:
        response = client.get("/health")
        assert response.status_code == 503
        assert response.json()["engine_ready"] is True
        assert response.json()["database_ready"] is False
        response = client.post("/forward", json={"prompt": "Привет"}, headers=headers(token))
        assert response.status_code == 503
        assert response.json()["detail"] == "Database unavailable"
    finally:
        app.state.session_factory = original_factory
        bad_engine.dispose()


def test_catalog(client: TestClient) -> None:
    models = client.get("/models")
    features = client.get("/features")

    assert models.status_code == 200
    assert features.status_code == 200
    assert len(models.json()) == 1
    assert len(features.json()) == 12


def test_forward(authorized: TestClient) -> None:
    client = authorized
    response = client.post("/forward", json={"prompt": "Привет"})

    assert response.status_code == 200
    data = response.json()
    assert data["generated_text"] == "[fake] Привет"
    assert data["latency_ms"] >= 0

    app = cast(FastAPI, client.app)
    with app.state.session_factory() as session:
        generation = session.get(Generation, data["generation_id"])

        assert generation is not None
        assert generation.user_id is not None
        assert generation.request["prompt"] == "Привет"
        assert generation.status == "success"
        assert generation.http_status == 200
        assert generation.result is not None
        assert generation.result["generated_text"] == data["generated_text"]
        assert generation.latency_ms == data["latency_ms"]
        assert generation.error is None


def test_invalid_prompt(authorized: TestClient) -> None:
    client = authorized
    response = client.post("/forward", json={"prompt": ""})

    assert response.status_code == 422


def test_unknown_feature(authorized: TestClient) -> None:
    client = authorized
    prompt = f"Привет {uuid4().hex}"
    response = client.post(
        "/forward",
        json={
            "prompt": prompt,
            "steering": {
                "feature_id": 100,
                "strength": 0.16,
                "layers": [4],
            },
        },
    )

    assert response.status_code == 422

    app = cast(FastAPI, client.app)
    with app.state.session_factory() as session:
        generation = session.scalar(
            select(Generation).where(Generation.request["prompt"].astext == prompt)
        )

        assert generation is not None
        assert generation.status == "failed"
        assert generation.http_status == 422
        assert generation.result is None
        assert generation.error

def test_authentication(client: TestClient, test_settings: Settings) -> None:
    for method, path in (("GET", "/history"), ("GET", "/stats"), ("DELETE", "/history"),
                         ("GET", "/experiments"), ("POST", "/forward")):
        assert client.request(method, path).status_code == 401
    assert client.get("/history", headers=headers("invalid-token")).status_code == 401

    user, _ = register_and_login(client)
    assert client.post("/auth/register", json={
        "username": user["username"], "password": "test-password-123"
    }).status_code == 409
    assert client.post("/auth/token", data={
        "username": user["username"], "password": "wrong"
    }).status_code == 401

    now = datetime.now(UTC)
    expired = jwt.encode(
        {"sub": str(user["id"]), "iat": now - timedelta(hours=2), "exp": now - timedelta(hours=1)},
        get_jwt_secret(test_settings), algorithm="HS256",
    )
    assert client.get("/history", headers=headers(expired)).status_code == 401

    app = cast(FastAPI, client.app)
    with app.state.session_factory() as session:
        stored = session.get(User, user["id"])
        assert stored is not None
        assert stored.password_hash.startswith("$argon2")
        assert stored.password_hash != "test-password-123"


def test_history_and_stats_are_user_scoped(client: TestClient) -> None:
    _, token_a = register_and_login(client)
    _, token_b = register_and_login(client)
    auth_a, auth_b = headers(token_a), headers(token_b)
    for auth, body in (
        (auth_a, {"prompt": "A1"}),
        (auth_a, {"prompt": "A2", "steering": {"feature_id": 8, "strength": 0.16, "layers": [4]}}),
        (auth_b, {"prompt": "B1"}),
    ):
        assert client.post("/forward", headers=auth, json=body).status_code == 200
    assert client.post("/forward", headers=auth_a, json={
        "prompt": "invalid", "steering": {"feature_id": 100, "strength": 0.1, "layers": [4]}
    }).status_code == 422

    page = client.get("/history", headers=auth_a, params={"limit": 1, "offset": 1}).json()
    assert page["total"] == 3 and len(page["items"]) == 1
    filtered = client.get("/history", headers=auth_a, params={"feature_id": 8}).json()
    assert filtered["total"] == 1
    assert filtered["items"][0]["request"]["prompt"] == "A2"

    stats = client.get("/stats", headers=auth_a).json()
    assert stats["total_calls"] == 3
    assert stats["successful_calls"] == 2 and stats["failed_calls"] == 1
    assert 0 <= stats["p50_latency_ms"] <= stats["p95_latency_ms"] <= stats["p99_latency_ms"]
    assert client.delete("/history", headers=auth_a).status_code == 204
    assert client.get("/history", headers=auth_a).json()["total"] == 0
    assert client.get("/stats", headers=auth_a).json()["p50_latency_ms"] is None
    other = client.get("/history", headers=auth_b).json()
    assert other["total"] == 1 and other["items"][0]["request"]["prompt"] == "B1"


def wait_for_experiment(client: TestClient, auth: dict[str, str], experiment_id: int) -> dict:
    deadline = monotonic() + 10
    while monotonic() < deadline:
        response = client.get(f"/experiments/{experiment_id}", headers=auth)
        assert response.status_code == 200
        job = response.json()
        if job["status"] in ("completed", "failed"):
            return job
        sleep(0.02)
    raise AssertionError("Experiment did not finish")


def test_experiment_execution_and_isolation(client: TestClient) -> None:
    _, token_a = register_and_login(client)
    _, token_b = register_and_login(client)
    auth_a, auth_b = headers(token_a), headers(token_b)
    request = {
        "prompts": ["Привет"],
        "configurations": [
            {"feature_id": 8, "strength": 0.16, "layers": [4]},
            {"feature_id": 8, "strength": 0.32, "layers": [4]},
        ],
    }
    submitted = client.post("/experiments", json=request, headers=auth_a)
    assert submitted.status_code == 202
    experiment_id = submitted.json()["id"]
    job = wait_for_experiment(client, auth_a, experiment_id)
    assert job["status"] == "completed", job
    assert len(job["result"]["items"]) == 3
    assert len(job["result"]["summary"]) == 3
    metrics = client.get(f"/experiments/{experiment_id}/metrics", headers=auth_a).json()
    assert metrics["summary"][0]["metrics"]["positive_rate"] == 1
    assert client.get("/experiments", headers=auth_a).json()["total"] == 1
    assert client.get(f"/experiments/{experiment_id}", headers=auth_b).status_code == 404
    assert client.get(f"/experiments/{experiment_id}/metrics", headers=auth_b).status_code == 404
    assert client.get("/experiments", headers=auth_b).json()["total"] == 0


def test_interrupted_experiment(test_settings: Settings) -> None:
    with TestClient(create_app(test_settings, engine=FakeSteeringEngine(), runner_factory=fake_runner)) as client:
        user, token = register_and_login(client)
    engine = create_db_engine(test_settings)
    try:
        factory = create_session_factory(engine)
        job = create_experiment(
            factory,
            user["id"],
            ExperimentRequest(
                prompts=["Привет"],
                configurations=[SteeringConfig(feature_id=8, strength=0.16, layers=[4])],
            ),
        )
        experiment_id = job.id
    finally:
        engine.dispose()

    with TestClient(create_app(test_settings, engine=FakeSteeringEngine(), runner_factory=fake_runner)) as client:
        job_data = client.get(f"/experiments/{experiment_id}", headers=headers(token)).json()
        assert job_data["status"] == "failed"
        assert job_data["finished_at"] is not None


def test_experiment_runner_failure(test_settings: Settings) -> None:
    def failing_runner(generator: Generator) -> SAEExperimentRunner:
        def fail_prediction(text: str) -> tuple[Literal["positive"], float | None]:
            raise RuntimeError("Classifier failed")

        return SAEExperimentRunner(generator, predict=fail_prediction)

    app = create_app(
        test_settings, engine=FakeSteeringEngine(), runner_factory=failing_runner
    )
    with TestClient(app) as client:
        _, token = register_and_login(client)
        auth = headers(token)
        response = client.post(
            "/experiments",
            json={
                "prompts": ["Привет"],
                "configurations": [{"feature_id": 8, "strength": 0.16, "layers": [4]}],
            },
            headers=auth,
        )
        assert response.status_code == 202
        job = wait_for_experiment(client, auth, response.json()["id"])

        assert job["status"] == "failed"
        assert job["error"] == "Experiment failed"
        assert job["result"] is None
        assert job["finished_at"] is not None
