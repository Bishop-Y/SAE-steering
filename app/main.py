from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool

from app.api.routes import auth, catalog, experiments, forward, history, info, stats
from app.contracts import ExperimentRunner, Generator, SteeringEngine
from app.core.config import Settings
from app.core.security import get_jwt_secret
from app.db.session import create_db_engine, create_session_factory
from app.ml import S3AESteeringEngine, SAEExperimentRunner
from app.services.experiments import ExperimentManager
from app.services.inference import InferenceManager


def create_app(
    settings: Settings | None = None,
    engine: SteeringEngine | None = None,
    runner_factory: Callable[[Generator], ExperimentRunner] | None = None,
) -> FastAPI:
    config = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        get_jwt_secret(config)
        db_engine = create_db_engine(config)
        session_factory = create_session_factory(db_engine)
        app.state.session_factory = session_factory

        try:
            ml_engine = engine if engine is not None else S3AESteeringEngine(
                device=config.device,
                verbose=True,
            )
            await run_in_threadpool(ml_engine.load)
            inference_manager = InferenceManager(ml_engine)
            app.state.inference_manager = inference_manager

            runner = (
                runner_factory(inference_manager)
                if runner_factory is not None
                else SAEExperimentRunner(inference_manager)
            )
            experiment_manager = ExperimentManager(runner, session_factory)
            await run_in_threadpool(experiment_manager.start)
            app.state.experiment_manager = experiment_manager

            try:
                yield
            finally:
                await run_in_threadpool(experiment_manager.stop)

        finally:
            await run_in_threadpool(db_engine.dispose)

    app = FastAPI(
        title=config.app_name,
        version=config.app_version,
        lifespan=lifespan,
    )

    app.state.settings = config

    app.include_router(info.router)
    app.include_router(catalog.router)
    app.include_router(auth.router)
    app.include_router(forward.router)
    app.include_router(history.router)
    app.include_router(stats.router)
    app.include_router(experiments.router)

    return app


app = create_app()
