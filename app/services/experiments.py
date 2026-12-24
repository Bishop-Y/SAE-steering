import logging
from queue import Queue
from threading import Event, Thread

from sqlalchemy.orm import Session, sessionmaker

from app.contracts import ExperimentRequest, ExperimentRunner
from app.db.repositories.experiments import (
    complete_experiment,
    create_experiment,
    fail_experiment,
    fail_interrupted,
    mark_running,
)
from app.ml import SteeringEngineError, get_model
from app.ml.experiments import validate_steering
from app.schemas.experiments import ExperimentSummary

logger = logging.getLogger(__name__)


class ExperimentManager:
    def __init__(
        self, runner: ExperimentRunner, factory: sessionmaker[Session]
    ) -> None:
        self._runner = runner
        self._factory = factory
        self._queue: Queue[int | None] = Queue()
        self._stopping = Event()
        self._worker = Thread(target=self._consume, name="experiment-worker", daemon=True)

    def start(self) -> None:
        fail_interrupted(self._factory)
        self._worker.start()

    def stop(self) -> None:
        self._stopping.set()
        self._queue.put(None)
        self._worker.join()
        fail_interrupted(self._factory)

    def submit(self, user_id: int, request: ExperimentRequest) -> ExperimentSummary:
        get_model(request.model_name)
        for configuration in request.configurations:
            validate_steering(request.model_name, configuration)

        row = create_experiment(self._factory, user_id, request)
        self._queue.put(row.id)
        return ExperimentSummary.model_validate(row)

    def _consume(self) -> None:
        while not self._stopping.is_set():
            experiment_id = self._queue.get()
            if experiment_id is None or self._stopping.is_set():
                return

            try:
                request = mark_running(self._factory, experiment_id)
                if request is None:
                    continue
                result = self._runner.run(request)
                complete_experiment(self._factory, experiment_id, result)

            except Exception as exc:
                logger.exception("Experiment %s failed", experiment_id)
                error = str(exc) if isinstance(exc, SteeringEngineError) else "Experiment failed"
                try:
                    fail_experiment(self._factory, experiment_id, error)
                except Exception:
                    logger.exception("Could not save failure for experiment %s", experiment_id)
