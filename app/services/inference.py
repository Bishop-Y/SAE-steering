from threading import Lock

from app.contracts import GenerationRequest, GenerationResult, SteeringEngine


class InferenceManager:
    def __init__(self, engine: SteeringEngine) -> None:
        self._engine = engine
        self._lock = Lock()

    def is_ready(self) -> bool:
        return self._engine.is_ready()

    def generate(self, request: GenerationRequest) -> GenerationResult:
        with self._lock:
            return self._engine.generate(request)
