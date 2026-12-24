from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
from time import sleep

from app.contracts import GenerationRequest, GenerationResult
from app.services.inference import InferenceManager


class TrackingEngine:
    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0
        self.lock = Lock()

    def load(self) -> None:
        pass

    def is_ready(self) -> bool:
        return True

    def generate(self, request: GenerationRequest) -> GenerationResult:
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            sleep(0.03)
            return GenerationResult(
                generated_text=request.prompt,
                input_tokens=1,
                generated_tokens=1,
                inference_time_ms=30,
                steering_applied=False,
            )
        finally:
            with self.lock:
                self.active -= 1


def test_parallel_generations_are_serialized() -> None:
    engine = TrackingEngine()
    manager = InferenceManager(engine)
    barrier = Barrier(4)

    def generate(prompt: str) -> str:
        barrier.wait(timeout=5)
        return manager.generate(GenerationRequest(prompt=prompt)).generated_text

    prompts = ["one", "two", "three", "four"]
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(generate, prompts))

    assert results == prompts
    assert engine.max_active == 1
    assert engine.active == 0
