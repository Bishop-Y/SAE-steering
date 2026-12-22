"""Synchronous interfaces shared by the backend and both ML modules."""

from typing import Protocol

from .experiments import ExperimentRequest, ExperimentResult
from .generation import GenerationRequest, GenerationResult


class Generator(Protocol):
    def generate(self, request: GenerationRequest) -> GenerationResult: ...


class SteeringEngine(Generator, Protocol):
    def load(self) -> None: ...

    def is_ready(self) -> bool: ...


class ExperimentRunner(Protocol):
    def run(self, request: ExperimentRequest) -> ExperimentResult: ...
