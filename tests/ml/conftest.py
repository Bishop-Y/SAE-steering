"""Фикстуры тестов движка: фейковые модель, токенизатор и S3AE без весов.

FakeCausalLM эмулирует поведение Qwen при генерации с KV-кэшем: первый
проход (prefill) обрабатывает весь промпт, дальнейшие шаги — по одному
токену. Decoder-блоки записывают входные hidden states, чтобы тесты
проверяли факт модификации hooks и их очистку.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from app.ml.engine import S3AESteeringEngine
from app.ml.s3ae import S3AE

HIDDEN_SIZE = 16
N_LAYERS = 22
VOCAB_SIZE = 64
N_FEATURES = 12
STEERING_LAYERS = (4, 10, 15, 21)
PROMPT_TOKENS = (5, 6, 7, 8, 9)
GENERATED_TOKEN = 42
EOS_TOKEN_ID = 2
PAD_TOKEN_ID = 0


@dataclass
class FakeInputs(dict):
    """Минимальный аналог BatchEncoding: маппинг с методом .to(device)."""

    input_ids: torch.Tensor

    def to(self, device: Any, *args: Any, **kwargs: Any) -> FakeInputs:
        self.input_ids = self.input_ids.to(device)
        self["input_ids"] = self.input_ids
        return self


class FakeTokenizer:
    """Детерминированный токенизатор: фиксированная последовательность."""

    pad_token_id = PAD_TOKEN_ID
    eos_token_id = EOS_TOKEN_ID
    pad_token = "[PAD]"
    eos_token = "[EOS]"
    padding_side = "left"

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        add_special_tokens: bool = False,
    ) -> FakeInputs:
        return FakeInputs(torch.tensor([list(PROMPT_TOKENS)], dtype=torch.long))

    def apply_chat_template(
        self, messages: list[dict[str, str]], tokenize: bool = False, **kwargs: Any
    ) -> str:
        return messages[0]["content"]

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        n_tokens = int(ids.shape[-1]) if hasattr(ids, "shape") else len(ids)
        return "тестовый ответ " * n_tokens


class FakeBlock(nn.Module):
    """Декодер-блок, записывающий входные hidden states по вызовам."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(hidden_size) * 0.5)
        self.calls: list[torch.Tensor] = []

    def forward(self, hidden: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        self.calls.append(hidden.detach().clone())
        return self.linear(hidden)

    def reset_calls(self) -> None:
        self.calls.clear()


class FakeCausalLM(nn.Module):
    """Мини-модель со структурой model.model.layers, как у Qwen."""

    def __init__(self, generate_raises: bool = False) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=HIDDEN_SIZE)
        self.embed = nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE)
        self.lm_head = nn.Linear(HIDDEN_SIZE, VOCAB_SIZE, bias=False)
        self.layers = nn.ModuleList(FakeBlock(HIDDEN_SIZE) for _ in range(N_LAYERS))
        self.model = SimpleNamespace(layers=self.layers)
        self.generate_raises = generate_raises
        self.generate_calls = 0

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def _forward_layers(self, hidden: torch.Tensor) -> torch.Tensor:
        for block in self.layers:
            hidden = block(hidden)
        return hidden

    def generate(self, **kwargs: Any) -> torch.Tensor:
        self.generate_calls += 1
        if self.generate_raises:
            raise RuntimeError("эмуляция сбоя генерации")
        input_ids: torch.Tensor = kwargs["input_ids"]
        max_new_tokens = int(kwargs.get("max_new_tokens", 4))
        ids = input_ids
        for step in range(max_new_tokens):
            token_ids = ids if step == 0 else ids[:, -1:]
            hidden = self.embed(token_ids)
            self._forward_layers(hidden)
            next_id = torch.full(
                (ids.shape[0], 1), GENERATED_TOKEN, dtype=ids.dtype, device=ids.device
            )
            ids = torch.cat([ids, next_id], dim=1)
        return ids

    def reset_calls(self) -> None:
        for block in self.layers:
            block.reset_calls()


def make_saes_and_stds() -> tuple[dict[int, S3AE], dict[int, torch.Tensor]]:
    """Маленькие случайные S3AE: hidden=16, 12 supervised-юнитов."""
    torch.manual_seed(7)
    saes: dict[int, S3AE] = {}
    stds: dict[int, torch.Tensor] = {}
    for layer in STEERING_LAYERS:
        sae = S3AE(input_dim=HIDDEN_SIZE, hidden_dim=N_FEATURES)
        sae = sae.to(dtype=torch.float32)
        sae.eval()
        saes[layer] = sae
        stds[layer] = torch.ones(HIDDEN_SIZE)
    return saes, stds


@pytest.fixture()
def fake_components() -> tuple[FakeCausalLM, FakeTokenizer]:
    model = FakeCausalLM()
    tokenizer = FakeTokenizer()
    return model, tokenizer


@pytest.fixture()
def engine(fake_components: tuple[FakeCausalLM, FakeTokenizer]) -> S3AESteeringEngine:
    """Загруженный движок на CPU с фейковыми компонентами."""
    model, tokenizer = fake_components
    saes, stds = make_saes_and_stds()
    eng = S3AESteeringEngine(
        model_name="Qwen/Qwen3-1.7B",
        layers=STEERING_LAYERS,
        device="cpu",
        model=model,
        tokenizer=tokenizer,
        saes=saes,
        stds=stds,
    )
    eng.load()
    return eng
