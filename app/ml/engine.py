"""Steering-движок Qwen3-1.7B + S3AE (ML-01, ML-02).

Реализует контракт SteeringEngine: load() / is_ready() / generate().
Интервенция — направление из колонки decoder'а S3AE, добавляется к hidden
state с нормировкой по L2-норме исходного состояния (поведение референса).
Первый forward (prefill промпта) не модифицируется — steering применяется
только к генерируемым токенам.

Движок не потокобезопасен: сериализацию обращений к общей модели выполняет
Inference Manager на стороне backend.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
import torch
from torch import nn

from app.contracts import GenerationRequest, GenerationResult, SteeringConfig
from app.ml.catalog import (
    DEFAULT_MODEL_NAME,
    DEFAULT_SAE_REPO,
    FEATURE_COUNT,
    STEERING_LAYERS,
    get_model,
)
from app.ml.exceptions import (
    EngineNotReadyError,
    InvalidSteeringError,
    UnknownFeatureError,
)
from app.ml.s3ae import S3AE, load_s3ae_checkpoints

# Верхняя граница |strength|: значения из ноутбука (0.08..0.64) проходят,
# всё сверх — отклоняется до установки hooks.
MAX_ABS_STRENGTH = 1.0

# Параметры сэмплирования при temperature > 0 (в контракте их нет).
SAMPLING_TOP_P = 0.9
SAMPLING_TOP_K = 0

_EPS = 1e-12


def select_device(preferred: str | torch.device | None = None) -> torch.device:
    """CUDA → MPS → CPU; явно указанное устройство имеет приоритет."""
    if preferred is not None:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class S3AESteeringEngine:
    """Управляемая генерация с интервенцией в supervised-юниты S3AE.

    Компоненты (model, tokenizer, saes, stds) можно передать извне — так
    работают тесты без весов. Если они не переданы, load() скачивает
    Qwen и чекпоинты S3AE из Hugging Face.
    """

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL_NAME,
        sae_repo: str = DEFAULT_SAE_REPO,
        layers: Sequence[int] = STEERING_LAYERS,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        max_abs_strength: float = MAX_ABS_STRENGTH,
        model: nn.Module | None = None,
        tokenizer: Any | None = None,
        saes: Mapping[int, S3AE] | None = None,
        stds: Mapping[int, torch.Tensor] | None = None,
        verbose: bool = False,
    ) -> None:
        self.model_name = model_name
        self.sae_repo = sae_repo
        self.layers = tuple(int(x) for x in layers)
        if not self.layers:
            raise InvalidSteeringError("Должен быть выбран хотя бы один слой")
        self.device = select_device(device)
        if dtype is not None:
            self.dtype = dtype
        elif self.device.type == "cuda":
            self.dtype = torch.float16
        else:
            # float32 на MPS/CPU — стабильнее, чем fp16.
            self.dtype = torch.float32
        self.max_abs_strength = float(max_abs_strength)
        self.verbose = verbose
        self._model = model
        self._tokenizer = tokenizer
        self._saes = dict(saes) if saes is not None else None
        self._stds = {int(k): v for k, v in stds.items()} if stds is not None else None
        self._ready = False
        self._layer_modules: nn.ModuleList | None = None

    # ------------------------------------------------------------------ #
    # Загрузка (ML-01)
    # ------------------------------------------------------------------ #

    def load(self) -> None:
        """Загружает модель и SAE один раз. Повторный вызов — no-op."""
        if self._ready:
            return
        if self._model is None or self._tokenizer is None:
            self._download_model()
        assert self._model is not None
        self._model.to(device=self.device, dtype=self.dtype)  # in-place
        self._model.eval()

        self._layer_modules = self._get_decoder_layers(self._model)
        n_layers = len(self._layer_modules)
        for layer in self.layers:
            if not 0 <= layer < n_layers:
                raise InvalidSteeringError(
                    f"Слой {layer} вне диапазона модели 0..{n_layers - 1}"
                )

        layer_devices = {
            layer: next(self._layer_modules[layer].parameters()).device
            for layer in self.layers
        }
        if self._saes is None or self._stds is None:
            downloaded_saes, downloaded_stds = load_s3ae_checkpoints(
                sae_repo=self.sae_repo,
                layers=self.layers,
                layer_devices=layer_devices,
                verbose=self.verbose,
            )
            self._saes = downloaded_saes
            self._stds = downloaded_stds
        self._validate_components()
        self._ready = True

    def _download_model(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.verbose:
            print(f"Загрузка токенизатора: {self.model_name}")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = "left"

        if self.verbose:
            print(f"Загрузка модели: {self.model_name}")
        model_kwargs: dict[str, Any] = {"dtype": self.dtype}
        try:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name, **model_kwargs
            )
        except TypeError as exc:
            if "dtype" not in str(exc):
                raise
            model_kwargs.pop("dtype", None)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name, **model_kwargs
            )

    @staticmethod
    def _get_decoder_layers(model: nn.Module) -> nn.ModuleList:
        layers = getattr(getattr(model, "model", None), "layers", None)
        if layers is None:
            raise RuntimeError("Не найдена структура model.model.layers у модели")
        return layers

    def _validate_components(self) -> None:
        assert self._model is not None and self._saes is not None
        config = cast(Any, self._model.config)
        expected_hidden = int(config.hidden_size)
        for layer in self.layers:
            if layer not in self._saes:
                raise InvalidSteeringError(f"Для слоя {layer} не загружен S3AE")
            sae = self._saes[layer]
            if sae.encoder.in_features != expected_hidden:
                raise InvalidSteeringError(
                    f"Слой {layer}: вход S3AE ({sae.encoder.in_features}) не "
                    f"совпадает с hidden_size модели ({expected_hidden})"
                )
            if sae.decoder.in_features < FEATURE_COUNT:
                raise InvalidSteeringError(
                    f"Слой {layer}: S3AE содержит {sae.decoder.in_features} "
                    f"юнитов, меньше, чем признаков в каталоге ({FEATURE_COUNT})"
                )

    def is_ready(self) -> bool:
        return self._ready

    # ------------------------------------------------------------------ #
    # Валидация запроса (до установки hooks)
    # ------------------------------------------------------------------ #

    def _validate_steering(self, steering: SteeringConfig) -> None:
        assert self._saes is not None
        if not 0 <= steering.feature_id < FEATURE_COUNT:
            raise UnknownFeatureError(
                f"feature_id={steering.feature_id} вне диапазона 0..{FEATURE_COUNT - 1}"
            )
        strength = steering.strength
        if not math.isfinite(strength):
            raise InvalidSteeringError("Сила должна быть конечным числом")
        if abs(strength) > self.max_abs_strength:
            raise InvalidSteeringError(
                f"|strength|={abs(strength)} превышает допустимый максимум "
                f"{self.max_abs_strength}"
            )
        unknown = set(steering.layers) - set(self.layers)
        if unknown:
            raise InvalidSteeringError(
                f"Слои {sorted(unknown)} не поддерживаются; загружены слои "
                f"{self.layers}"
            )

    # ------------------------------------------------------------------ #
    # Генерация (ML-02)
    # ------------------------------------------------------------------ #

    def generate(self, request: GenerationRequest) -> GenerationResult:
        if not self._ready:
            raise EngineNotReadyError("Движок не загружен: сначала вызовите load()")
        get_model(request.model_name)  # UnsupportedModelError, если чужая модель

        steering = request.steering
        if steering is not None:
            self._validate_steering(steering)
        apply_steering = steering is not None and steering.strength != 0.0

        self._seed_everything(request.seed)
        assert self._model is not None and self._tokenizer is not None
        rendered = self._render_prompt(request.prompt)
        inputs = self._tokenizer(
            rendered, return_tensors="pt", add_special_tokens=False
        )
        inputs = inputs.to(self.input_device)
        input_ids = inputs["input_ids"]
        input_tokens = int(input_ids.shape[1])

        handles: list[torch.utils.hooks.RemovableHandle] = []
        if apply_steering:
            assert steering is not None
            assert self._layer_modules is not None
            for layer in steering.layers:
                handle = self._layer_modules[int(layer)].register_forward_hook(
                    self._make_layer_hook(
                        layer=int(layer),
                        feature_index=steering.feature_id,
                        strength=steering.strength,
                    )
                )
                handles.append(handle)

        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": int(request.max_new_tokens),
            "do_sample": request.temperature > 0,
            "use_cache": True,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        if request.temperature > 0:
            generation_kwargs["temperature"] = float(request.temperature)
            generation_kwargs["top_p"] = SAMPLING_TOP_P
            if SAMPLING_TOP_K > 0:
                generation_kwargs["top_k"] = SAMPLING_TOP_K

        try:
            started = time.perf_counter()
            with torch.inference_mode():
                # nn.Module определяет generate/__getattr__ динамически.
                model_any = cast(Any, self._model)
                output_ids = model_any.generate(**inputs, **generation_kwargs)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
        finally:
            # Снятие hooks гарантировано даже при ошибке генерации.
            for handle in handles:
                handle.remove()

        new_ids = output_ids[0, input_tokens:]
        text = self._tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        return GenerationResult(
            generated_text=text,
            input_tokens=input_tokens,
            generated_tokens=int(new_ids.shape[0]),
            inference_time_ms=elapsed_ms,
            steering_applied=apply_steering,
        )

    @property
    def input_device(self) -> torch.device:
        assert self._model is not None
        embeddings = cast(Any, self._model).get_input_embeddings()
        return embeddings.weight.device

    def _render_prompt(self, prompt: str) -> str:
        assert self._tokenizer is not None
        messages = [{"role": "user", "content": prompt}]
        try:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

    @staticmethod
    def _seed_everything(seed: int | None) -> None:
        if seed is None:
            return
        random.seed(seed)
        np.random.seed(seed % (2**32 - 1))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _make_layer_hook(self, layer: int, feature_index: int, strength: float) -> Any:
        """Hook decoder-слоя: добавляет нормированное направление S3AE.

        Первый вызов (prefill промпта) пропускается. Направление масштабируется
        так, чтобы ||delta|| = |strength| * ||hidden||, затем состояние
        перенормируется к исходной L2-норме.
        """
        assert self._saes is not None
        sae = self._saes[layer]
        direction_cpu = sae.decoder.weight[:, feature_index].detach().float().cpu()
        first_call = {"value": True}

        def hook(module: nn.Module, inputs: Any, output: Any) -> Any:
            hidden = output[0] if isinstance(output, tuple) else output
            if first_call["value"]:
                first_call["value"] = False
                return output
            if hidden.ndim != 3:
                raise RuntimeError(
                    f"Ожидался hidden [batch, seq, hidden], получено {tuple(hidden.shape)}"
                )

            x = hidden.float()
            vector = direction_cpu.to(device=x.device, dtype=torch.float32)
            vector_norm = torch.linalg.vector_norm(vector).clamp_min(_EPS)
            base_norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)

            delta = vector.view(1, 1, -1) * (
                (base_norm / vector_norm) * float(strength)
            )
            modified = x + delta
            new_norm = torch.linalg.vector_norm(
                modified, dim=-1, keepdim=True
            ).clamp_min(_EPS)
            modified = modified * (base_norm / new_norm)

            modified = modified.to(dtype=hidden.dtype)
            if isinstance(output, tuple):
                return (modified,) + output[1:]
            return modified

        return hook


__all__ = ["S3AESteeringEngine", "select_device"]
