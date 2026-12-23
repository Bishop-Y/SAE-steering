"""Юнит-тесты движка без весов (ML-05): валидация, hooks, независимость запросов."""

from __future__ import annotations

import pytest
import torch

from app.contracts import GenerationRequest, SteeringConfig
from app.ml.engine import S3AESteeringEngine
from app.ml.exceptions import (
    EngineNotReadyError,
    InvalidSteeringError,
    UnknownFeatureError,
    UnsupportedModelError,
)
from tests.ml.conftest import PROMPT_TOKENS

STEER = SteeringConfig(feature_id=8, strength=0.16, layers=[4, 10, 15, 21])


def make_request(**kwargs: object) -> GenerationRequest:
    params: dict[str, object] = {"prompt": "Расскажи о переезде в другой город"}
    params.update(kwargs)
    return GenerationRequest(**params)  # type: ignore[arg-type]


def block_inputs(model: torch.nn.Module, layer: int) -> list[torch.Tensor]:
    return model.layers[layer].calls  # type: ignore[attr-defined]


def reset_blocks(model: torch.nn.Module) -> None:
    for block in model.layers:  # type: ignore[attr-defined]
        block.reset_calls()  # type: ignore[attr-defined]


def test_generate_before_load_raises(fake_components) -> None:
    model, tokenizer = fake_components
    engine = S3AESteeringEngine(
        model=model, tokenizer=tokenizer, device="cpu", layers=(4, 10, 15, 21)
    )
    assert not engine.is_ready()
    with pytest.raises(EngineNotReadyError):
        engine.generate(make_request())


def test_is_ready_after_load(engine: S3AESteeringEngine) -> None:
    assert engine.is_ready()
    engine.load()  # повторный вызов — no-op
    assert engine.is_ready()


def test_baseline_result_fields(engine: S3AESteeringEngine) -> None:
    result = engine.generate(make_request(max_new_tokens=8))
    assert result.steering_applied is False
    assert result.input_tokens == len(PROMPT_TOKENS)
    assert result.generated_tokens == 8
    assert result.inference_time_ms > 0
    assert result.generated_text.startswith("тестовый ответ")


def test_steering_flag_and_negative_strength(engine: S3AESteeringEngine) -> None:
    steered = engine.generate(make_request(steering=STEER))
    assert steered.steering_applied is True

    negative = engine.generate(
        make_request(
            steering=SteeringConfig(feature_id=8, strength=-0.2, layers=[4, 10, 15, 21])
        )
    )
    assert negative.steering_applied is True


def test_zero_strength_does_not_modify(
    engine: S3AESteeringEngine, fake_components
) -> None:
    model, _ = fake_components
    baseline = engine.generate(make_request())
    baseline_calls = [t.clone() for t in block_inputs(model, 5)]
    reset_blocks(model)

    zero = engine.generate(
        make_request(
            steering=SteeringConfig(feature_id=8, strength=0.0, layers=[4, 10, 15, 21])
        )
    )
    assert zero.steering_applied is False
    assert zero.generated_text == baseline.generated_text
    for before, current in zip(baseline_calls, block_inputs(model, 5)):
        assert torch.equal(before, current)


def test_steering_modifies_hidden_after_prefill(
    engine: S3AESteeringEngine, fake_components
) -> None:
    model, _ = fake_components
    engine.generate(make_request(max_new_tokens=3))
    baseline_calls = [t.clone() for t in block_inputs(model, 5)]
    reset_blocks(model)

    engine.generate(make_request(steering=STEER, max_new_tokens=3))
    steered_calls = block_inputs(model, 5)

    # Prefill не модифицируется (hook пропускает первый вызов слоя).
    assert torch.equal(baseline_calls[0], steered_calls[0])
    # Шаги декодирования изменены интервенцией.
    modified = [
        not torch.equal(b, s) for b, s in zip(baseline_calls[1:], steered_calls[1:])
    ]
    assert all(modified)


def test_repeated_baseline_matches_initial(
    engine: S3AESteeringEngine, fake_components
) -> None:
    model, _ = fake_components
    first = engine.generate(make_request(max_new_tokens=6))
    first_calls = [t.clone() for t in block_inputs(model, 5)]
    reset_blocks(model)

    engine.generate(make_request(steering=STEER, max_new_tokens=6))
    reset_blocks(model)

    repeated = engine.generate(make_request(max_new_tokens=6))
    assert repeated.generated_text == first.generated_text
    for before, current in zip(first_calls, block_inputs(model, 5)):
        assert torch.equal(before, current)


def test_unknown_feature_id(engine: S3AESteeringEngine, fake_components) -> None:
    model, _ = fake_components
    bad = SteeringConfig(feature_id=12, strength=0.16, layers=[4, 10, 15, 21])
    with pytest.raises(UnknownFeatureError):
        engine.generate(make_request(steering=bad))
    assert model.generate_calls == 0


def test_strength_out_of_range(engine: S3AESteeringEngine, fake_components) -> None:
    model, _ = fake_components
    for strength in (1.5, -1.5):
        bad = SteeringConfig(feature_id=8, strength=strength, layers=[4, 10, 15, 21])
        with pytest.raises(InvalidSteeringError):
            engine.generate(make_request(steering=bad))
    assert model.generate_calls == 0


def test_unknown_layer(engine: S3AESteeringEngine, fake_components) -> None:
    model, _ = fake_components
    bad = SteeringConfig(feature_id=8, strength=0.16, layers=[4, 999])
    with pytest.raises(InvalidSteeringError):
        engine.generate(make_request(steering=bad))
    assert model.generate_calls == 0


def test_unsupported_model_name(engine: S3AESteeringEngine, fake_components) -> None:
    model, _ = fake_components
    with pytest.raises(UnsupportedModelError):
        engine.generate(make_request(model_name="gpt2"))
    assert model.generate_calls == 0


def test_hooks_removed_after_generation_failure(fake_components) -> None:
    model, tokenizer = fake_components
    from tests.ml.conftest import make_saes_and_stds

    saes, stds = make_saes_and_stds()
    model.generate_raises = True
    engine = S3AESteeringEngine(
        model=model,
        tokenizer=tokenizer,
        saes=saes,
        stds=stds,
        layers=(4, 10, 15, 21),
        device="cpu",
    )
    engine.load()

    with pytest.raises(RuntimeError):
        engine.generate(make_request(steering=STEER))

    # Сбой не должен оставить hooks: следующий baseline чистый,
    # его hidden states совпадают с состоянием до сбоя.
    model.generate_raises = False
    model.reset_calls()
    engine.generate(make_request(max_new_tokens=3))
    clean_calls = [t.clone() for t in block_inputs(model, 5)]
    model.reset_calls()
    engine.generate(make_request(steering=STEER, max_new_tokens=3))
    model.reset_calls()
    engine.generate(make_request(max_new_tokens=3))
    for before, current in zip(clean_calls, block_inputs(model, 5)):
        assert torch.equal(before, current)


def test_engine_stays_ready_after_failure(fake_components) -> None:
    model, tokenizer = fake_components
    from tests.ml.conftest import make_saes_and_stds

    saes, stds = make_saes_and_stds()
    model.generate_raises = True
    engine = S3AESteeringEngine(
        model=model,
        tokenizer=tokenizer,
        saes=saes,
        stds=stds,
        layers=(4, 10, 15, 21),
        device="cpu",
    )
    engine.load()
    with pytest.raises(RuntimeError):
        engine.generate(make_request())
    assert engine.is_ready()
    model.generate_raises = False
    engine.generate(make_request())  # движок работоспособен после сбоя
