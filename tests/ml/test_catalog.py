"""Тесты каталога моделей и признаков (ML-03) — без загрузки весов."""

from __future__ import annotations

import pytest

from app.ml.catalog import (
    DEFAULT_MODEL_NAME,
    DEFAULT_STRENGTH,
    FEATURE_COUNT,
    RECOMMENDED_STRENGTHS,
    STEERING_LAYERS,
    get_feature,
    get_model,
    is_feature_compatible,
    list_features,
)
from app.ml.exceptions import UnknownFeatureError, UnsupportedModelError


def test_twelve_features_with_unique_metadata() -> None:
    features = list_features()
    assert len(features) == FEATURE_COUNT == 12
    assert [f.id for f in features] == list(range(12))
    names = {f.name for f in features}
    assert len(names) == 12


def test_feature_fields_complete() -> None:
    for feature in list_features():
        assert feature.title
        assert feature.description
        assert feature.examples
        assert feature.layers == STEERING_LAYERS
        assert feature.recommended_strengths == RECOMMENDED_STRENGTHS
        assert 0 < feature.default_strength <= max(RECOMMENDED_STRENGTHS)
        assert DEFAULT_STRENGTH == 0.16


def test_known_feature_names() -> None:
    assert get_feature(8).name == "positive bias"
    assert get_feature(11).name == "hostility"


def test_get_feature_out_of_range() -> None:
    with pytest.raises(UnknownFeatureError):
        get_feature(12)
    with pytest.raises(UnknownFeatureError):
        get_feature(-1)


def test_default_model_catalog() -> None:
    model = get_model(DEFAULT_MODEL_NAME)
    assert model.supported
    assert model.steering_layers == STEERING_LAYERS
    assert model.default_max_new_tokens == 192


def test_get_model_unknown() -> None:
    with pytest.raises(UnsupportedModelError):
        get_model("gpt2")


def test_compatibility_check() -> None:
    assert is_feature_compatible(DEFAULT_MODEL_NAME, 8)
    assert is_feature_compatible(DEFAULT_MODEL_NAME, 0)
    assert not is_feature_compatible("gpt2", 8)
    assert not is_feature_compatible(DEFAULT_MODEL_NAME, 99)
