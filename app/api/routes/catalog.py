from fastapi import APIRouter, HTTPException

from app.ml import (
    SUPPORTED_MODELS,
    UnsupportedModelError,
    get_model,
    is_feature_compatible,
    list_features,
)
from app.ml.catalog import DEFAULT_MODEL_NAME
from app.schemas.catalog import FeatureResponse, ModelResponse

router = APIRouter(tags=["Catalog"])


@router.get("/models")
def models() -> list[ModelResponse]:
    return [
        ModelResponse.model_validate(model)
        for model in SUPPORTED_MODELS
    ]


@router.get("/features")
def features(
    model_name: str = DEFAULT_MODEL_NAME,
) -> list[FeatureResponse]:
    try:
        get_model(model_name)
    except UnsupportedModelError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return [
        FeatureResponse.model_validate(feature)
        for feature in list_features()
        if is_feature_compatible(model_name, feature.id)
    ]
