from pydantic import BaseModel, ConfigDict


class ModelResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    name: str
    description: str
    sae_repo: str
    steering_layers: tuple[int, ...]
    max_new_tokens_limit: int
    default_max_new_tokens: int
    supported: bool


class FeatureResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    title: str
    description: str
    layers: tuple[int, ...]
    recommended_strengths: tuple[float, ...]
    default_strength: float
    examples: tuple[str, ...]
