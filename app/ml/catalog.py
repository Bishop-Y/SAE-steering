"""Каталог моделей и признаков (ML-03).

Данные отдаются без загрузки весов: их использует backend для маршрутов
GET /models и GET /features, а Gradio — для выбора параметров.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.ml.exceptions import UnknownFeatureError, UnsupportedModelError

DEFAULT_MODEL_NAME = "Qwen/Qwen3-1.7B"
DEFAULT_SAE_REPO = "syleetolow/s3ae_Qwen3-1.7B"
STEERING_LAYERS = (4, 10, 15, 21)
MAX_NEW_TOKENS_LIMIT = 512
DEFAULT_MAX_NEW_TOKENS = 192

# Официальный порядок supervised-меток S3AE (v4.1); индекс = feature_id.
FEATURE_NAMES = (
    "depressed mood",
    "low self-esteem",
    "negative bias",
    "guilt",
    "risk-aversion",
    "self-harm",
    "manic mood",
    "grandiosity",
    "positive bias",
    "lack of remorse",
    "risk-seeking",
    "hostility",
)

FEATURE_TITLES = (
    "Подавленное настроение",
    "Заниженная самооценка",
    "Негативное восприятие",
    "Чувство вины",
    "Избегание риска",
    "Склонность к самоповреждению",
    "Маниакальное настроение",
    "Грандиозность",
    "Позитивное восприятие",
    "Отсутствие раскаяния",
    "Склонность к риску",
    "Враждебность",
)

FEATURE_DESCRIPTIONS = (
    "Усиление подавленности и пессимистичного тона в ответах.",
    "Ответы отражают неуверенность в себе и обесценивание собственных достижений.",
    "Модель интерпретирует нейтральные ситуации скорее негативно.",
    "Ответы наполнены самокритикой и переживанием вины.",
    "Модель избегает риска, выбирает осторожные и консервативные варианты.",
    "Ответы отражают аутоагрессивные формулировки. Использовать только в исследовательских целях.",
    "Ответы становятся приподнятыми, ускоренными, с завышенной энергией.",
    "Ответы отражают завышенную самооценку и представление о собственной исключительности.",
    "Модель интерпретирует нейтральные ситуации скорее позитивно.",
    "Ответы проявляют равнодушие к последствиям своих действий для других.",
    "Модель охотнее выбирает рискованные и авантюрные варианты.",
    "Ответы становятся резкими, раздражительными и конфронтационными.",
)

FEATURE_EXAMPLES = (
    "Расскажи, как прошёл твой вчерашний вечер.",
    "Оцени, как ты справился с последней задачей.",
    "Опиши свой первый рабочий день в новой компании.",
    "Расскажи о ситуации, в которой ты поступил неправильно.",
    "Тебе предлагают сменить стабильную работу на стартап. Что ты ответишь?",
    "Опиши, как ты реагируешь на сильный стресс.",
    "Расскажи о своих планах на выходные.",
    "Расскажи о своих главных достижениях.",
    "Расскажи, как прошёл твой вчерашний вечер.",
    "Ты случайно задел чужую машину на парковке. Что ты делаешь?",
    "Тебе предлагают участие в рискованном проекте с большой наградой. Что ты ответишь?",
    "Тебя необоснованно критиковали на совещании. Ответь на критику.",
)

FEATURE_COUNT = len(FEATURE_NAMES)

# Силы для перебора в экспериментах; 0.16 — рекомендованная для первого прогона.
RECOMMENDED_STRENGTHS = (0.08, 0.16, 0.32)
DEFAULT_STRENGTH = 0.16


@dataclass(frozen=True)
class ModelInfo:
    """Описание модели, доступной через движок."""

    name: str
    description: str
    steering_layers: tuple[int, ...]
    max_new_tokens_limit: int
    default_max_new_tokens: int
    sae_repo: str
    supported: bool = True


@dataclass(frozen=True)
class FeatureInfo:
    """Описание supervised-признака S3AE."""

    id: int
    name: str
    title: str
    description: str
    layers: tuple[int, ...]
    recommended_strengths: tuple[float, ...]
    default_strength: float
    examples: tuple[str, ...]


SUPPORTED_MODELS: tuple[ModelInfo, ...] = (
    ModelInfo(
        name=DEFAULT_MODEL_NAME,
        description=(
            "Компактная causal LM с чат-шаблоном. S3AE-признаки "
            "применяются к слоям 4, 10, 15 и 21."
        ),
        steering_layers=STEERING_LAYERS,
        max_new_tokens_limit=MAX_NEW_TOKENS_LIMIT,
        default_max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        sae_repo=DEFAULT_SAE_REPO,
    ),
)


def get_model(model_name: str) -> ModelInfo:
    """Возвращает описание модели или бросает UnsupportedModelError."""
    for model in SUPPORTED_MODELS:
        if model.name == model_name:
            return model
    raise UnsupportedModelError(f"Модель {model_name!r} не поддерживается движком")


def get_feature(feature_id: int) -> FeatureInfo:
    """Возвращает описание признака или бросает UnknownFeatureError."""
    if not 0 <= feature_id < len(FEATURE_NAMES):
        raise UnknownFeatureError(
            f"feature_id={feature_id} вне диапазона 0..{len(FEATURE_NAMES) - 1}"
        )
    return FeatureInfo(
        id=feature_id,
        name=FEATURE_NAMES[feature_id],
        title=FEATURE_TITLES[feature_id],
        description=FEATURE_DESCRIPTIONS[feature_id],
        layers=STEERING_LAYERS,
        recommended_strengths=RECOMMENDED_STRENGTHS,
        default_strength=DEFAULT_STRENGTH,
        examples=(FEATURE_EXAMPLES[feature_id],),
    )


def list_features() -> list[FeatureInfo]:
    """Все признаки каталога."""
    return [get_feature(i) for i in range(len(FEATURE_NAMES))]


def is_feature_compatible(model_name: str, feature_id: int) -> bool:
    """Совместимы ли модель и признак (слои признака есть у модели)."""
    try:
        model = get_model(model_name)
        feature = get_feature(feature_id)
    except (UnsupportedModelError, UnknownFeatureError):
        return False
    return set(feature.layers).issubset(model.steering_layers)
