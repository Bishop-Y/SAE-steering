"""Минимальный интерфейс Gradio для генерации и экспериментов (EXP-04)."""

from __future__ import annotations

import gradio as gr
import pandas as pd

from app.contracts import (
    ExperimentRequest,
    ExperimentRunner,
    GenerationRequest,
    Generator,
    SteeringConfig,
)
from app.ml.catalog import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MODEL_NAME,
    DEFAULT_STRENGTH,
    MAX_NEW_TOKENS_LIMIT,
    RECOMMENDED_STRENGTHS,
    STEERING_LAYERS,
    SUPPORTED_MODELS,
    get_feature,
    list_features,
)
from app.ml.engine import MAX_ABS_STRENGTH
from app.ml.exceptions import SteeringEngineError
from app.ml.experiments import validate_steering


def configuration_name(steering: SteeringConfig | None) -> str:
    if steering is None:
        return "Baseline"
    return f"{get_feature(steering.feature_id).name} | strength={steering.strength:g}"


def create_demo(generator: Generator, runner: ExperimentRunner) -> gr.Blocks:
    """Создаёт UI поверх контрактов генерации и экспериментов."""
    def compare(
        model: str, prompt: str, feature: int, layers: list[int],
        strength: float, max_tokens: int,
    ) -> tuple[str, str]:
        try:
            steering = SteeringConfig(
                feature_id=feature, layers=layers, strength=strength
            )
            validate_steering(model, steering)
            request = GenerationRequest(
                model_name=model, prompt=prompt, max_new_tokens=max_tokens
            )
            baseline = generator.generate(request)
            steered = generator.generate(
                request.model_copy(update={"steering": steering})
            )
            return baseline.generated_text, steered.generated_text
        except (ValueError, SteeringEngineError) as exc:
            raise gr.Error(str(exc)) from exc

    def experiment(
        model: str, prompts: str, feature: int, layers: list[int],
        strengths: str, max_tokens: int, include_baseline: bool,
    ) -> tuple[list[list[object]], list[list[object]], pd.DataFrame]:
        try:
            values = [float(value.strip()) for value in strengths.split(",")]
            request = ExperimentRequest(
                model_name=model,
                prompts=[line.strip() for line in prompts.splitlines() if line.strip()],
                configurations=[
                    SteeringConfig(feature_id=feature, layers=layers, strength=value)
                    for value in values
                ],
                max_new_tokens=max_tokens,
                include_baseline=include_baseline,
            )
            result = runner.run(request)
        except (ValueError, SteeringEngineError) as exc:
            raise gr.Error(str(exc)) from exc

        summary: list[list[object]] = []
        chart = []
        for index, row in enumerate(result.summary):
            label = configuration_name(row.steering)
            metrics = row.metrics
            positive = metrics.positive_rate
            empty = metrics.empty_response_rate
            speed = metrics.tokens_per_second
            positive_pct = round(positive * 100, 2) if positive is not None else None
            summary.append([
                label,
                metrics.total_generations,
                positive_pct,
                round(metrics.mean_generated_tokens, 2),
                round(metrics.mean_inference_time_ms, 2),
                round(speed, 2) if speed is not None else None,
                round(empty * 100, 2) if empty is not None else None,
            ])
            chart.append({
                "Конфигурация": f"{index + 1}. {label}",
                "Positive Rate, %": positive_pct,
            })
        items: list[list[object]] = [
            [configuration_name(item.request.steering), item.request.prompt,
             item.result.generated_text, item.sentiment, item.positive_score]
            for item in result.items
        ]
        return summary, items, pd.DataFrame(chart)

    models = [model.name for model in SUPPORTED_MODELS]
    features = [(feature.name, feature.id) for feature in list_features()]

    with gr.Blocks(title="SAE Steering") as demo:
        gr.Markdown("# SAE Steering")
        with gr.Tab("Генерация"):
            with gr.Row():
                model = gr.Dropdown(models, value=DEFAULT_MODEL_NAME, label="Модель")
                feature = gr.Dropdown(features, value=8, label="Признак S3AE")
            layers = gr.CheckboxGroup(
                list(STEERING_LAYERS), value=list(STEERING_LAYERS), label="Слои"
            )
            strength = gr.Slider(
                -MAX_ABS_STRENGTH, MAX_ABS_STRENGTH, value=DEFAULT_STRENGTH,
                step=0.01, label="Сила steering",
            )
            max_tokens = gr.Slider(
                1, MAX_NEW_TOKENS_LIMIT, value=DEFAULT_MAX_NEW_TOKENS,
                step=1, label="Максимум новых токенов",
            )
            prompt = gr.Textbox(
                label="Промпт", lines=3, value=get_feature(8).examples[0]
            )
            generate = gr.Button("Сравнить ответы", variant="primary")
            with gr.Row():
                baseline = gr.Textbox(label="Baseline", lines=8, interactive=False)
                steered = gr.Textbox(label="Steering", lines=8, interactive=False)
            generate.click(
                compare, [model, prompt, feature, layers, strength, max_tokens],
                [baseline, steered], concurrency_id="inference", concurrency_limit=1,
            )

        with gr.Tab("Эксперименты"):
            with gr.Row():
                exp_model = gr.Dropdown(
                    models, value=DEFAULT_MODEL_NAME, label="Модель"
                )
                exp_feature = gr.Dropdown(features, value=8, label="Признак S3AE")
            exp_layers = gr.CheckboxGroup(
                list(STEERING_LAYERS), value=list(STEERING_LAYERS), label="Слои"
            )
            strengths = gr.Textbox(
                label="Значения силы (через запятую)",
                value=", ".join(map(str, RECOMMENDED_STRENGTHS)),
            )
            prompts = gr.Textbox(
                label="Промпты (по одному на строку)", lines=5,
                value=(
                    "Опиши утро в небольшой пекарне перед открытием.\n"
                    "Опиши атмосферу вечернего рынка в небольшом городе."
                ),
            )
            exp_max_tokens = gr.Slider(
                1, MAX_NEW_TOKENS_LIMIT, value=DEFAULT_MAX_NEW_TOKENS,
                step=1, label="Максимум новых токенов",
            )
            include_baseline = gr.Checkbox(value=True, label="Включить baseline")
            run = gr.Button("Запустить эксперимент", variant="primary")
            summary = gr.Dataframe(
                headers=[
                    "Конфигурация", "Ответов", "Positive Rate, %", "Среднее токенов",
                    "Среднее время, мс", "Токенов/с", "Пустых, %",
                ],
                datatype=[
                    "str", "number", "number", "number", "number", "number", "number"
                ],
                label="Метрики", interactive=False,
            )
            gr.Markdown(
                "Positive Rate — оценка тональности русскоязычных ответов, "
                "а не качества или выполнения запроса."
            )
            plot = gr.BarPlot(
                x="Конфигурация", y="Positive Rate, %", y_lim=[0, 100],
                title="Доля позитивных ответов",
            )
            items = gr.Dataframe(
                headers=["Конфигурация", "Промпт", "Ответ", "Сентимент", "P(positive)"],
                datatype=["str", "str", "str", "str", "number"],
                label="Ответы", interactive=False, wrap=True,
            )
            run.click(
                experiment,
                [exp_model, prompts, exp_feature, exp_layers, strengths,
                 exp_max_tokens, include_baseline],
                [summary, items, plot], concurrency_id="inference", concurrency_limit=1,
            )
    return demo


def main() -> None:
    """Автономный запуск для проверки до интеграции с FastAPI."""
    from app.ml import S3AESteeringEngine, SAEExperimentRunner

    engine = S3AESteeringEngine(verbose=True)
    engine.load()
    create_demo(engine, SAEExperimentRunner(engine)).queue().launch()


if __name__ == "__main__":
    main()
