"""Gradio frontend using the FastAPI HTTP endpoints."""

from __future__ import annotations

import os

import gradio as gr
import pandas as pd

from app.contracts import ExperimentRequest, ExperimentResult, GenerationRequest, SteeringConfig
from app.ui_client import BackendClient, BackendError


def require_token(token: str | None) -> str:
    if not token:
        raise gr.Error("Сначала войдите в сервис")
    return token


def empty_chart() -> pd.DataFrame:
    return pd.DataFrame(columns=["Конфигурация", "Positive Rate, %"])


def create_demo(api: BackendClient) -> gr.Blocks:
    model_catalog = api.models()
    model_info = model_catalog[0]
    feature_catalog = api.features(model_info.name)
    feature_names = {feature.id: feature.name for feature in feature_catalog}
    default_feature = next((feature for feature in feature_catalog if feature.id == 8), feature_catalog[0])
    models = [model.name for model in model_catalog]
    features = [(feature.name, feature.id) for feature in feature_catalog]

    def configuration_name(steering: SteeringConfig | None) -> str:
        if steering is None:
            return "Baseline"
        return f"{feature_names.get(steering.feature_id, str(steering.feature_id))} | strength={steering.strength:g}"

    def register(username: str, password: str) -> str:
        try:
            user = api.register(username, password)
            return f"Пользователь {user.username} зарегистрирован. Выполните вход."
        except BackendError as exc:
            raise gr.Error(str(exc)) from exc

    def login(username: str, password: str) -> tuple[object, ...]:
        try:
            token = api.login(username, password).access_token
        except BackendError as exc:
            raise gr.Error(str(exc)) from exc
        return (
            token, f"Вы вошли как {username}", "", gr.update(visible=True),
            None, "", "", "", [], [], empty_chart(), [], {}, "", [], None,
        )

    def logout() -> tuple[object, ...]:
        return (
            None, "Вы вышли из сервиса", "", gr.update(visible=False),
            None, "", "", "", [], [], empty_chart(), [], {}, "", [], None,
        )

    def compare(
        token: str | None, model: str, prompt: str, feature: int,
        layers: list[int], strength: float, max_tokens: int,
    ) -> tuple[str, str]:
        access_token = require_token(token)
        try:
            steering = SteeringConfig(feature_id=feature, layers=layers, strength=strength)
            request = GenerationRequest(
                model_name=model, prompt=prompt, max_new_tokens=max_tokens
            )
            baseline = api.generate(access_token, request)
            steered = api.generate(access_token, request.model_copy(update={"steering": steering}))
            return baseline.generated_text, steered.generated_text
        except (ValueError, BackendError) as exc:
            raise gr.Error(str(exc)) from exc

    def submit_experiment(
        token: str | None, model: str, prompts: str, feature: int, layers: list[int],
        strengths: str, max_tokens: int, include_baseline: bool,
    ) -> tuple[int, str, list[list[object]], list[list[object]], pd.DataFrame]:
        access_token = require_token(token)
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
            job = api.submit(access_token, request)
        except (ValueError, BackendError) as exc:
            raise gr.Error(str(exc)) from exc
        return job.id, f"Эксперимент #{job.id}: {job.status}", [], [], empty_chart()

    def render_result(
        result: ExperimentResult,
    ) -> tuple[list[list[object]], list[list[object]], pd.DataFrame]:
        summary: list[list[object]] = []
        chart: list[dict[str, object]] = []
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

    def poll_experiment(token: str | None, job_id: int | None) -> tuple[object, ...]:
        if not token or job_id is None:
            return (gr.skip(),) * 5
        try:
            job = api.experiment(token, job_id)
        except BackendError as exc:
            return None, str(exc), gr.skip(), gr.skip(), gr.skip()
        message = f"Эксперимент #{job.id}: {job.status}"
        if job.status == "failed":
            return None, f"{message}. {job.error or ''}", [], [], empty_chart()
        if job.result is None:
            return job_id, message, gr.skip(), gr.skip(), gr.skip()
        summary, items, plot_data = render_result(job.result)
        return None, message, summary, items, plot_data

    def load_experiment(token: str | None, experiment_id: float | None) -> tuple[object, ...]:
        require_token(token)
        if experiment_id is None or experiment_id <= 0 or int(experiment_id) != experiment_id:
            raise gr.Error("Введите ID эксперимента")
        result = poll_experiment(token, int(experiment_id))
        if isinstance(result[0], int):
            return result[0], result[1], [], [], empty_chart()
        return result

    def refresh_experiments(token: str | None) -> list[list[object]]:
        try:
            page = api.experiments(require_token(token))
        except BackendError as exc:
            raise gr.Error(str(exc)) from exc
        return [
            [job.id, job.status, job.created_at.isoformat(), job.error]
            for job in page.items
        ]

    def refresh_history(token: str | None, offset: int = 0) -> tuple[list[list[object]], dict[str, object], str]:
        access_token = require_token(token)
        try:
            page = api.history(access_token, limit=50, offset=int(offset))
            stats = api.stats(access_token)
        except BackendError as exc:
            raise gr.Error(str(exc)) from exc
        rows: list[list[object]] = [
            [
                row.id, row.created_at.isoformat(), configuration_name(row.request.steering),
                row.request.prompt, row.result.generated_text if row.result else row.error,
                row.status, round(row.latency_ms, 2),
            ]
            for row in page.items
        ]
        return rows, stats.model_dump(mode="json"), f"Всего записей: {page.total}"

    def clear_history(token: str | None) -> tuple[list[list[object]], dict[str, object], str]:
        access_token = require_token(token)
        try:
            api.clear_history(access_token)
        except BackendError as exc:
            raise gr.Error(str(exc)) from exc
        return refresh_history(access_token)

    with gr.Blocks(title="SAE Steering", analytics_enabled=False) as demo:
        gr.Markdown("# SAE Steering")
        token = gr.State(None)
        job_id = gr.State(None)
        with gr.Row():
            username = gr.Textbox(label="Имя пользователя")
            password = gr.Textbox(label="Пароль", type="password")
        with gr.Row():
            register_button = gr.Button("Регистрация")
            login_button = gr.Button("Войти", variant="primary")
            logout_button = gr.Button("Выйти")
        auth_status = gr.Markdown("Войдите в сервис")

        with gr.Tabs(visible=False) as tabs:
            with gr.Tab("Генерация"):
                with gr.Row():
                    model = gr.Dropdown(models, value=model_info.name, label="Модель")
                    feature = gr.Dropdown(features, value=default_feature.id, label="Признак S3AE")
                layers = gr.CheckboxGroup(
                    list(model_info.steering_layers), value=list(model_info.steering_layers), label="Слои"
                )
                strength = gr.Slider(
                    -1.0, 1.0, value=default_feature.default_strength, step=0.01, label="Сила steering"
                )
                max_tokens = gr.Slider(
                    1, model_info.max_new_tokens_limit, value=model_info.default_max_new_tokens,
                    step=1, label="Максимум новых токенов",
                )
                prompt = gr.Textbox(label="Промпт", lines=3, value=default_feature.examples[0])
                generate = gr.Button("Сравнить ответы", variant="primary")
                with gr.Row():
                    baseline = gr.Textbox(label="Baseline", lines=8, interactive=False)
                    steered = gr.Textbox(label="Steering", lines=8, interactive=False)
                generate.click(
                    compare, [token, model, prompt, feature, layers, strength, max_tokens],
                    [baseline, steered], api_name="compare",
                )

            with gr.Tab("Эксперименты"):
                with gr.Row():
                    exp_model = gr.Dropdown(models, value=model_info.name, label="Модель")
                    exp_feature = gr.Dropdown(features, value=default_feature.id, label="Признак S3AE")
                exp_layers = gr.CheckboxGroup(
                    list(model_info.steering_layers), value=list(model_info.steering_layers), label="Слои"
                )
                strengths = gr.Textbox(
                    label="Значения силы (через запятую)",
                    value=", ".join(map(str, default_feature.recommended_strengths)),
                )
                prompts = gr.Textbox(
                    label="Промпты (по одному на строку)", lines=5,
                    value=("Опиши утро в небольшой пекарне перед открытием.\n"
                           "Опиши атмосферу вечернего рынка в небольшом городе."),
                )
                exp_max_tokens = gr.Slider(
                    1, model_info.max_new_tokens_limit, value=model_info.default_max_new_tokens,
                    step=1, label="Максимум новых токенов",
                )
                include_baseline = gr.Checkbox(value=True, label="Включить baseline")
                run = gr.Button("Запустить эксперимент", variant="primary")
                job_status = gr.Markdown()
                summary = gr.Dataframe(
                    headers=[
                        "Конфигурация", "Ответов", "Positive Rate, %", "Среднее токенов",
                        "Среднее время, мс", "Токенов/с", "Пустых, %",
                    ],
                    datatype=["str", "number", "number", "number", "number", "number", "number"],
                    label="Метрики", interactive=False,
                )
                gr.Markdown("Positive Rate характеризует тональность русскоязычных ответов.")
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
                    submit_experiment,
                    [token, exp_model, prompts, exp_feature, exp_layers, strengths,
                     exp_max_tokens, include_baseline],
                    [job_id, job_status, summary, items, plot], api_name="submit_experiment",
                )
                timer = gr.Timer(2.0)
                timer.tick(
                    poll_experiment, [token, job_id],
                    [job_id, job_status, summary, items, plot], api_name="poll_experiment", queue=False,
                )
                gr.Markdown("### Мои эксперименты")
                list_button = gr.Button("Обновить список")
                experiment_table = gr.Dataframe(
                    headers=["ID", "Статус", "Создан", "Ошибка"], interactive=False,
                )
                list_button.click(refresh_experiments, [token], [experiment_table], api_name="experiments")
                selected_experiment = gr.Number(label="ID эксперимента", precision=0)
                load_button = gr.Button("Показать результат")
                load_button.click(
                    load_experiment, [token, selected_experiment],
                    [job_id, job_status, summary, items, plot], api_name="load_experiment",
                )

            with gr.Tab("История и статистика"):
                with gr.Row():
                    history_offset = gr.Number(label="Смещение", value=0, precision=0, minimum=0)
                    refresh = gr.Button("Обновить", variant="primary")
                    delete = gr.Button("Удалить мою историю")
                count = gr.Markdown()
                history_table = gr.Dataframe(
                    headers=["ID", "Создан", "Конфигурация", "Промпт", "Ответ", "Статус", "Latency, мс"],
                    interactive=False, wrap=True,
                )
                stats_view = gr.JSON(label="Статистика")
                refresh.click(
                    refresh_history, [token, history_offset], [history_table, stats_view, count],
                    api_name="history",
                )
                delete.click(
                    clear_history, [token], [history_table, stats_view, count], api_name="clear_history"
                )

        auth_outputs = [
            token, auth_status, password, tabs, job_id, job_status, baseline, steered,
            summary, items, plot, history_table, stats_view, count,
            experiment_table, selected_experiment,
        ]
        register_button.click(register, [username, password], [auth_status], api_name="register")
        login_button.click(login, [username, password], auth_outputs, api_name="login")
        logout_button.click(logout, [], auth_outputs, api_name="logout")

    return demo


def main() -> None:
    api = BackendClient(os.environ.get("SAE_BACKEND_URL", "http://127.0.0.1:8000"))
    try:
        create_demo(api).queue().launch(
            server_name=os.environ.get("SAE_UI_HOST", "127.0.0.1"),
            server_port=7860,
        )
    finally:
        api.close()


if __name__ == "__main__":
    main()
