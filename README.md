# SAE Steering: интерпретируемое управление поведением LLM через разреженные признаки

## Команда

- Баранник Никита Павлович
- Епифанов Артём Михайлович
- Рябов Олег Владиславович

Куратор: Родионов Никита

## План работы

| Этап | Содержание | Дедлайн |
|---|---|---|
| 1. Старт и планирование | Тема, команда, репозиторий | 6 окт |
| 2. Литература и данные | Изучение базовых работ по SAE и стирингу. Выбор модели и готовых SAE. Извлечение активаций из residual stream. Сбор контрастных наборов промптов под выбранные концепты, первичный анализ активаций SAE | 27 окт |
| 3. Отбор признаков и первые интервенции | Поиск признаков, связанных с концептом: разница средних активаций, классификаторы. Первые эксперименты с усилением и подавлением признаков | 27 ноя |
| 4. Сервис | Бэкенд на FastAPI: инференс модели с SAE-интервенциями. Фронтенд на Gradio: признаки по токенам промпта, генерация со стирингом | 15 дек |
| Промежуточная защита | Доклад о проделанной работе и планах на второй семестр | 10-15 янв |
| 5. Развитие отбора признаков | Автоинтерпретация признаков с помощью LLM. Зависимость признаков от слоя. Расширение набора концептов. Вкладка feature explorer в сервисе | 15 мар |
| 6. Свипы и оценка интервенций | Свипы по слоям, признакам и силе интервенции. Бейзлайны: без интервенции, случайные признаки, случайные направления декодера. Метрики: KL, latency, fluency, деградация на стандартных бенчмарках. Страница свипов в сервисе. Перенос на вторую модель | 5 мая |
| 7. Финальные доработки | Логирование в MLflow / W&B (признак, слой, датасеты, наборы промптов). Воспроизводимость экспериментов. Triton для инференса. Анализ ошибок и устойчивости | - |
| Итоговая защита | Доклад о проделанной за год работе и результатах | 13-20 июн |

## Литература

- [Sparse Autoencoders Find Highly Interpretable Features in Language Models](https://arxiv.org/abs/2309.08600)
- [Scaling and Evaluating Sparse Autoencoders](https://arxiv.org/abs/2406.04093)

## Сервис (чекпоинт 4)

Интерактивное приложение для управления поведением Qwen3-1.7B с помощью SAE steering, сравнения генераций и оценки их характеристик.

**Стек:** FastAPI, Gradio, PostgreSQL, SQLAlchemy, Alembic, PyTorch.

[Описание сервиса, архитектуры и выполнения требований чекпоинта](docs/service.md).

```mermaid
flowchart LR
    Gradio --> FastAPI
    FastAPI --> PostgreSQL
    FastAPI --> Qwen[Qwen + S3AE]
```

### Демонстрация

![Сравнение ответов Qwen со steering и без него, эксперимент с разной силой steering и история запросов в Gradio](docs/demo.gif)

### Запуск

Установите Docker Compose и Python 3, затем выполните из корня репозитория:

```bash
bash scripts/start.sh
```

Скрипт создаёт `.env` со случайными секретами при первом запуске, собирает образ и поднимает контейнеры. Миграции применяются автоматически. Данные и веса моделей сохраняются в Docker volumes.

- Gradio: http://localhost:7860
- Swagger: http://localhost:8000/docs

В Docker используется CPU. При наличии локального кэша моделей можно запустить сервис без повторной загрузки весов:

```bash
SAE_HF_CACHE="$PWD/.cache/huggingface" HF_HUB_OFFLINE=1 bash scripts/start.sh
```

### Пример API

Регистрация и получение токена:

```bash
curl http://localhost:8000/auth/register \
  --json '{"username":"demo_user","password":"demo-password-123"}'

TOKEN=$(curl -fsS http://localhost:8000/auth/token \
  -d 'username=demo_user&password=demo-password-123' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["access_token"])')
```

Генерация со steering:

```bash
curl http://localhost:8000/forward \
  -H "Authorization: Bearer $TOKEN" \
  --json '{
    "prompt": "Опиши утро в парке",
    "steering": {
      "feature_id": 8,
      "strength": 0.16,
      "layers": [4, 10, 15, 21]
    }
  }'
```

### Тестирование

Подготовьте Python-окружение (Python 3.11+) и отдельную тестовую базу `sae_test` (создаётся один раз). PostgreSQL должен быть запущен.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[ui,dev]'
docker compose exec -T db createdb -U sae sae_test
SAE_DB_NAME=sae_test alembic upgrade head
```

Проверки:

```bash
ruff check .
mypy app
pytest
```

Дополнительный прогон на настоящей модели:

```bash
HF_HOME="$PWD/.cache/huggingface" SAE_RUN_REAL_TESTS=1 pytest tests/ml/test_engine_real.py
```
