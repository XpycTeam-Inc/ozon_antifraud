# Deployment — запуск и окружение

Актуально для демо-сборки M6 (feature freeze): после влития в `main` сервис не меняется, только багфиксы через тимлида. Сценарий показа — [demo_script.md](demo_script.md).

## Сервисы

| Сервис | Образ | Порт | Что внутри |
|---|---|---|---|
| `api` | `docker/Dockerfile.api` | 8000 | FastAPI (`uvicorn src.api.main:app`), правила → ML → аномалии |
| `dashboard` | `docker/Dockerfile.dashboard` | 8501 | Streamlit-дашборд: очередь, разметка, метрики |

Оба сервиса монтируют с хоста: api — `src/`, `configs/` и `artifacts/` (read-only; там живут обученные модели, `threshold.json` и метрики — в git их нет), dashboard — `dashboard/` и `artifacts/` (read-only, для страницы метрик).

## Запуск через Docker (основной путь)

Требуется Docker с compose v2.

```bash
make build   # docker compose build
make up      # docker compose up -d
curl http://localhost:8000/health
make down    # docker compose down
```

Проверка после подъёма: `/health` отдаёт `status: "ok"`, дашборд открывается на http://localhost:8501. Полный цикл (predict → review → dashboard) — сценарий в [demo_script.md](demo_script.md) и тест `tests/test_docker_e2e.py` (`RUN_DOCKER_E2E=1 pytest tests/test_docker_e2e.py -v`).

## Данные и артефакты перед запуском

В git артефактов нет (`.gitignore`: `*.parquet`, `*.joblib`, содержимое `artifacts/*`). На чистой машине перед демо:

```bash
pip install -e ".[dev]"
python scripts/freeze_dataset.py       # data/processed/features_final.parquet + labels_final.parquet
python scripts/calibrate_threshold.py  # artifacts/models/*.joblib, artifacts/metrics/*.json, threshold.json
```

Без этих шагов API стартует и на mock fallback (6 вероятностей), но настоящих предсказаний не даст. `threshold.json` без калибровки отсутствует — тогда порог дефолтный 0.7 из `src/models/predict.py`. Разметка `/review` в compose живёт внутри контейнера api (каталог `data/reviews` создаётся на старте); `docker compose down -v` её сбрасывает. При локальном запуске без Docker база лежит в `data/reviews/reviews.db` на хосте.

## Запуск без Docker (разработка)

```bash
pip install -e ".[dev]"
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
python scripts/run_dashboard.py   # дашборд на :8501
```

## Переменные окружения

| Переменная | Где используется | Значение в compose / по умолчанию |
|---|---|---|
| `API_URL` | дашборд → API | compose: `http://api:8000`; без Docker: `http://localhost:8000` |
| `METRICS_DIR` | страница метрик дашборда | по умолчанию `artifacts/metrics` |
| `PYTHONPATH` | api и dashboard контейнеры | `/app` (выставлен в compose) |
| `API_HOST`, `API_PORT` | `src/config.py` (локальный запуск) | `0.0.0.0` / `8000` |
| `MODEL_VERSION`, `FEATURES_VERSION` | `/health` и ответы API | `model-v1` / `features-v1` (дефолты конфига; версия контракта признаков — `FEATURE_VERSION` в `src/core/versions.py`) |
| `MODEL_PATH` | `src/config.py` | `artifacts/models/model.pkl` (реестр моделей при этом смотрит в `artifacts/models/` по `*_metrics.json`) |

## Остановка и очистка

```bash
docker compose down      # остановить, данные внутри контейнеров сохранить
docker compose down -v   # остановить и снести volumes (разметка в контейнере api пропадёт)
```
