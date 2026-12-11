# Requirements — MVP scope (OZON Антифрод)

Статус: MVP scope зафиксирован Product Owner в рамках issue #30 по milestone-плану M1–M6 и замороженным контрактам ([Feature Contract v1.1](FEATURE_CONTRACT.md), [API Contract v0.1](api_contract.md), [`docs/constraints.md`](constraints.md)). Документ фиксирует **состав** MVP и границы; фактическая готовность пунктов — на доске [Ozon_antifraud](https://github.com/orgs/XpycTeam-Inc/projects/1) и в milestone DoD, здесь статусы реализации не дублируются, чтобы не расходиться с доской. Допущения — в [assumptions.md](assumptions.md), метрики приёмки — в [metrics.md](metrics.md), схемы данных — в [data_dictionary.md](data_dictionary.md).

## 1. Цель MVP

Демонстрационный MVP на синтетических данных: трёхуровневый пайплайн `rules → ML (multiclass, 6 классов) → anomaly`, который по заказу возвращает решение `review`/`pass` с типом схемы, приоритетом, вероятностями по 6 классам и читаемыми причинами, а ревьюер разбирает очередь в дашборде и сохраняет разметку (включая `fault_side`) обратно в систему. MVP собирается и запускается одной командой `docker compose up` (API + дашборд) и доводится до демо через feature freeze (M6).

## 2. Входит в MVP

### 2.1 Данные и контракт признаков

- **R-01.** Ровно 19 PIT-признаков Feature Contract v1.1 (`FEATURE_COLUMNS`), единый модуль `src/data/feature_engineering.py` для обучения и инференса (без training-serving skew), страж контракта тестом `tests/test_feature_contract.py` (M2–M3, issue #28).
- **R-02.** Синтетический генератор с 6 классами, историей заказов и PVZ-кейсами, открывающимися до следующего заказа; финальный датасет заморожен и версионируется (M3/M5, issues #19, #35).
- **R-03.** Только `ip_hash`/`device_hash`; запрещённые признаки (регион, час/день недели, отзывы, рейтинг, raw IP/device, target-колонки) отсутствуют (constraints, [assumptions A-18/A-19](assumptions.md)).

### 2.2 ML и правила

- **R-04.** Baseline multiclass-модели LR, RF, LightGBM по конфигам `configs/model_*.yaml`, обучение на 19 признаках с хронологическим `time_split`, без SMOTE; артефакты и `*_metrics.json` в `artifacts/` (M3, issue #22).
- **R-05.** `ModelPredictor`: `probability = 1 - P(normal)`; при `review` — argmax только среди 5 fraud-классов, `scheme_type` обязателен, `priority` из маппинга классов; `AnomalyDetector`: `anomaly_score` в `[0, 1]`, `scheme_type` не задаётся (M3, issue #21).
- **R-06.** Rule engine v0: правило `repeat_after_ban` на полях контракта v1.1 (M3, issue #23).
- **R-07.** SHAP-объяснимость (M5, issue #36): Top-3–5 причин предсказанного fraud-класса в `reasons` с реальными значениями признаков и человеческими нормами в `norm`. До SHAP причины ML-слоя — контрактная заглушка (контракт predict-тестов это допускает).

### 2.3 API

- **R-08.** `GET /health` (статус + версии артефактов), `POST /predict` (6 вероятностей, решение, приоритет из результата ML — без хардкода, issue #24), очередь `GET /queue`, `POST /review` с сохранением `verdict`/`fault_side`/`scheme_type` и `GET /review/history` (M2 moki → M4 боевые артефакты, issues #14, #32).
- **R-09.** Слияние слоёв `rules > ml > anomaly`; `fault_side ∈ {pvz, seller}` из `POST /review` не портит клиентские метрики (A-16).
- **R-10.** Реальные `ModelPredictor` и `AnomalyDetector` в `/predict` (убрать моки признаков и аномалий), признаки — только через общий `feature_engineering` (M4, issue #32).

### 2.4 Дашборд (Streamlit)

- **R-11.** Очередь `/queue`: таблица заказов с `scheme_type`, `priority`, `probability`, `class_probabilities`; форма `/review` (`verdict`, `fault_side`, `scheme_type`) — сначала mock API (M2, issue #26), затем реальный API (M4, issue #33).
- **R-12.** Страница метрик из артефактов: `macro_precision`, `precision@K`, per-class precision по 6 классам (M4; определения — [metrics.md](metrics.md)).
- **R-13.** Топы схем/причин и атомарные компоненты траста списком; при `source='anomaly'` и `scheme_type=null` явно выводится «тип не определён» (M5, issue #37).
- **R-14. Единый `trust_score` в API и UI не показывается нигде** (constraints, A-25): только атомарные компоненты и `reasons`. Это требование MVP, а не пожелание интерфейса.

### 2.5 Инфраструктура и приёмка

- **R-15.** `docker compose up` поднимает API (`:8000`) и дашборд (`:8501`); CI зелёный на `dev`: `ruff check`, `pytest`, `docker compose build` (M2–M3, [test_plan.md](test_plan.md)).
- **R-16.** Сквозной E2E в Docker: `compose up → /health → /predict → /review → dashboard` (M4, issue #34); leakage/rule/anomaly/unit-тесты (M3, issue #29).
- **R-17.** Калибровка на validation под `precision@K` (top 5%), артефакты порога/метрик для дашборда и финальной приёмки (M4–M5, issues #31, #38).
- **R-18.** Feature freeze, влитие зелёного `dev → main`, `docs/demo_script.md` и полный прогон демо без ошибок (M6, issue #39).

## 3. Не входит в MVP

- Бинарный классификатор fraud/not_fraud в любом виде (нарушение constraints, провал защиты).
- Единый числовой `trust_score` (в API, UI и признаках; `repeat_after_ban_flag` как признак — тоже нет, это leakage по контракту).
- Raw IP/device, регион, час/день недели заказа, отзывы, явный рейтинг — ни как признаки, ни как вход генератора.
- Боевые данные и интеграция с реальным контуром Ozon, авторизация/роли доступа, уведомления ревьюеров, онлайн-дообучение на разметке `/review` — за рамками MVP-демо на синтетике; разметка сохраняется (SQLite в M3), но модели в рантайме не переобучаются.
- SMOTE и случайный (не хронологический) сплит; подбор порога по test.
- Выдуманный `scheme_type` для anomaly-слоя и показ fraud-класса при `pass`.

## 4. Нефункциональные требования

- **NF-01. Анти-leakage:** `event_time < T` для всех событий; события после `T` не меняют ни один признак (проверяется PIT-тестом).
- **NF-02. Воспроизводимость:** обучение детерминировано конфигами `configs/model_*.yaml` (seed/`random_state` 42 в генераторах и моделях), версии артефактов (`model_version`, `feature_version`, `class_mapping_version`) присутствуют в ответах API.
- **NF-03. Качество по precision:** приёмка моделей и порога — по [metrics.md](metrics.md) (`macro_precision` + per-class + `precision@K` на validation); числовые ворота качества этим scope не задаются и фиксируются PO/TL отдельным решением до M5-приёмки.
- **NF-04. Контрактная дисциплина:** изменения Feature/API контрактов — только PR с DE+ML+тимлид и bump версии; код, тесты и документация меняются в одном PR (правило синхронизации Feature Contract).
- **NF-05. Наблюдаемость для демо:** единый сценарий запуска и проверки — `docker compose up`, `/health`, E2E-тест #34; README содержит команды запуска API без Docker и дашборда.

## 5. Критерии приёмки MVP (сводно по milestone)

MVP считается собранным, когда одновременно истинны DoD M3–M6:

1. `docker compose up` поднимает API и дашборд; E2E `health → predict → review → dashboard` проходит без моков на пути `/predict` (признаки через общий модуль, реальные модель и детектор аномалий).
2. `features.parquet` = ровно 19 колонок v1.1; leakage в признаках 14–16 устранён; тесты `test_leakage`/`test_rules`/`test_anomaly`/`test_model` зелёные; страж контракта зелёный в CI.
3. Baseline LR/RF/LightGBM обучены на `time_split`, отчёты `*_metrics.json` содержат `macro_precision` и per-class precision по 6 классам; порог подобран на validation под `precision@K` (top 5%).
4. Дашборд отображает очередь, форму review и страницу метрик; для `source='anomaly'` показан «тип не определён»; `trust_score` отсутствует в API/UI.
5. SHAP отдаёт Top-3–5 причин по предсказанному fraud-классу с человеческими нормами.
6. Объявлен feature freeze: `dev → main` при зелёном CI, готов `demo_script.md`, прогон демо по сценарию без ошибок.

## Changelog

- **2026-12-09** (issue #30): MVP scope зафиксирован (R-01…R-18) по milestone M1–M6, constraints и контрактам v1.1/v0.1; явно вынесен запрет единого `trust_score` (R-14).
