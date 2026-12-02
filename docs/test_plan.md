# Test Plan — OZON Антифрод и аномалии заказов

**Связанные контракты:** Feature Contract `v1.1` · API Contract `v0.1`  
**Цель:** гарантировать корректность 6-классовой классификации, отсутствие утечек данных (`data leakage`), соблюдение контрактов API и работоспособность системы в Docker.

---

## 1. Главные инварианты (критерии провала защиты)

Любое нарушение пунктов ниже считается критическим дефектом (`blocker`):
1. **Запрет бинарной модели:** модель и API обязаны возвращать 6 классов (`normal`, `repeat_after_ban`, `empty_parcel`, `parcel_substitution`, `serial_refusal_nonbuyout`, `other_fraud`), `len(class_probabilities) == 6`.
2. **Запрет data leakage (Point-in-Time):** признаки считаются строго по событиям до момента заказа (`event_time < T`). События после `T` не должны менять значения признаков.
3. **Нет target-полей и запрещённых колонок в признаках:** в `X` и `features.parquet` запрещены `scheme_type`, `final_verdict`, `resolved_at`, `label_*`, `is_fraud`, `repeat_after_ban_flag`, `trust_score`, регион доставки, час/день недели заказа, отзывы, явный рейтинг, raw IP/device.
4. **Только хэши:** в признаках и API используются только `ip_hash` и `device_hash`.
5. **Логика `fault_side`:** возвраты/кейсы с `fault_side IN ('pvz', 'seller')` не снижают `buyout_rate_smoothed` и клиентские счётчики.
6. **Аномалии без выдумывания схемы:** при `source = "anomaly"` поле `scheme_type` строго `null`.
7. **Нет единого `trust_score`:** в API и дашборде выводятся только атомарные компоненты и причины (`reasons`).

---

## 2. Матрица тест-кейсов и тестовые файлы

### А. Multiclass и ML-инференс
- **Файлы:** `tests/test_multiclass_contract.py`, `tests/test_model.py` *(реализовано)*
- **Проверки:**
  - `NUM_CLASSES == 6`, присутствуют все канонические классы (`normal` и 5 fraud-схем).
  - `time_split`: строгая сортировка по дате заказа без перемешивания (train < val < test по времени).
  - `ModelPredictor`:
    - `probability == 1 - P(normal)`;
    - при `decision == "pass"` (или `probability < threshold`) `scheme_type is None`, `priority == "none"`, `reasons == []`;
    - при `decision == "review"` выбирается fraud-класс (исключая `normal`), выставляется корректный `priority` и заполняются `reasons`;
    - присутствуют версии артефактов (`model_version`, `feature_version`, `class_mapping_version`).
  - `predict_ml`: корректный 6-классовый fallback при отсутствии артефактов и при несовпадении числа признаков; кеширование модели.

### Б. Страж контракта признаков (`v1.1`) и анти-leakage
- **Файлы:** `tests/test_feature_contract.py` (`#28`), `tests/test_leakage.py` (`#29`), `tests/test_trust_pvz.py`
- **Проверки:**
  - `FEATURE_COLUMNS` и `features.parquet` содержат ровно 19 канонических колонок без лишних и недостающих.
  - Типы признаков соответствуют контракту (`int`, `float`, бинарные флаги `0/1`).
  - Отсутствуют `NaN`; для `days_since_own_ban` и `days_since_related_ban` при отсутствии банов возвращается sentinel `9999`.
  - **PIT-тест:** добавление заказов, банов, ПВЗ-кейсов, IP/device событий с `event_time > T` не меняет ни один из 19 признаков заказа на момент `T`.
  - **Fault-side тест:** инциденты с `fault_side = 'pvz'` или `'seller'` не увеличивают клиентские счётчики и не портят `buyout_rate_smoothed`.
  - Признаки 14–16 не читают будущие значения `accounts['scheme_type']`.

### В. Правила и детектор аномалий
- **Файлы:** `tests/test_rules.py` (`#29`), `tests/test_anomaly.py` (`#29`)
- **Проверки:**
  - `evaluate_rules`: правило `repeat_after_ban` срабатывает на полях контракта `v1.1`, возвращает `decision = "review"`, `source = "rules"`, `priority = "high"`, `scheme_type = "repeat_after_ban"` и заполненные `reasons`.
  - `AnomalyDetector`: `fit`, `predict`, `anomaly_score` нормализован в `[0, 1]`, при срабатывании `source = "anomaly"` поле `scheme_type` остаётся `None`.
  - Приоритет объединения слоёв: `rules > ml > anomaly`.

### Г. API-контракт и поток ревью
- **Файлы:** `tests/test_api_contract.py`, `tests/test_review_flow.py` *(база реализована)*
- **Проверки:**
  - `GET /health` → `200`, возвращает `status: "ok"` и версии артефактов.
  - `POST /predict` с валидным `order_id` → `200`, `decision in {"review", "pass"}`, `len(class_probabilities) == 6`.
  - `POST /predict` с пустым/отсутствующим `order_id` → `422`.
  - `POST /predict` с несуществующим `order_id` (после подключения хранилища) → `404`.
  - `POST /review` → `200` (`status: "saved"`), корректное сохранение `verdict`, `fault_side`, `scheme_type` в БД и чтение через `GET /review/history`.

### Д. Сквозной E2E-тест в Docker
- **Файл:** `tests/test_docker_e2e.py` (`#34`)
- **Проверки:**
  - Поднятие стека (`docker compose up -d`).
  - Ожидание `200 OK` на `GET /health`.
  - Проверка полного сценария: `POST /predict` → `POST /review` → `GET /review/history` → доступность UI дашборда (`:8501`).

---

## 3. Порядок запуска и критерий прохождения

Перед каждым PR обязательно выполняются локально и в CI:
```bash
ruff check src/ scripts/ tests/
pytest tests/ -v
docker compose build
```
*(или одной командой `make check && make build`).*
