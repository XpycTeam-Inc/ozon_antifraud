# Metrics — метрики качества MVP

Статус: определения зафиксированы Product Owner в рамках issue #30. База: [`docs/constraints.md`](constraints.md) («приоритет — precision, `precision@K` при K = top 5%; обязательны per-class метрики и macro», заморожено тимлидом), Feature Contract v1.1 (`probability = 1 - P(normal)`, подбор порогов на validation под `precision@K`), API Contract v0.1. Реализация метрик — `src/models/train.py::evaluate_model`, [`src/models/evaluate.py`](../src/models/evaluate.py), `scripts/train.py`. Этот документ определяет, **что** считать; где считать — дело ML-задач (#22 обучение, #31 калибровка, #38 финальный отчёт).

## 1. Принципы

1. **Precision — главная метрика.** Цена ложного `review` (ручной разбор чистого заказа) для продукта выше цены пропуска на этапе MVP-демо; оптимизации под recall/accuracy/F1 сами по себе не принимаются.
2. **Только multiclass-метрики.** Binary-only метрики (бинарная accuracy, бинарный ROC-AUC как критерий приёмки) не принимаются: модель возвращает 6 классов, и качество каждого класса видно только в per-class разрезе. Единственное допустимое бинарное схлопывание — внутри `precision@K` (§2.3), где оно оценивает ранжирование очереди, а не заменяет модель.
3. **Macro важнее micro/accuracy.** `macro_precision` на равных взвешивает все 6 классов, включая редкие схемы; `accuracy` на синтетике завышает «нормальный» класс (500 из 1000 аккаунтов, A-06 в [assumptions.md](assumptions.md)) и приводится только справочно.
4. **Validation — для решений, test — только для отчёта.** Выбор модели и подбор порога делаются на validation; test после этого не используется для подбора ничего. Сплит — хронологический `time_split` (по умолчанию 70/15/15, без shuffle; A-11 в [assumptions.md](assumptions.md)).

## 2. Определения

Обозначения: для класса `c` из канонических шести (`normal`, `repeat_after_ban`, `empty_parcel`, `parcel_substitution`, `serial_refusal_nonbuyout`, `other_fraud`; `src/models/class_mapping.py`) — `TP_c` число заказов с истинным и предсказанным классом `c`, `FP_c` — предсказан класс `c`, а истина другая.

### 2.1 Per-class precision

```
precision_c = TP_c / (TP_c + FP_c)
```

- Отчёт обязан содержать **все 6 значений**: `normal`, `repeat_after_ban`, `empty_parcel`, `parcel_substitution`, `serial_refusal_nonbuyout`, `other_fraud`.
- Если класс ни разу не предсказан, знаменатель 0: в соответствии с текущим кодом (`zero_division=0`) значение считается **0**, а не пропускается и не считается NaN.

### 2.2 Macro precision (главная метрика выбора модели)

```
macro_precision = mean_c(precision_c)   по всем 6 каноническим классам
```

- В коде: `precision_score(y, y_pred, average='macro', zero_division=0)` в `evaluate_model` (`src/models/train.py`); `per_class_precision` там же собирается из `classification_report` по всем классам `CLASS_MAPPING`.
- Выбор лучшей из baseline-моделей (LR/RF/LightGBM) — по `macro_precision` на validation: именно так уже делают `compare_models` (сортировка по убыванию) и `model_registry.get_best_model_name(metric='macro_precision')` (значение по умолчанию).

### 2.3 Precision@K (K = top 5%)

Очередь ревью ограничена: продукт смотрит верх рейтинга. Поэтому качество ранжирования оценивается отдельно от argmax-классификации.

```
score(order) = probability = 1 - P(normal)          # API Contract v0.1
K            = ceil(0.05 * N)                       # top 5% по score, убывание
precision@K  = |{orders из top-K с истинным scheme_type != 'normal'}| / K
```

- Считается на validation (и справочно на test в финальном отчёте, без подбора по test). При равных score на границе top-K сортировка детерминирована: по убыванию `score`, затем по возрастанию `order_id` — чтобы реализация #31 была воспроизводимой.
- `precision@K` — это precision бинарного вопроса «заказ в top-очереди действительно fraud (любой из 5 классов)». Она **не** проверяет правильность конкретной `scheme_type`: её для этого дополняют per-class precision (§2.1). Бинарная модель из этого не следует (A-01).
- Пример: на validation из 1000 заказов `K = 50`; если 42 заказа из топ-50 имеют истинный fraud-класс, `precision@K = 42/50 = 0.84`.

### 2.4 Accuracy (справочная)

```
accuracy = |{предсказанный класс == истинный}| / N
```

Уже возвращается `evaluate_model` из `classification_report` и пишется в отчёт. Критерием приёмки не является (принцип 3).

### 2.5 Что не используем как критерии

- Бинарные метрики fraud/not_fraud как единственная оценка (запрещено constraints) — кроме `precision@K` в смысле §2.3.
- Пороги из «норм» признаков Feature Contract (например, `account_age_days > 30`) как классификационные пороги: нормы — ориентиры для `reasons`, а не фильтры (A-26).
- Метрики, посчитанные на train или на случайном (не хронологическом) сплите.

## 3. Где и на чём считается

| Метрика | Split | Реализация сейчас | Статус |
|---|---|---|---|
| `macro_precision` | validation (+ `test_macro_precision` на test) | `evaluate_model`, `precision_score(average='macro')` | реализовано; пишется в `artifacts/metrics/{model}_metrics.json` |
| `per_class_precision` (6 классов) | validation | `evaluate_model` из `classification_report` | реализовано на validation; на test в отчёт сейчас не пишется (только `test_macro_precision`) |
| `accuracy` | validation | `evaluate_model` | реализовано, справочная |
| `precision@K` (top 5%) | validation (+ test справочно) | — | **не реализовано**: определения в этом документе достаточно для задачи #31, код — там же; `scripts/evaluate.py` сейчас пустой |

Выбор модели — максимум `macro_precision` на validation (при равенстве смотреть `precision@K`). Подбор порога `review` и калибровка на validation под `precision@K` — задача #31 (артефакты `threshold.json`/`metrics.json` в `artifacts/metrics/` по постановке #31; до её выполнения действующее имя отчёта в коде — `{model_type}_baseline_metrics.json`, см. §4).

## 4. Формат отчёта

Текущий код (`save_metrics_report`) пишет в `artifacts/metrics/{model_name}_metrics.json`:

```json
{
  "model_name": "logistic_regression_baseline",
  "model_type": "logistic_regression",
  "params": { "C": 1.0, "max_iter": 1000 },
  "metrics": {
    "macro_precision": 0.0,
    "per_class_precision": {
      "normal": 0.0,
      "repeat_after_ban": 0.0,
      "empty_parcel": 0.0,
      "parcel_substitution": 0.0,
      "serial_refusal_nonbuyout": 0.0,
      "other_fraud": 0.0
    },
    "accuracy": 0.0,
    "test_macro_precision": 0.0
  },
  "classes": ["normal", "repeat_after_ban", "empty_parcel", "parcel_substitution", "serial_refusal_nonbuyout", "other_fraud"]
}
```

Требования к финальному отчёту приёмки (#38): тот же набор полей по каждой из трёх baseline-моделей плюс `precision@K` на validation/test и выбранный порог; значения печатаются с точностью не грубее 4 знаков (текущий `scripts/train.py` печатает `:.4f`). Страница метрик дашборда (M4, задача #33) показывает именно эти числа из артефактов, а не пересчитывает их в UI: `macro_precision`, `precision@K`, per-class precision по 6 классам.

## 5. Интерпретация и ограничения

- `macro_precision` одинаково взвешивает редкую `other_fraud` (50 аккаунтов синтетики) и `normal` (500): просадка одного класса на 0.30 роняет macro на 0.05 — поэтому per-class значения обязательны рядом с macro, одним числом не обходятся.
- Все числа — на синтетических данных с синтетическими пропорциями классов (A-06): это инструмент сравнения LR/RF/LightGBM между собой и защита от регрессий контракта, а не прогноз боевых метрик.
- `precision@K` чувствителен к доле fraud в выборке: сравнивать его можно только на одном и том же сплите/генераторе.
- **Числовые ворота не зафиксированы.** Ни `macro_precision`, ни `precision@K` не имеют в контрактах минимального допустимого значения; установление ворот — решение PO/TL до приёмки M5 (#38), задним числом из «красивых» чисел прогона их выводить нельзя.

## Changelog

- **2026-12-09** (issue #30): документ создан; определения §2 зафиксированы по `constraints.md` (K = top 5%), коду `evaluate_model`/`compare_models`/`model_registry` и API Contract v0.1. Реализация `precision@K` отнесена к задаче #31.
