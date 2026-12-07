# Контракт API: OZON Антифрод и аномалии заказов

Версия: v0.1
Статус: заморожен. Изменения — только через тимлида с записью в changelog.
База: http://localhost:8000 (в проде/env). Формат: JSON, UTF-8.

## Главные правила (нарушение = провал защиты)

1. ML модель MULTICLASS. Бинарный классификатор fraud / not fraud запрещён.
2. Решение review / pass — бизнес-слой поверх multiclass-вероятностей, а не выход модели.
3. Все признаки в ответе приходят только по данным до момента заказа (point-in-time).
4. IP и device передаются только хэшем (ip_hash, device_hash). Raw запрещены.
5. Траст-фактор не показывается как единая оценка. Только отдельные компоненты/причины.
6. Источник anomaly НЕ выдумывает scheme_type. Если сработал только аномальный слой — scheme_type = null.
7. Приоритет метрик — precision. Пороги подобраны под precision@K.

## Эндпоинты

### 1. POST /predict

Запрос:
{ "order_id": "string" }

Ответ (200):
{
  "order_id": "string",
  "decision": "review | pass",
  "source": "rules | ml | anomaly | none",
  "priority": "high | medium | low | none",
  "scheme_type": "string | null",
  "probability": "float | null",
  "class_probabilities": {
    "normal": "float",
    "repeat_after_ban": "float",
    "empty_parcel": "float",
    "parcel_substitution": "float",
    "serial_refusal_nonbuyout": "float",
    "other_fraud": "float"
  },
  "anomaly_score": "float | null",
  "reasons": [
    { "feature": "string", "value": "any", "norm": "string | null", "explanation": "string" }
  ],
  "model_version": "string | null",
  "feature_version": "string | null",
  "class_mapping_version": "string | null"
}

Пояснения по полям:
- decision: review = в очередь проверки, pass = пропустить.
- source: какой слой определил решение. Приоритет слияния: rules > ml > anomaly.
- priority: для pass всегда none.
- scheme_type: для source = ml и decision = review обязателен (argmax fraud-класса); для rules — тип из правила; для anomaly — null; для pass — null.
- probability: fraud_probability = 1 - P(normal). Единый скор для ранжирования.
- class_probabilities: полный вектор по классам. Нужен фронту и тестам (длина > 2 = не бинарка).
- anomaly_score: скор Isolation Forest [0,1]. null, если слой не участвовал.
- reasons: топ-3–5 причин. ML — SHAP по предсказанному fraud-классу; правила — условия срабатывания; anomaly — отклоняющиеся признаки + пометка «тип не определён». norm — человеческое описание нормы, а не порог модели.
- model_version / feature_version / class_mapping_version: версии артефактов.

Ошибки: 404 заказ не найден; 422 невалидный вход; 503 модель/признаки недоступны.

### 2. POST /review

Запрос:
{
  "order_id": "string",
  "verdict": "fraud | not_fraud",
  "fault_side": "client | pvz | seller | unknown",
  "scheme_type": "string | null",
  "reviewer_id": "string | null"
}

Ответ (200):
{ "status": "saved", "order_id": "string" }

Важно: fault_side критичен — вина pvz/seller НЕ снижает траст клиента и не попадает в client buyout share. scheme_type опционален, но желателен (разметка для multiclass-дообучения).

### 3. GET /health

Ответ (200):
{
  "status": "ok",
  "model_version": "string | null",
  "feature_version": "string | null",
  "class_mapping_version": "string | null",
  "timestamp": "datetime ISO-8601"
}

Используется в Docker healthcheck, CI и E2E-тестах Егора.

## Логика слияния слоёв (для Яши)

rule = evaluate_rules(features)
ml   = evaluate_ml(features)        # multiclass: class_probabilities, fraud_probability, scheme_type
anom = evaluate_anomaly(features)   # anomaly_score

if rule:
    decision = review; source = rules; priority = rule.priority; scheme_type = rule.scheme_type
elif ml.decision == review:
    decision = review; source = ml; priority = ml.priority; scheme_type = ml.scheme_type
elif anom.decision == review:
    decision = review; source = anomaly; priority = low | medium; scheme_type = null
else:
    decision = pass; source = none; priority = none; scheme_type = null

При нескольких сработавших слоях priority берётся как максимум, но source — самый сильный слой по приоритету rules > ml > anomaly.

## Что запрещено в контракте

1. Бинарный выход модели (только multiclass-вектор).
2. Показ траста как единого числа/оценки.
3. scheme_type для source = anomaly.
4. Raw IP / raw device (только хэши).
5. Признаки, посчитанные по событиям после момента заказа.
6. Регион доставки, время заказа, отзывы, явный рейтинг.
