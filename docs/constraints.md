# Ограничения проекта (Constraints)

Статус: заморожено. Изменения — только через тимлида.

## ML

- ML-модель обязана быть MULTICLASS.
- Бинарный классификатор fraud / not fraud ЗАПРЕЩЁН.
- Целевые классы: normal + типы схем (repeat_after_ban, empty_parcel, parcel_substitution, serial_refusal_nonbuyout, other_fraud).
- Бизнес-решение review / pass — слой поверх multiclass-вероятностей, а не выход модели.
- scheme_type обязателен для source = ml при decision = review.
- Источник anomaly НЕ выдумывает scheme_type (scheme_type = null).

## Данные и признаки

- Все признаки point-in-time: только события до момента заказа T.
- Train/validation/test — хронологический сплит.
- Один и тот же код признаков для обучения и инференса (нет training-serving skew).
- IP и device передаются только хэшем (ip_hash, device_hash). Raw запрещены.
- Target-колонки (scheme_type, final_verdict, resolved_at, label_*, is_fraud) не являются признаками.
- Запрещённые признаки: регион доставки, час/день заказа, отзывы, явный рейтинг.

## Траст и показ сотруднику

- Траст-фактор не показывается как единая оценка/число.
- В ответе допустимы только атомарные компоненты и читаемые причины.
- Вина pvz / seller не снижает клиентский траст и не попадает в client buyout share.

## Метрики

- Приоритет — precision (precision@K, K = top 5%).
- Обязательны per-class метрики и macro; binary-only метрики не принимаются.
