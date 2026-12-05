# Feature Contract — OZON Антифрод и аномалии заказов

Версия: v1.1 (FINAL, утверждён тимлидом)
Статус: заморожен. Изменения — только через PR с участием DE + ML + тимлида, с bump версии и записью в changelog.
Совместимость: API OZON Antifraud v0.1 · ML Model v0.1.0 · Data Generator v1.x
Дата утверждения: 29.11.2026

Этот документ — единственный источник истины по именам, типам, окнам и формулам признаков.
Он стоит над кодом: и src/data/feature_engineering.py (ML), и генератор/обработка (DE) обязаны давать ровно эти колонки с ровно этими именами.
Любой KeyError при обучении = баг рассогласования с этим контрактом, а не «моя колонка vs твоя».

## Назначение и роли

- Data Engineer (Рома): кладёт в data/features/features.parquet ровно колонки из таблицы ниже, с ровными именами и типами.
- ML (Саша): читает ровно эти имена в FEATURE_COLUMNS; не придумывает колонки сам, не переименовывает на лету.
- Backend (Яша): использует тот же модуль признаков для инференса — не пересчитывает признаки своей логикой.
- QA (Егор): держит tests/test_feature_contract.py как автоматический страж.

## Канонический список признаков (19 колонок)

«Норма» — человеческий ориентир для priority и текстовых reasons в API, а не фильтр и не порог модели. Пороги модели подбирает ML на validation под precision@K.

| # | Имя колонки | Тип | Описание | Норма (ориентир) | Правило расчёта (строго PIT, event_time < T) |
|---|-------------|-----|----------|------------------|-----------------------------------------------|
| 1 | account_age_days | int | Дней с регистрации аккаунта до момента заказа T | > 30 (молодой < 7 → high) | T - account.created_at |
| 2 | order_count_before_order | int | Число заказов аккаунта до T | > 5 | count(orders where account_id = cur and created_at < T) |
| 3 | buyout_rate_smoothed | float | Байесовски сглаженная доля выкупа по вине клиента | > 0.7 | (good_client_outcomes + 1) / (total + 2); исходы с fault_side IN ('pvz','seller') не снижают |
| 4 | refusal_at_opening_rate_90d | float | Доля отказов при вскрытии за 90 дней до T | < 0.1 | refusals_90d / attempts_90d, только события < T |
| 5 | empty_parcel_client_fault_count_180d | int | Пустые посылки по вине клиента за 180 дней до T | 0 | count(pvz_cases where case_type='empty_parcel' and fault_side='client' and opened_at < T) |
| 6 | substitution_client_fault_count_180d | int | Подмены по вине клиента за 180 дней до T | 0 | count(pvz_cases where case_type='substitution' and fault_side='client' and opened_at < T) |
| 7 | pvz_fault_client_rate | float | Доля ПВЗ-кейсов по вине клиента (атомарный компонент траста) | < 0.3 | cases_client / cases_total, события < T |
| 8 | ban_count_self | int | Баны текущего аккаунта до T | 0 | count(bans where account_id = cur and banned_at < T) |
| 9 | days_since_own_ban | float | Дней после последнего своего бана до T; если банов не было → sentinel 9999 | > 90 | T - max(banned_at_self), else 9999 |
| 10 | related_accounts_count_ip_30d | int | Уникальных аккаунтов на том же ip_hash за 30 дней до T | < 3 | count(distinct account_id by ip_hash where event_time in [T-30d, T)) |
| 11 | related_accounts_count_device_30d | int | Уникальных аккаунтов на том же device_hash за 30 дней до T | < 3 | count(distinct account_id by device_hash where event_time in [T-30d, T)) |
| 12 | related_bans_count | int | Баны у связанных аккаунтов (ip/device) до T | 0 | count(bans where account_id IN linked(cur) and banned_at < T) |
| 13 | days_since_related_ban | float | Дней после последнего бана связанного аккаунта до T; если нет → 9999 | > 90 (<=30 → high) | T - max(banned_at_linked), else 9999 |
| 14 | linked_bad_acc_share | float | Доля связанных аккаунтов с банами/фродом | < 0.15 | bad_linked / total_linked, статусы < T |
| 15 | device_previously_used_by_fraud | int (0/1) | Устройство до T использовалось фрод-аккаунтом | 0 | device_hash IN devices_of_fraud_accounts(before T) |
| 16 | ip_previously_used_by_fraud | int (0/1) | IP до T использовался фрод-аккаунтом | 0 | ip_hash IN ips_of_fraud_accounts(before T) |
| 17 | product_rarity_score | float | Редкость product_id (доля заказов товара в окне) | top 5% → high | 1 - freq(product_id before T) / total_orders_before_T |
| 18 | variant_rarity_score | float | Редкость variant_id; если variant нет → fallback на product | top 5% → high | аналогично 17 по variant_id, else product_id |
| 19 | same_product_or_variant_after_related_ban | int (0/1) | Текущий товар/вариант = товар забаненного связанного аккаунта | 0 | cur.variant/product IN items_ordered_by_linked_banned_accounts(before T) |

## Анти-leakage гарантии (нарушение = провал защиты)

1. Target-колонки не являются признаками. scheme_type, final_verdict, resolved_at, любые label_* и is_fraud не попадают в выход feature_engineering и в parquet признаков.
2. Никакого признака, вычисляемого по формуле target-класса. Класс repeat_after_ban ставится только разметкой после расследования. В признаках — лишь наблюдаемые до T атомарные факты (колонки 8–13, 15–16, 19). Признак вида «это repeat_after_ban» запрещён.
3. Жёсткий Point-in-Time. Все окна и фильтры: event_time < order_timestamp (T). Будущие события исключены на уровне SQL/векторизации.
4. Sentinel для null. Отсутствие бана → 9999 (колонки 9, 13), а не NaN и не 0.
5. Fault-side логика. Кейсы с fault_side IN ('pvz','seller') не снижают buyout_rate_smoothed и клиентские метрики (3, 4, 7).
6. Только хэши. В признаках и в API присутствуют исключительно ip_hash, device_hash. Raw IP/device запрещены.
7. Trust не агрегируется. Нет единого trust_score. Колонки 3, 4, 7 — атомарные компоненты.
8. Запрещённые признаки не входят в контракт и не генерятся: регион доставки, час/день недели заказа, отзывы, явный рейтинг, сырой IP/device, target-колонки.

## Правила синхронизации (чтобы KeyError не возвращался)

1. Имена/типы/окна/формулы из этой таблицы — канон. Код приводится к канону, а не наоборот.
2. Изменение контракта и изменение кода идут в одном PR. Нельзя поменять генератор сегодня, а train завтра.
3. Любая смена версии — запись в changelog с датой, автором и описанием.
4. Backend потребляет признаки через тот же модуль, что и обучение.

## Страж контракта (задача QA, Егор)

tests/test_feature_contract.py обязан проверять на каждом CI-прогоне:
- features.parquet содержит ровно 19 колонок из таблицы, без лишних и без недостающих;
- типы совпадают (int/float/flag);
- нет target-колонок (scheme_type, final_verdict, resolved_at, label_*, is_fraud);
- нет запрещённых колонок (регион, время заказа, отзывы, рейтинг, raw ip/device);
- нет NaN вне sentinel-правил (9, 13 допустимо только 9999 или валидное число);
- PIT-кейс «событие после T не должно менять признак» проходит.

## Маппинг имён «было → стало»

Саша (feature_engineering.py, шаблон v1.0):
- account_age_days → account_age_days (без изменений)
- accounts_per_ip → related_accounts_count_ip_30d (имя + окно 30d)
- order_count_history → order_count_before_order
- buyout_rate → buyout_rate_smoothed
- ban_count_self → ban_count_self (ок)
- ban_count_linked → related_bans_count
- pvz_incident_count → удалён (заменён специфичными 5, 6 + агрегатом 7)
- pvz_fault_client_rate → pvz_fault_client_rate (ок)
- device_fraud_account → device_previously_used_by_fraud
- repeat_after_ban_flag → удалён из признаков (leakage; суть перенесена в 10–13, 15–16, 19)
- item_rarity → product_rarity_score (+ новый variant_rarity_score)
- days_since_ban → сплит на days_since_own_ban (9) + days_since_related_ban (13)
- linked_bad_acc_share → linked_bad_acc_share (ок)
- новые для ML: related_accounts_count_device_30d, ip_previously_used_by_fraud, variant_rarity_score, same_product_or_variant_after_related_ban, empty_parcel_client_fault_count_180d, substitution_client_fault_count_180d, refusal_at_opening_rate_90d

Рома (генератор / FEATURE_CONTRACT.md):
- acc_age_days → account_age_days
- smoothed_buyout_share → buyout_rate_smoothed
- linked_bad_acc_share → linked_bad_acc_share (ок)
- остальные свои колонки сверь по канону: сокращения и агрегаты без окон приводи к canonical-именам и окнам; чего нет в каноне (специфичные счётчики 5, 6, отказ 4, device-связь 11, ip-флаг 16, variant 18, совпадение товара 19) — добавляй в генератор; лишнего сверх канона — не оставляй.

## Changelog

- v1.1 (29.11.2026, тимлид): финализация над шаблоном Саши v1.0. Убран leakage-признак repeat_after_ban_flag; возвращены атомарные счётчики по типам ПВЗ-кейсов (empty/substitution) и отказов для различения multiclass-классов; добавлены device-связь, ip-флаг, variant-редкость и суть-признак совпадения товара с забаненным связанным; сплит неоднозначного days_since_ban; введены окна 30d для связей; канонизированы имена; добавлены анти-leakage гарантии, sentinel-правила, правило «контракт+код в одном PR» и тест-страж test_feature_contract.py.
- v1.0 (29.11.2026, Саша): черновой объединяющий шаблон.
