# Dataset Report — замороженный датасет v1.1-final-2026-12-11

Версия данных: `DATA_VERSION = "v1.1-final-2026-12-11"` в `src/core/versions.py` (контракт признаков — `FEATURE_VERSION = "v1.1"` в том же файле).
Сборка: `python scripts/freeze_dataset.py` — те же `load_raw_tables` + `preprocess_tables` + `compute_all_features`, что и в `scripts/build_features.py`, генератор синтетики с seed 42.
Артефакты сборки локально: `data/processed/features_final.parquet`, `data/processed/labels_final.parquet`, `data/processed/dataset_manifest.json` — в git не попадают (`data/processed/*`, `*.parquet` в `.gitignore`), эти файлы `train.py` и читает. В репозитории живут скрипт заморозки, версия и этот отчёт.

## Состав

| Показатель | Значение |
|---|---|
| Аккаунтов | 1000 |
| Заказов (строк в parquet) | 7560 |
| Колонок признаков | 19 (`FEATURE_COLUMNS`, плюс ключи `order_id`/`account_id` в файле) |
| Метка | `scheme_type` из `accounts`, у каждого заказа ровно одна, пропусков нет |

Распределение классов по заказам (по аккаунтам генератор задаёт 500/150/100/100/100/50, заказы на аккаунт — 5–10 случайных, поэтому доли по заказам другие; на прод-распространённость не экстраполируется, см. assumptions A-06):

| Класс | Заказов | Доля |
|---|---|---|
| `normal` | 3720 | 49.2% |
| `serial_refusal_nonbuyout` | 1146 | 15.2% |
| `repeat_after_ban` | 797 | 10.5% |
| `parcel_substitution` | 774 | 10.2% |
| `empty_parcel` | 720 | 9.5% |
| `other_fraud` | 403 | 5.3% |

## Проверки качества при сборке

Скрипт заморозки падает с ошибкой, а не пишет файлы, если проверка не проходит:

- все 19 колонок `FEATURE_COLUMNS` присутствуют после `compute_all_features`;
- `NaN` в матрице признаков: **0** (прогон 2026-12-11);
- у каждого заказа нашлась метка `scheme_type` (merge labels по `account_id` без пропусков).

По факту сборки 2026-12-11:

- sentinel `9999` в `days_since_own_ban`: 6763 из 7560 строк (89.5% — у стольких заказов own-банов до T не было);
- sentinel `9999` в `days_since_related_ban`: 5605 строк (74.1%);
- sha256 `features_final.parquet`: `79a5d90a4c5fec339ad88b807fb27ff2733f6732c271695e50ca577d83d47e61`;
- sha256 `labels_final.parquet`: `1d4dd24ecb860949c88a572f818082f2684f1a115e06c4c1fe5a2902dbce453a`.

Хэши относятся к сборке в окружении от 2026-12-11: байты parquet зависят от версии pyarrow у собирающего, строки и метки при тех же входных данных детерминированы (seed 42 генератора).

## Ограничения синтетики, которые видны и в заморозке

- Доли классов выше — параметры генератора, не оценка боевого потока.
- Кейсы `empty_parcel` генератор создаёт с `fault_side='pvz'`, поэтому клиентский счётчик признака 5 по синтетике остаётся пустым (см. assumptions A-24 и baseline_results: модель `empty_parcel` путает с `normal`).
- Схема `repeat_after_ban` в синтетике упрощена: бан записан на самом новом аккаунте за 15 дней до его создания (assumptions A-23).
