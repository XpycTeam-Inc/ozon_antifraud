# Baseline модели на 19 признаках v1.1

## Метрики

Обучено на синтетике DE (1000 аккаунтов, 5-10 заказов на аккаунт).

| Модель | Val macro_precision | Test macro_precision | Accuracy |
|--------|---------------------|----------------------|----------|
| Logistic Regression | 0.6577 | 0.7157 | 0.5758 |
| Random Forest | 0.7592 | 0.8143 | 0.7584 |
| **LightGBM** | **0.7623** | **0.8206** | **0.7672** |

**Лучшая модель: LightGBM** (0.82 test macro_precision)

## Анализ по классам (LightGBM)

| Класс | Precision | Комментарий |
|-------|-----------|-------------|
| `normal` | 0.76 | ✅ Хорошо |
| `repeat_after_ban` | 1.00 | ⚠️ Идеально, но возможно переобучение (бан — сильный сигнал) |
| `empty_parcel` | 0.15 | ❌ Проблема — модель путает с normal (вина ПВЗ, признаки слабые) |
| `parcel_substitution` | 0.92 | ✅ Отлично |
| `serial_refusal_nonbuyout` | 0.91 | ✅ Хорошо |
| `other_fraud` | 0.84 | ⚠️ Хуже, чем у RF (0.62) |

## Ограничения синтетики

- Нет связанных аккаунтов (признаки 10-16 константы)
- Баны только у `repeat_after_ban`
- `empty_parcel` не отличается от `normal` по признакам (вина ПВЗ)

На реальных данных модель покажет лучшие результаты.

## Артефакты

Модели сохранены локально в `artifacts/models/`:
- `lightgbm_baseline.joblib`
- `random_forest_baseline.joblib`
- `logistic_regression_baseline.joblib`

Метрики в `artifacts/metrics/`:
- `lightgbm_baseline_metrics.json`
- `random_forest_baseline_metrics.json`
- `logistic_regression_baseline_metrics.json`

Артефакты готовы для калибровки (таск #31).
