"""Данные для графиков страницы метрик. Без streamlit — чистая pandas-логика."""

import pandas as pd

from src.models.class_mapping import CLASS_MAPPING

CLASS_ORDER = list(CLASS_MAPPING.values())
PRECISION_AT_K_KEYS = ("precision_at_k", "precision_at_5pct", "precision@K", "precision_at_k_5pct")


def per_class_precision_data(per_class: dict) -> pd.DataFrame:
    """Precision по 6 классам в каноническом порядке; отсутствующий класс — NaN."""
    return pd.DataFrame(
        {"precision": [per_class.get(cls) for cls in CLASS_ORDER]},
        index=CLASS_ORDER,
    )


def model_comparison_data(reports: list[dict]) -> pd.DataFrame:
    rows = []
    for report in reports:
        metrics = report.get("metrics", {})
        rows.append(
            {
                "model": report.get("model_name", "unknown"),
                "macro_precision": metrics.get("macro_precision"),
                "test_macro_precision": metrics.get("test_macro_precision"),
                "accuracy": metrics.get("accuracy"),
            }
        )
    return pd.DataFrame(
        rows, columns=["model", "macro_precision", "test_macro_precision", "accuracy"]
    )


def find_precision_at_k(metrics: dict) -> float | None:
    for key in PRECISION_AT_K_KEYS:
        if key in metrics and metrics[key] is not None:
            return float(metrics[key])
    return None


def top_schemes_data(top_schemes: dict) -> pd.DataFrame:
    """Топ схем из /metrics: сортировка по убыванию количества."""
    items = sorted(top_schemes.items(), key=lambda item: -item[1])
    return pd.DataFrame(
        {"count": [count for _, count in items]},
        index=[name for name, _ in items],
    )


def anomaly_without_scheme(prediction: dict) -> bool:
    """Сработал только anomaly-слой: тип схемы не определён."""
    return prediction.get("source") == "anomaly" and prediction.get("scheme_type") is None
