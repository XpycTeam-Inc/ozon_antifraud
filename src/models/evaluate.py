"""
Модуль оценки и сравнения моделей.
Сохраняет отчёты в artifacts/metrics/.
"""

from typing import Dict, List
from pathlib import Path
import json

import pandas as pd

from src.models.train import evaluate_model
from src.models.class_mapping import CLASS_MAPPING


def compare_models(
    models: Dict[str, tuple],
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> pd.DataFrame:
    """
    Сравнение нескольких моделей на валидации.

    Args:
        models: dict {model_name: (model, label_encoder)}
        X_val, y_val: валидационная выборка

    Returns:
        DataFrame со сводной таблицей метрик
    """
    rows = []
    for name, (model, le) in models.items():
        metrics = evaluate_model(model, le, X_val, y_val)
        rows.append({
            "model": name,
            "macro_precision": metrics["macro_precision"],
            "accuracy": metrics["accuracy"],
        })
    return pd.DataFrame(rows).sort_values("macro_precision", ascending=False)


def save_metrics_report(
    metrics: Dict[str, float],
    output_path: str,
    model_name: str,
    model_type: str,
    params: Dict,
) -> str:
    """Сохранение полного отчёта по метрикам в JSON."""
    report = {
        "model_name": model_name,
        "model_type": model_type,
        "params": params,
        "metrics": metrics,
        "classes": list(CLASS_MAPPING.values()),
    }

    path = Path(output_path)
    path.mkdir(parents=True, exist_ok=True)
    file_path = path / f"{model_name}_metrics.json"

    with open(file_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"Metrics report saved: {file_path}")
    return str(file_path)