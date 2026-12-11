import json
import os
from pathlib import Path

import streamlit as st

from dashboard.components.charts import (
    find_precision_at_k,
    model_comparison_data,
    per_class_precision_data,
)


def load_metrics_reports(metrics_dir: str | None = None) -> list[dict]:
    directory = Path(metrics_dir or os.getenv("METRICS_DIR", "artifacts/metrics"))
    reports = []
    if directory.exists():
        for path in sorted(directory.glob("*_metrics.json")):
            try:
                reports.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
    return reports


def _fmt(value) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else "—"


def render_metrics_panel(metrics_dir: str | None = None) -> None:
    st.header("Метрики модели")

    reports = load_metrics_reports(metrics_dir)
    if not reports:
        st.info(
            "Отчёты метрик не найдены в artifacts/metrics. "
            "Обучите модель: python scripts/train.py --config configs/model_lr.yaml"
        )
        return

    best = max(
        reports,
        key=lambda report: report.get("metrics", {}).get("macro_precision") or 0,
    )
    metrics = best.get("metrics", {})
    precision_at_k = find_precision_at_k(metrics)

    col_macro, col_test, col_accuracy, col_pk = st.columns(4)
    col_macro.metric("Macro precision (validation)", _fmt(metrics.get("macro_precision")))
    col_test.metric("Macro precision (test)", _fmt(metrics.get("test_macro_precision")))
    col_accuracy.metric("Accuracy", _fmt(metrics.get("accuracy")))
    col_pk.metric("Precision@K (top 5%)", _fmt(precision_at_k))

    if precision_at_k is None:
        st.caption("Precision@K в отчёте ещё нет — подбор порогов задача #31.")

    st.subheader("Precision по классам")
    per_class = metrics.get("per_class_precision") or {}
    if per_class:
        st.bar_chart(per_class_precision_data(per_class))
    else:
        st.caption("Per-class precision в отчёте нет.")

    st.subheader("Сравнение моделей")
    st.dataframe(model_comparison_data(reports), use_container_width=True, hide_index=True)
    st.caption(f"Лучшая по macro_precision (validation): {best.get('model_name', 'unknown')}")
