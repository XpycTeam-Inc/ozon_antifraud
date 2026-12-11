import pandas as pd

from dashboard.components.charts import (
    CLASS_ORDER,
    anomaly_without_scheme,
    find_precision_at_k,
    model_comparison_data,
    per_class_precision_data,
    top_schemes_data,
)


def test_per_class_data_keeps_canonical_order_and_missing_as_nan():
    data = per_class_precision_data({"other_fraud": 0.5, "normal": 0.9})
    assert list(data.index) == CLASS_ORDER
    assert data.loc["normal", "precision"] == 0.9
    assert data.loc["other_fraud", "precision"] == 0.5
    assert pd.isna(data.loc["empty_parcel", "precision"])


def test_model_comparison_data_from_reports():
    reports = [
        {
            "model_name": "random_forest_baseline",
            "metrics": {"macro_precision": 0.75, "test_macro_precision": 0.81, "accuracy": 0.76},
        },
        {"model_name": "logistic_regression_baseline", "metrics": {"macro_precision": 0.65}},
    ]
    data = model_comparison_data(reports)
    assert list(data["model"]) == ["random_forest_baseline", "logistic_regression_baseline"]
    assert data.loc[0, "test_macro_precision"] == 0.81
    assert pd.isna(data.loc[1, "accuracy"])


def test_model_comparison_data_empty_has_fixed_columns():
    data = model_comparison_data([])
    assert list(data.columns) == [
        "model",
        "macro_precision",
        "test_macro_precision",
        "accuracy",
    ]
    assert data.empty


def test_find_precision_at_k_accepts_known_keys():
    assert find_precision_at_k({"precision_at_k": 0.84}) == 0.84
    assert find_precision_at_k({"precision_at_5pct": 0.5}) == 0.5
    assert find_precision_at_k({"macro_precision": 0.7}) is None


def test_top_schemes_data_sorts_by_count_descending():
    data = top_schemes_data({"empty_parcel": 30, "repeat_after_ban": 45, "other_fraud": 10})
    assert list(data.index) == ["repeat_after_ban", "empty_parcel", "other_fraud"]
    assert list(data["count"]) == [45, 30, 10]


def test_top_schemes_data_empty():
    data = top_schemes_data({})
    assert data.empty
    assert list(data.columns) == ["count"]


def test_anomaly_without_scheme_only_for_anomaly_source():
    assert anomaly_without_scheme({"source": "anomaly", "scheme_type": None})
    assert not anomaly_without_scheme({"source": "anomaly", "scheme_type": "other_fraud"})
    assert not anomaly_without_scheme({"source": "ml", "scheme_type": None})
    assert not anomaly_without_scheme({})
