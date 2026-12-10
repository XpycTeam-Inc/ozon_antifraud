"""Интеграция /predict: реальные признаки из feature_engineering, predictor и детектор."""

import pandas as pd
import pytest

import src.api.main as api_main
from src.api.dependencies import (
    compute_order_features,
    get_history_tables,
    pvz_cases_with_reviews,
)
from src.data.feature_engineering import FEATURE_COLUMNS

CLASSES = [
    "normal",
    "repeat_after_ban",
    "empty_parcel",
    "parcel_substitution",
    "serial_refusal_nonbuyout",
    "other_fraud",
]


def _known_order_id() -> str:
    return get_history_tables()["orders"].iloc[0]["order_id"]


def _ml_response(decision="pass", priority="none", scheme_type=None, probability=0.1):
    return {
        "decision": decision,
        "priority": priority,
        "scheme_type": scheme_type,
        "probability": probability,
        "class_probabilities": {cls: 1 / 6 for cls in CLASSES},
        "reasons": [],
    }


class FakePredictor:
    def __init__(self, response):
        self.response = response
        self.captured_row = None

    def predict_single(self, features_row):
        self.captured_row = features_row
        return self.response


class FakeAnomalyDetector:
    def __init__(self, anomaly_score, is_anomaly):
        self.anomaly_score = anomaly_score
        self.is_anomaly = is_anomaly
        self.captured_row = None

    def to_api_response(self, features_row):
        self.captured_row = features_row
        return {"anomaly_score": self.anomaly_score, "is_anomaly": self.is_anomaly}


def test_predict_unknown_order_returns_404(client):
    response = client.post("/predict", json={"order_id": "ord_does_not_exist"})
    assert response.status_code == 404


def test_predict_unknown_order_features_are_none():
    assert compute_order_features("ord_does_not_exist") is None


def test_predict_uses_shared_features_and_real_predictor(client, monkeypatch):
    order_id = _known_order_id()
    expected = compute_order_features(order_id)
    predictor = FakePredictor(
        _ml_response(decision="review", priority="high", scheme_type="repeat_after_ban", probability=0.9)
    )
    detector = FakeAnomalyDetector(anomaly_score=0.2, is_anomaly=False)
    monkeypatch.setattr(api_main, "get_model_predictor", lambda: predictor)
    monkeypatch.setattr(api_main, "get_anomaly_detector", lambda: detector)

    response = client.post("/predict", json={"order_id": order_id})

    assert response.status_code == 200
    data = response.json()
    assert data["decision"] == "review"
    assert data["source"] == "ml"
    assert data["priority"] == "high"
    assert data["scheme_type"] == "repeat_after_ban"
    assert len(data["class_probabilities"]) == 6

    captured = predictor.captured_row
    assert list(captured.columns) == FEATURE_COLUMNS
    captured_values = {col: float(captured.iloc[0][col]) for col in FEATURE_COLUMNS}
    assert captured_values == pytest.approx(
        {col: float(expected[col]) for col in FEATURE_COLUMNS}
    )
    assert list(detector.captured_row.columns) == FEATURE_COLUMNS


def test_anomaly_branch_when_ml_passes(client, monkeypatch):
    predictor = FakePredictor(_ml_response(decision="pass", probability=0.1))
    detector = FakeAnomalyDetector(anomaly_score=0.77, is_anomaly=True)
    monkeypatch.setattr(api_main, "get_model_predictor", lambda: predictor)
    monkeypatch.setattr(api_main, "get_anomaly_detector", lambda: detector)

    response = client.post("/predict", json={"order_id": _known_order_id()})

    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "anomaly"
    assert data["scheme_type"] is None
    assert data["anomaly_score"] == 0.77
    assert data["priority"] == "low"


def test_predict_known_order_without_artifacts_falls_back_to_six_probabilities(client):
    response = client.post("/predict", json={"order_id": _known_order_id()})
    assert response.status_code == 200
    data = response.json()
    assert data["decision"] in ("review", "pass")
    assert len(data["class_probabilities"]) == 6


def test_pvz_cases_with_reviews_overrides_fault_side():
    cases = pd.DataFrame(
        [
            {"order_id": "ord_1", "case_type": "empty_parcel", "fault_side": "client"},
            {"order_id": "ord_2", "case_type": "refusal", "fault_side": "seller"},
            {"order_id": "ord_3", "case_type": "refusal", "fault_side": "client"},
        ]
    )
    reviews = [
        {"order_id": "ord_1", "fault_side": "pvz"},
        {"order_id": "ord_2", "fault_side": "client"},
        {"order_id": "ord_3", "fault_side": "seller"},
        {"order_id": "ord_missing", "fault_side": "pvz"},
    ]
    result = pvz_cases_with_reviews(cases, reviews)
    fault_by_order = dict(zip(result["order_id"], result["fault_side"]))
    assert fault_by_order == {"ord_1": "pvz", "ord_2": "client", "ord_3": "seller"}
    # Исходная таблица не мутируется.
    assert cases.loc[0, "fault_side"] == "client"
