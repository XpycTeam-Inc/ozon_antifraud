import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder

import src.models.predict as predict_module
from src.data.feature_engineering import FEATURE_COLUMNS
from src.models.class_mapping import CLASS_MAPPING


class DummyMulticlassModel:
    def __init__(self, proba_row):
        self._proba_row = np.array(proba_row, dtype=float)

    def predict_proba(self, X):
        return np.tile(self._proba_row, (len(X), 1))

    def predict(self, X):
        return np.full(len(X), int(np.argmax(self._proba_row)), dtype=int)


def _save_artifacts(base_dir, probs_by_class):
    models_dir = base_dir / "artifacts" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    le = LabelEncoder()
    le.fit(list(CLASS_MAPPING.values()))
    proba_row = [float(probs_by_class.get(cls, 0.0)) for cls in le.classes_]
    model_path = models_dir / "dummy_baseline.joblib"
    le_path = models_dir / "dummy_baseline_label_encoder.joblib"
    joblib.dump(DummyMulticlassModel(proba_row), model_path)
    joblib.dump(le, le_path)
    return model_path, le_path


def test_load_threshold_missing_file_returns_default(tmp_path):
    assert predict_module.load_threshold(tmp_path / "threshold.json") == 0.7


def test_load_threshold_reads_calibrated_value(tmp_path):
    path = tmp_path / "threshold.json"
    path.write_text(json.dumps({"threshold": 0.42}), encoding="utf-8")
    assert predict_module.load_threshold(path) == pytest.approx(0.42)


@pytest.mark.parametrize(
    "content",
    ['{"threshold": 1.5}', '{"other": 1}', "not json"],
)
def test_load_threshold_invalid_file_returns_default(tmp_path, content):
    path = tmp_path / "threshold.json"
    path.write_text(content, encoding="utf-8")
    assert predict_module.load_threshold(path) == 0.7


def test_predictor_uses_threshold_from_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model_path, le_path = _save_artifacts(
        tmp_path, {"normal": 0.35, "empty_parcel": 0.65}
    )
    metrics_dir = tmp_path / "artifacts" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "threshold.json").write_text(
        json.dumps({"threshold": 0.3}), encoding="utf-8"
    )

    predictor = predict_module.ModelPredictor(str(model_path), str(le_path))
    assert predictor.threshold == pytest.approx(0.3)

    # fraud_probability = 0.65: ниже дефолтных 0.7, но выше калиброванных 0.3 — review.
    X = pd.DataFrame([{col: 0.0 for col in FEATURE_COLUMNS}])
    result = predictor.predict_single(X)
    assert result["probability"] == pytest.approx(0.65)
    assert result["decision"] == "review"
    assert result["scheme_type"] == "empty_parcel"
