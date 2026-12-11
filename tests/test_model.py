import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder

import src.models.predict as predict_module
from src.data.feature_engineering import FEATURE_COLUMNS
from src.models.class_mapping import CLASS_MAPPING


class DummyMulticlassModel:
    """Лёгкая заглушка классификатора для детерминированной проверки инференса."""

    def __init__(self, proba_row: list[float], n_features: int):
        self._proba_row = np.array(proba_row, dtype=float)
        self.n_features_in_ = n_features

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.tile(self._proba_row, (len(X), 1))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        best_idx = int(np.argmax(self._proba_row))
        return np.full(len(X), best_idx, dtype=int)


def _make_encoder() -> LabelEncoder:
    le = LabelEncoder()
    le.fit(list(CLASS_MAPPING.values()))
    return le


def _make_proba(le: LabelEncoder, probs_by_class: dict[str, float]) -> list[float]:
    return [float(probs_by_class.get(cls, 0.0)) for cls in le.classes_]


def _save_dummy_artifacts(
    base_dir: Path,
    probs_by_class: dict[str, float],
    n_features: int | None = None,
    model_name: str = "dummy_baseline",
) -> tuple[Path, Path]:
    models_dir = base_dir / "artifacts" / "models"
    metrics_dir = base_dir / "artifacts" / "metrics"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    le = _make_encoder()
    proba_row = _make_proba(le, probs_by_class)
    feature_count = len(FEATURE_COLUMNS) if n_features is None else n_features
    model = DummyMulticlassModel(proba_row, n_features=feature_count)

    model_path = models_dir / f"{model_name}.joblib"
    le_path = models_dir / f"{model_name}_label_encoder.joblib"
    joblib.dump(model, model_path)
    joblib.dump(le, le_path)

    metrics_payload = {
        "model_name": model_name,
        "metrics": {"macro_precision": 0.91},
    }
    (metrics_dir / f"{model_name}_metrics.json").write_text(
        json.dumps(metrics_payload),
        encoding="utf-8",
    )
    return model_path, le_path


@pytest.fixture(autouse=True)
def reset_predictor_cache(monkeypatch):
    """Сбрасывает глобальный кеш модели до и после каждого теста."""
    monkeypatch.setattr(predict_module, "_PREDICTOR_CACHE", None)
    yield
    monkeypatch.setattr(predict_module, "_PREDICTOR_CACHE", None)


def test_model_predictor_pass_and_single(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # без threshold.json рядом — работает дефолт 0.7
    model_path, le_path = _save_dummy_artifacts(
        tmp_path,
        {"normal": 0.85, "empty_parcel": 0.05, "other_fraud": 0.10},
    )
    predictor = predict_module.ModelPredictor(str(model_path), str(le_path))
    X = pd.DataFrame([{col: 0.0 for col in FEATURE_COLUMNS}])

    batch_res = predictor.predict(X)
    single_res = predictor.predict_single(X)

    assert len(batch_res) == 1
    assert single_res == batch_res[0]
    assert single_res["decision"] == "pass"
    assert single_res["priority"] == "none"
    assert single_res["scheme_type"] is None
    assert single_res["reasons"] == []
    assert single_res["probability"] == pytest.approx(0.15)
    assert len(single_res["class_probabilities"]) == 6
    assert "model_version" in single_res
    assert "feature_version" in single_res
    assert "class_mapping_version" in single_res


def test_model_predictor_review_populates_reasons(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model_path, le_path = _save_dummy_artifacts(
        tmp_path,
        {"normal": 0.10, "repeat_after_ban": 0.90},
    )
    predictor = predict_module.ModelPredictor(str(model_path), str(le_path))
    X = pd.DataFrame([{col: 1.0 for col in FEATURE_COLUMNS}])

    res = predictor.predict_single(X)

    assert res["decision"] == "review"
    assert res["priority"] == "high"
    assert res["scheme_type"] == "repeat_after_ban"
    assert res["probability"] == pytest.approx(0.90)
    assert len(res["reasons"]) == 1
    reason = res["reasons"][0]
    assert reason["feature"] == "ml_multiclass"
    assert reason["value"] == pytest.approx(0.90)
    assert reason["norm"] == "< 0.7"
    assert reason["explanation"]


def test_model_predictor_below_threshold_returns_pass(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Даже если argmax не normal, при 1 - P(normal) < 0.7 решение должно быть pass
    model_path, le_path = _save_dummy_artifacts(
        tmp_path,
        {"normal": 0.35, "empty_parcel": 0.65},
    )
    predictor = predict_module.ModelPredictor(str(model_path), str(le_path))
    X = pd.DataFrame([{col: 0.0 for col in FEATURE_COLUMNS}])

    res = predictor.predict_single(X)

    assert res["probability"] == pytest.approx(0.65)
    assert res["decision"] == "pass"
    assert res["scheme_type"] is None
    assert res["reasons"] == []


def test_mock_ml_response_contract():
    res = predict_module._mock_ml_response()

    assert res["decision"] == "pass"
    assert res["priority"] == "none"
    assert res["scheme_type"] is None
    assert res["reasons"] == []
    assert res["probability"] == pytest.approx(0.05)
    assert set(res["class_probabilities"].keys()) == set(CLASS_MAPPING.values())
    assert sum(res["class_probabilities"].values()) == pytest.approx(1.0)


def test_get_predictor_returns_none_when_no_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert predict_module._get_predictor() is None


def test_get_predictor_loads_and_caches_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _save_dummy_artifacts(tmp_path, {"normal": 0.90, "other_fraud": 0.10})

    first = predict_module._get_predictor()
    second = predict_module._get_predictor()

    assert first is not None
    assert second is first


def test_predict_ml_falls_back_to_mock_without_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    res = predict_module.predict_ml({"has_prior_ban": False})

    assert res == predict_module._mock_ml_response()


def test_predict_ml_uses_trained_model_when_available(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _save_dummy_artifacts(tmp_path, {"normal": 0.15, "parcel_substitution": 0.85})

    res = predict_module.predict_ml({FEATURE_COLUMNS[0]: 10})

    assert res["decision"] == "review"
    assert res["priority"] == "high"
    assert res["scheme_type"] == "parcel_substitution"
    assert res["probability"] == pytest.approx(0.85)
    assert len(res["reasons"]) == 1


def test_predict_ml_falls_back_on_feature_count_mismatch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _save_dummy_artifacts(
        tmp_path,
        {"normal": 0.10, "repeat_after_ban": 0.90},
        n_features=len(FEATURE_COLUMNS) + 5,
    )

    res = predict_module.predict_ml({FEATURE_COLUMNS[0]: 1})

    assert res == predict_module._mock_ml_response()

def test_model_predictor_argmax_among_fraud_classes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    """При fraud_probability >= threshold, scheme_type = argmax среди fraud-классов."""
    # normal=0.2, repeat_after_ban=0.3, empty_parcel=0.5 → argmax по fraud = empty_parcel
    model_path, le_path = _save_dummy_artifacts(
        tmp_path,
        {"normal": 0.2, "repeat_after_ban": 0.3, "empty_parcel": 0.5},
    )
    predictor = predict_module.ModelPredictor(str(model_path), str(le_path))
    X = pd.DataFrame([{col: 1.0 for col in FEATURE_COLUMNS}])

    res = predictor.predict_single(X)

    assert res["decision"] == "review"
    assert res["probability"] == pytest.approx(0.8)  # 1 - 0.2
    assert res["scheme_type"] == "empty_parcel"  # argmax среди fraud, не repeat_after_ban
    assert res["priority"] == "medium"