import numpy as np
import pytest

from src.models.anomaly import AnomalyDetector


@pytest.fixture
def fitted_detector():
    """Обученный детектор на нормальных данных."""
    detector = AnomalyDetector(contamination=0.05, random_state=42)
    # Нормальные данные
    X_normal = np.random.randn(100, 5)
    detector.fit(X_normal)
    return detector


def test_anomaly_score_in_range(fitted_detector):
    """anomaly_score должен быть в [0, 1]."""
    X = np.random.randn(10, 5)
    response = fitted_detector.to_api_response(X)
    
    assert 0 <= response["anomaly_score"] <= 1


def test_anomaly_score_higher_for_anomalies(fitted_detector):
    """Аномальные данные должны иметь более высокий anomaly_score."""
    # Нормальные данные
    X_normal = np.random.randn(10, 5)
    # Аномальные данные (далеко от центра)
    X_anomaly = np.random.randn(10, 5) * 10 + 100
    
    score_normal = fitted_detector.to_api_response(X_normal)["anomaly_score"]
    score_anomaly = fitted_detector.to_api_response(X_anomaly)["anomaly_score"]
    
    assert score_anomaly > score_normal


def test_is_anomaly_flag(fitted_detector):
    """is_anomaly должен соответствовать предсказанию модели."""
    X = np.random.randn(5, 5)
    response = fitted_detector.to_api_response(X)
    
    assert isinstance(response["is_anomaly"], bool)
    assert "anomaly_score" in response


def test_anomaly_detector_not_fitted():
    """Необученный детектор должен вызывать ошибку."""
    detector = AnomalyDetector()
    X = np.random.randn(5, 5)

    with pytest.raises(RuntimeError, match="not fitted"):
        detector.predict(X)


def test_predict_returns_only_minus_one_or_one(fitted_detector):
    rng = np.random.default_rng(7)
    predictions = fitted_detector.predict(rng.standard_normal((50, 5)))
    assert set(np.unique(predictions)) <= {-1, 1}


def test_api_response_for_single_row_is_consistent(fitted_detector):
    """Для одной строки is_anomaly совпадает с predict, скор уже нормализован."""
    rng = np.random.default_rng(11)
    for _ in range(20):
        row = rng.standard_normal((1, 5))
        response = fitted_detector.to_api_response(row)
        assert response["is_anomaly"] == bool(fitted_detector.predict(row)[0] == -1)
        assert 0 <= response["anomaly_score"] <= 1


def test_detector_response_has_no_scheme_type(fitted_detector):
    """Детектор схему не выдумывает: в ответе только скор и флаг.

    scheme_type=null при source='anomaly' выставляет уже API-слой при сборке
    ответа, сам детектор тип схемы не возвращает в принципе.
    """
    response = fitted_detector.to_api_response(np.zeros((1, 5)))
    assert set(response) == {"anomaly_score", "is_anomaly"}