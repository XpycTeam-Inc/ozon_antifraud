"""
Детектор аномалий на базе Isolation Forest.
Третий слой системы: правила -> ML -> аномалии.
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest


class AnomalyDetector:
    """Детектор аномалий для заказов."""

    def __init__(self, contamination: float = 0.05, random_state: int = 42):
        self.contamination = contamination
        self.random_state = random_state
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        self.is_fitted = False

    def fit(self, X):
        """Обучение на нормальных заказах."""
        self.model.fit(X)
        self.is_fitted = True
        return self

    def predict(self, X) -> np.ndarray:
        """-1 — аномалия, 1 — норма."""
        if not self.is_fitted:
            raise RuntimeError("Detector not fitted. Call fit() first.")
        return self.model.predict(X)

    def score_samples(self, X) -> np.ndarray:
        """Сырой anomaly score (чем ниже — тем более аномально)."""
        return self.model.score_samples(X)

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        print(f"Anomaly detector saved: {path}")

    @classmethod
    def load(cls, path: str) -> "AnomalyDetector":
        detector = joblib.load(path)
        print(f"Anomaly detector loaded: {path}")
        return detector

    def to_api_response(self, X) -> dict:
        """Формат ответа для API: anomaly_score в [0, 1] и is_anomaly."""
        raw_scores = self.model.decision_function(X)
        # decision_function возвращает отрицательные для аномалий
        # Нормализуем через сигмоиду: anomaly_score = 1 / (1 + exp(score))
        # Больше score = более аномально
        anomaly_scores = 1 / (1 + np.exp(raw_scores))
        
        preds = self.predict(X)
        return {
            "anomaly_score": float(np.mean(anomaly_scores)),
            "is_anomaly": bool(preds[0] == -1),
        }