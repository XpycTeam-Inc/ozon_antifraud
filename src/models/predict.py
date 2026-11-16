"""
Инференс модели. Используется в API.
Загружает модель и энкодер из artifacts.
"""

from typing import Dict, List
from pathlib import Path

import joblib
import numpy as np

from src.models.class_mapping import (
    CLASS_MAPPING,
    CLASS_NAMES,
    PRIORITY_MAPPING,
    SCHEME_DESCRIPTIONS,
)


class ModelPredictor:
    """Обёртка над моделью для инференса."""

    def __init__(self, model_path: str, le_path: str):
        self.model = joblib.load(model_path)
        self.le = joblib.load(le_path)
        self.class_names = list(CLASS_MAPPING.values())

    def predict(self, X) -> List[Dict]:
        """
        Предсказание для батча. Возвращает список словарей с полями API-контракта.
        """
        proba = self.model.predict_proba(X)
        pred_encoded = self.model.predict(X)
        pred_labels = self.le.inverse_transform(pred_encoded)

        results = []
        for i, label in enumerate(pred_labels):
            label = str(label)
            probabilities = {
                cls: float(proba[i, j])
                for j, cls in enumerate(self.class_names)
            }
            results.append({
                "scheme_type": label if label != "normal" else "не определён",
                "decision": "review" if label != "normal" else "pass",
                "priority": PRIORITY_MAPPING.get(label, "low"),
                "probability": float(max(proba[i])),
                "class_probabilities": probabilities,
                "description": SCHEME_DESCRIPTIONS.get(label, ""),
            })
        return results

    def predict_single(self, x) -> Dict:
        """Предсказание для одного заказа."""
        return self.predict(x)[0]