"""
Инференс модели. Используется в API.
Соответствует API-контракту v0.1:
- probability = 1 - P(normal)
- scheme_type = None для pass
- Возвращает версии артефактов
"""

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.core.versions import CLASS_MAPPING_VERSION, FEATURE_VERSION, MODEL_VERSION
from src.data.feature_engineering import FEATURE_COLUMNS
from src.models.class_mapping import (
    CLASS_MAPPING,
    PRIORITY_MAPPING,
    SCHEME_DESCRIPTIONS,
)
from src.models.model_registry import ModelRegistry

logger = logging.getLogger(__name__)

_PREDICTOR_CACHE: "ModelPredictor | None" = None

DEFAULT_THRESHOLD = 0.7
THRESHOLD_PATH = Path("artifacts/metrics/threshold.json")


def load_threshold(path: Path = THRESHOLD_PATH) -> float:
    """Порог review из artifacts/metrics/threshold.json (калибровка #31).

    Файла нет или он битый — прежний дефолт 0.7, чтобы инференс не падал
    в окружении без обученных артефактов.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        value = float(data["threshold"])
    except (OSError, ValueError, KeyError, TypeError):
        return DEFAULT_THRESHOLD
    return value if 0 <= value <= 1 else DEFAULT_THRESHOLD


class ModelPredictor:
    """Обёртка над моделью для инференса."""

    def __init__(self, model_path: str, le_path: str):
        self.model = joblib.load(model_path)
        self.le = joblib.load(le_path)
        self.class_names = list(self.le.classes_)
        self.threshold = load_threshold()

    def predict(self, X: pd.DataFrame) -> list[dict]:
        """
        Предсказание для батча. Возвращает список словарей по API-контракту.
        """
        proba = self.model.predict_proba(X)
        pred_encoded = self.model.predict(X)
        pred_labels = self.le.inverse_transform(pred_encoded)

        results = []
        for i, label in enumerate(pred_labels):
            label = str(label)

            # КОНТРАКТ: probability = 1 - P(normal)
            normal_idx = self.class_names.index("normal")
            fraud_probability = float(1.0 - proba[i, normal_idx])

            class_probs = {
                cls: float(proba[i, j])
                for j, cls in enumerate(self.class_names)
            }

            # Логика decision и scheme_type; порог — из threshold.json (#31)
            threshold = self.threshold if "threshold" in self.__dict__ else load_threshold()
            if fraud_probability < threshold:
                decision = "pass"
                priority = "none"
                final_scheme = None
                reasons = []
            else:
                decision = "review"
                # КОНТРАКТ: scheme_type = argmax среди 5 fraud-классов (исключая normal)
                fraud_classes = [cls for cls in self.class_names if cls != "normal"]
                fraud_indices = [self.class_names.index(cls) for cls in fraud_classes]
                fraud_probs = [proba[i, idx] for idx in fraud_indices]
                best_fraud_idx = int(np.argmax(fraud_probs))
                final_scheme = fraud_classes[best_fraud_idx]
                
                priority = PRIORITY_MAPPING.get(final_scheme, "low")
                reasons = self._review_reasons(
                    i, X, final_scheme, fraud_probability, threshold
                )

            results.append({
                "decision": decision,
                "priority": priority,
                "scheme_type": final_scheme,
                "probability": fraud_probability,
                "class_probabilities": class_probs,
                "reasons": reasons,
                "description": SCHEME_DESCRIPTIONS.get(label, ""),
                "model_version": MODEL_VERSION,
                "feature_version": FEATURE_VERSION,
                "class_mapping_version": CLASS_MAPPING_VERSION,
            })
        return results

    def predict_single(self, x: pd.DataFrame) -> dict:
        """Предсказание для одного заказа."""
        return self.predict(x)[0]

    def _review_reasons(
        self, row_index: int, X: pd.DataFrame, scheme_type: str, fraud_probability: float, threshold: float
    ) -> list[dict]:
        """Причины review: SHAP по предсказанному fraud-классу, fallback — контрактная заглушка.

        SHAP применим не ко всем моделям из реестра (например, для линейной
        нужен background, которого у инференса нет), поэтому любая ошибка
        объяснялки откатывается на прежнюю причину ml_multiclass, а не
        роняет предсказание.
        """
        try:
            explainer = self.__dict__.get("_shap_explainer")
            if explainer is None and "_shap_explainer" not in self.__dict__:
                from src.explanations.shap_explainer import ShapExplainer

                explainer = ShapExplainer(self.model, self.class_names)
                self._shap_explainer = explainer
            if explainer is not None:
                reasons = explainer.explain_row(X.iloc[[row_index]], scheme_type)
                if reasons:
                    return reasons
        except Exception as exc:  # noqa: BLE001 — любой сбой SHAP откатывается на заглушку
            logger.warning("SHAP-объяснение недоступно, fallback на ml_multiclass: %s", exc)
        return [
            {
                "feature": "ml_multiclass",
                "value": round(fraud_probability, 4),
                "norm": f"< {threshold}",
                "explanation": SCHEME_DESCRIPTIONS.get(scheme_type, ""),
            }
        ]


def _get_predictor() -> ModelPredictor | None:
    """Ленивая загрузка лучшей модели из ModelRegistry."""
    global _PREDICTOR_CACHE
    if _PREDICTOR_CACHE is not None:
        return _PREDICTOR_CACHE

    registry = ModelRegistry()
    best_name = registry.get_best_model_name()
    if best_name is None:
        return None

    model_path = registry.models_dir / f"{best_name}.joblib"
    le_path = registry.models_dir / f"{best_name}_label_encoder.joblib"
    if not model_path.exists() or not le_path.exists():
        return None

    _PREDICTOR_CACHE = ModelPredictor(str(model_path), str(le_path))
    return _PREDICTOR_CACHE


def get_predictor() -> ModelPredictor | None:
    """Публичный доступ к лучшей модели для API-зависимостей (None, пока артефактов нет)."""
    return _get_predictor()


def _mock_ml_response() -> dict:
    """Fallback-ответ с 6 классами, пока модель не обучена."""
    class_probs = {
        cls: (0.95 if cls == "normal" else 0.01)
        for cls in CLASS_MAPPING.values()
    }
    return {
        "decision": "pass",
        "priority": "none",
        "scheme_type": None,
        "probability": 0.05,
        "class_probabilities": class_probs,
        "reasons": [],
        "description": SCHEME_DESCRIPTIONS["normal"],
        "model_version": MODEL_VERSION,
        "feature_version": FEATURE_VERSION,
        "class_mapping_version": CLASS_MAPPING_VERSION,
    }


def predict_ml(features: dict) -> dict:
    """Единая точка входа для /predict в FastAPI."""
    predictor = _get_predictor()
    if predictor is None:
        return _mock_ml_response()

    row = {col: features.get(col, 0.0) for col in FEATURE_COLUMNS}
    X = pd.DataFrame([row])

    expected_n = getattr(predictor.model, "n_features_in_", X.shape[1])
    if X.shape[1] != expected_n:
        return _mock_ml_response()

    return predictor.predict_single(X)