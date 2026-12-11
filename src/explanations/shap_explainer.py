"""SHAP-объяснения предсказания: Top-3-5 причин по предсказанному fraud-классу.

Формат причин — контрактный reasons из API v0.1: feature/value/norm/explanation,
где norm — человеческий ориентир из Feature Contract v1.1, а не порог модели.
"""

import numpy as np
import pandas as pd

from src.data.feature_engineering import FEATURE_COLUMNS

FEATURE_NORMS = {
    "account_age_days": "обычно > 30",
    "order_count_before_order": "обычно > 5",
    "buyout_rate_smoothed": "обычно > 0.7",
    "refusal_at_opening_rate_90d": "обычно < 0.1",
    "empty_parcel_client_fault_count_180d": "обычно 0",
    "substitution_client_fault_count_180d": "обычно 0",
    "pvz_fault_client_rate": "обычно < 0.3",
    "ban_count_self": "обычно 0",
    "days_since_own_ban": "обычно > 90",
    "related_accounts_count_ip_30d": "обычно < 3",
    "related_accounts_count_device_30d": "обычно < 3",
    "related_bans_count": "обычно 0",
    "days_since_related_ban": "обычно > 90",
    "linked_bad_acc_share": "обычно < 0.15",
    "device_previously_used_by_fraud": "обычно 0",
    "ip_previously_used_by_fraud": "обычно 0",
    "product_rarity_score": "обычно частый товар",
    "variant_rarity_score": "обычно частый товар",
    "same_product_or_variant_after_related_ban": "обычно 0",
}


class ShapExplainer:
    """SHAP поверх обученной модели: деревья — TreeExplainer, линейная — LinearExplainer.

    Для линейной модели нужен background (выборка, относительно которой
    считаются вклады); без него создание объяснялки упадёт, и вызывающий
    код откатится на обычную причину ml_multiclass.
    """

    def __init__(self, model, class_names: list[str], background: pd.DataFrame | None = None):
        import shap

        self.class_names = list(class_names)
        try:
            self._explainer = shap.TreeExplainer(model)
        except Exception:
            if background is None:
                raise
            self._explainer = shap.LinearExplainer(model, background)

    def shap_values_for_class(self, X: pd.DataFrame, class_name: str) -> np.ndarray:
        """Вклады SHAP одного класса для единственной строки X."""
        raw = self._explainer(X)
        values = getattr(raw, "values", raw)
        class_index = self.class_names.index(class_name)
        if isinstance(values, (list, tuple)):
            return np.asarray(values[class_index], dtype=float)[0]
        array = np.asarray(values, dtype=float)
        if array.ndim == 3:
            return array[0, :, class_index]
        if array.ndim == 2:
            return array[0]
        raise ValueError(f"Неожиданная форма SHAP-значений: {array.shape}")

    def explain_row(
        self, row, predicted_class: str, top_n: int = 5
    ) -> list[dict]:
        """Top-3-5 причин по убыванию абсолютного вклада в predicted_class."""
        if isinstance(row, dict):
            X = pd.DataFrame([row])[FEATURE_COLUMNS]
        elif isinstance(row, pd.Series):
            X = row.to_frame().T[FEATURE_COLUMNS]
        else:
            X = row[FEATURE_COLUMNS]
        values = self.shap_values_for_class(X, predicted_class)

        ranked = [int(i) for i in np.argsort(-np.abs(values)) if abs(values[i]) > 1e-12]
        ranked = ranked[:top_n]
        if len(ranked) < 3:
            for i in np.argsort(-np.abs(values)):
                if int(i) not in ranked:
                    ranked.append(int(i))
                if len(ranked) >= 3:
                    break

        reasons = []
        for i in ranked:
            feature = FEATURE_COLUMNS[i]
            reasons.append(
                {
                    "feature": feature,
                    "value": round(float(X.iloc[0][feature]), 4),
                    "norm": FEATURE_NORMS[feature],
                    "explanation": (
                        f"Вклад в класс {predicted_class}: {values[i]:+.3f}"
                    ),
                }
            )
        return reasons
