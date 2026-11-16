"""
Реестр моделей: загрузка лучшей модели по метрикам.
Используется в API для выбора актуальной версии.
"""

from typing import Optional, Dict
from pathlib import Path
import json

import joblib


class ModelRegistry:
    """Реестр обученных моделей."""

    def __init__(self, models_dir: str = "artifacts/models", metrics_dir: str = "artifacts/metrics"):
        self.models_dir = Path(models_dir)
        self.metrics_dir = Path(metrics_dir)

    def list_models(self) -> list:
        """Список доступных моделей."""
        return [p.stem.replace("_label_encoder", "").replace(".joblib", "")
                for p in self.models_dir.glob("*.joblib")
                if "label_encoder" not in p.name]

    def get_best_model_name(self, metric: str = "macro_precision") -> Optional[str]:
        """Имя модели с лучшей метрикой."""
        best_name = None
        best_value = -1.0

        for metrics_file in self.metrics_dir.glob("*_metrics.json"):
            with open(metrics_file) as f:
                data = json.load(f)
            value = data.get("metrics", {}).get(metric, 0)
            if value > best_value:
                best_value = value
                best_name = data.get("model_name")

        return best_name

    def load_best(self, metric: str = "macro_precision") -> Dict:
        """Загрузить лучшую модель и энкодер."""
        name = self.get_best_model_name(metric)
        if name is None:
            raise FileNotFoundError("No trained models found in artifacts/models")

        model_path = self.models_dir / f"{name}.joblib"
        le_path = self.models_dir / f"{name}_label_encoder.joblib"

        return {
            "model": joblib.load(model_path),
            "label_encoder": joblib.load(le_path),
            "model_name": name,
        }