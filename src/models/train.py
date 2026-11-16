"""
Каркас обучения мультиклассовой модели.
Ограничения: time split (не random), multiclass (не binary), без SMOTE.
"""

from typing import Tuple, Dict, Any
from pathlib import Path

import pandas as pd
import numpy as np
import yaml
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, precision_score

from src.models.class_mapping import CLASS_MAPPING, LABEL_COLUMN, DATE_COLUMN
from src.data.feature_engineering import FEATURE_COLUMNS


def time_split(
    df: pd.DataFrame,
    date_column: str = DATE_COLUMN,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Разбиение по времени: train -> val -> test. Без shuffle."""
    df = df.sort_values(date_column).reset_index(drop=True)
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]


def load_model_config(config_path: str) -> Dict[str, Any]:
    """Загрузка конфига модели из YAML."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_model(model_type: str, params: Dict[str, Any]):
    """Создание модели по типу и параметрам из конфига."""
    if model_type == "logistic_regression":
        return LogisticRegression(
            max_iter=params.get("max_iter", 1000),
            class_weight="balanced",
            C=params.get("C", 1.0),
            random_state=42,
        )
    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=params.get("n_estimators", 100),
            max_depth=params.get("max_depth", None),
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    if model_type == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            n_estimators=params.get("n_estimators", 100),
            learning_rate=params.get("learning_rate", 0.1),
            max_depth=params.get("max_depth", -1),
            objective="multiclass",
            num_class=params.get("num_class", 6),
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model_type: {model_type}")


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str,
    params: Dict[str, Any],
) -> Tuple[object, LabelEncoder]:
    """Обучение модели. Возвращает (model, label_encoder)."""
    le = LabelEncoder()
    le.fit(list(CLASS_MAPPING.values()))
    y_train_encoded = le.transform(y_train)

    model = create_model(model_type, params)
    model.fit(X_train, y_train_encoded)
    return model, le


def evaluate_model(
    model: object,
    le: LabelEncoder,
    X: pd.DataFrame,
    y: pd.Series,
) -> Dict[str, Any]:
    """Оценка модели. Главная метрика — macro precision."""
    y_encoded = le.transform(y)
    y_pred_encoded = model.predict(X)

    report = classification_report(y_encoded, y_pred_encoded, output_dict=True, zero_division=0)
    macro_precision = precision_score(y_encoded, y_pred_encoded, average="macro", zero_division=0)

    per_class = {}
    for cls_name in CLASS_MAPPING.values():
        cls_id = le.transform([cls_name])[0]
        cls_id_str = str(cls_id)
        if cls_id_str in report:
            per_class[cls_name] = report[cls_id_str]["precision"]

    return {
        "macro_precision": float(macro_precision),
        "per_class_precision": per_class,
        "accuracy": float(report["accuracy"]),
    }


def save_model(model: object, le: LabelEncoder, output_dir: str, model_name: str) -> str:
    """Сохранение модели и энкодера. Возвращает путь к модели."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model_path = output_path / f"{model_name}.joblib"
    le_path = output_path / f"{model_name}_label_encoder.joblib"

    joblib.dump(model, model_path)
    joblib.dump(le, le_path)

    print(f"Model saved: {model_path}")
    print(f"Label encoder saved: {le_path}")
    return str(model_path)