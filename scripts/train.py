"""
Скрипт запуска обучения multiclass модели.
Пока использует синтетические данные — потом подключим реальные от Data Engineer.

Usage:
    python scripts/train.py --config configs/model_lr.yaml
    python scripts/train.py --config configs/model_rf.yaml
    python scripts/train.py --config configs/model_lgbm.yaml
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import argparse
import pandas as pd
import numpy as np

from src.models.train import (
    time_split,
    load_model_config,
    train_model,
    evaluate_model,
    save_model,
)
from src.models.evaluate import save_metrics_report
from src.models.class_mapping import CLASS_MAPPING, LABEL_COLUMN, DATE_COLUMN, NUM_CLASSES
from src.data.feature_engineering import compute_features, FEATURE_COLUMNS

def load_data():
    """Загрузка данных. Приоритет: parquet от DE, fallback: синтетика."""
    features_path = Path("data/processed/features_final.parquet")
    labels_path = Path("data/processed/labels_final.parquet")
    
    if features_path.exists() and labels_path.exists():
        print("Loading data from DE parquet...")
        features = pd.read_parquet(features_path)
        labels = pd.read_parquet(labels_path)
        df = features.merge(labels, on=['order_id', 'account_id'], how='left')
        return df
    else:
        print("Parquet not found, using synthetic data...")
        return generate_synthetic_data(n_samples=5000)

def generate_synthetic_data(n_samples: int = 5000) -> pd.DataFrame:
    """Синтетические данные для тестирования пайплайна."""
    np.random.seed(42)

    data = {
        "order_id": range(n_samples),
        "order_date": pd.date_range("2024-01-01", periods=n_samples, freq="10min"),
        "account_id": np.random.randint(1, 500, n_samples),
        "ip_hash": [f"ip_{i}" for i in np.random.randint(1, 200, n_samples)],
        "device_hash": [f"dev_{i}" for i in np.random.randint(1, 300, n_samples)],
        "account_created_at": pd.date_range("2023-01-01", periods=n_samples, freq="1h"),
        "is_bought": np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
        "is_banned_self": np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
        "is_banned_linked": np.random.choice([0, 1], n_samples, p=[0.85, 0.15]),
        "pvz_incident": np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
        "pvz_fault_client": np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        "is_fraud": np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
        "is_new_account": np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        "days_since_last_ban": np.random.exponential(60, n_samples),
        "item_rarity": np.random.uniform(0, 1, n_samples),
    }

    df = pd.DataFrame(data)

    class_probs = [0.6, 0.1, 0.08, 0.07, 0.08, 0.07]
    df[LABEL_COLUMN] = np.random.choice(
        list(CLASS_MAPPING.values()), n_samples, p=class_probs
    )

    return df

def main(model_config_path: str):
    print("=" * 60)
    print("OZON Antifraud - Multiclass Training Pipeline")
    print("=" * 60)

    print(f"\n[1/7] Loading config: {model_config_path}")
    config = load_model_config(model_config_path)
    model_type = config["model_type"]
    params = config["params"]
    print(f"      Model: {model_type}")
    print(f"      Params: {params}")

    # 2. Загрузка данных
    print("\n[2/7] Generating synthetic data...")
    raw_df = load_data()
    print(f"      Raw shape: {raw_df.shape}")
    print(f"      Class distribution: {raw_df[LABEL_COLUMN].value_counts().to_dict()}")

    # Проверка: 6 классов (не 2!)
    n_classes = raw_df[LABEL_COLUMN].nunique()
    if n_classes != NUM_CLASSES:
        raise AssertionError(
            f"Expected {NUM_CLASSES} classes, got {n_classes}. "
            "Binary model is forbidden by spec."
        )
    print(f"      Multiclass check passed: {n_classes} classes")

    # Вычисление признаков
    print("\n[2.5/7] Computing features...")
    df = compute_features(raw_df, raw_df)  # пока используем те же данные
    df[LABEL_COLUMN] = raw_df[LABEL_COLUMN]
    df[DATE_COLUMN] = raw_df[DATE_COLUMN]
    print(f"      Features shape: {df.shape}")
    print(f"      Feature columns: {list(df.columns)}")

    print("\n[3/7] Time split (train/val/test)...")
    train, val, test = time_split(df, date_column=DATE_COLUMN)
    print(f"      Train: {len(train)} ({len(train)/len(df)*100:.0f}%)")
    print(f"      Val:   {len(val)} ({len(val)/len(df)*100:.0f}%)")
    print(f"      Test:  {len(test)} ({len(test)/len(df)*100:.0f}%)")

    feature_cols = FEATURE_COLUMNS
    X_train = train[feature_cols]
    y_train = train[LABEL_COLUMN]
    X_val = val[feature_cols]
    y_val = val[LABEL_COLUMN]
    X_test = test[feature_cols]
    y_test = test[LABEL_COLUMN]

    print(f"\n[4/7] Features: {len(feature_cols)}")
    print(f"      {feature_cols}")

    print(f"\n[5/7] Training {model_type}...")
    model, le = train_model(X_train, y_train, model_type, params)

    print("\n[6/7] Evaluation (validation set)...")
    metrics = evaluate_model(model, le, X_val, y_val)
    print(f"      MACRO PRECISION: {metrics['macro_precision']:.4f} (primary metric)")
    print("      Per-class precision:")
    for cls, prec in metrics["per_class_precision"].items():
        print(f"        {cls:30s}: {prec:.4f}")

    test_metrics = evaluate_model(model, le, X_test, y_test)
    print(f"      MACRO PRECISION (test): {test_metrics['macro_precision']:.4f}")

    print("\n[7/7] Saving model and metrics...")
    model_name = f"{model_type}_baseline"
    save_model(model, le, "artifacts/models", model_name)

    all_metrics = {**metrics, "test_macro_precision": test_metrics["macro_precision"]}
    save_metrics_report(
        all_metrics,
        "artifacts/metrics",
        model_name,
        model_type,
        params,
    )

    print("\n" + "=" * 60)
    print("Training complete")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train multiclass model")
    parser.add_argument(
        "--config",
        default="configs/model_lr.yaml",
        help="Path to model config YAML",
    )
    args = parser.parse_args()
    main(args.config)