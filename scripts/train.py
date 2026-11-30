"""
Скрипт запуска обучения multiclass модели.
Использует feature_engineering от DE (19 признаков, контракт v1.1).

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
from src.models.class_mapping import CLASS_MAPPING, LABEL_COLUMN, NUM_CLASSES

# 19 канонических признаков из контракта v1.1
FEATURE_COLUMNS = [
    "account_age_days",
    "order_count_before_order",
    "buyout_rate_smoothed",
    "refusal_at_opening_rate_90d",
    "empty_parcel_client_fault_count_180d",
    "substitution_client_fault_count_180d",
    "pvz_fault_client_rate",
    "ban_count_self",
    "days_since_own_ban",
    "related_accounts_count_ip_30d",
    "related_accounts_count_device_30d",
    "related_bans_count",
    "days_since_related_ban",
    "linked_bad_acc_share",
    "device_previously_used_by_fraud",
    "ip_previously_used_by_fraud",
    "product_rarity_score",
    "variant_rarity_score",
    "same_product_or_variant_after_related_ban",
]

DATE_COLUMN = "created_at"


def load_data(n_samples: int = 1000) -> pd.DataFrame:
    """Загрузка данных. Приоритет: parquet от DE, fallback: синтетика Ромы."""
    features_path = Path("data/processed/features_final.parquet")
    labels_path = Path("data/processed/labels_final.parquet")

    if features_path.exists() and labels_path.exists():
        print("Loading data from DE parquet...")
        features = pd.read_parquet(features_path)
        labels = pd.read_parquet(labels_path)
        df = features.merge(labels, on=["order_id", "account_id"], how="left")
        return df
    else:
        print("Parquet not found, generating synthetic data (DE generator)...")
        from src.synthetic_generator import generate_synthetic_data
        from src.data.feature_engineering import compute_all_features

        accounts, orders, ip_events, dev_events, bans, pvz_cases = generate_synthetic_data(n_samples)

        # Считаем 19 признаков по контракту v1.1
        features_df = compute_all_features(orders, accounts, ip_events, dev_events, bans, pvz_cases)

        # Добавляем created_at для time split
        features_df = features_df.merge(
            orders[["order_id", "created_at"]], on="order_id", how="left"
        )

        # Добавляем target из accounts
        labels_df = accounts[["account_id", "scheme_type"]].copy()
        labels_df = labels_df.rename(columns={"scheme_type": LABEL_COLUMN})

        df = features_df.merge(labels_df, on="account_id", how="left")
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
    print("\n[2/7] Loading data...")
    df = load_data(n_samples=1000)
    print(f"      Shape: {df.shape}")
    print(f"      Columns: {df.columns.tolist()}")

    # Проверка: 6 классов (не 2!)
    n_classes = df[LABEL_COLUMN].nunique()
    if n_classes != NUM_CLASSES:
        raise AssertionError(
            f"Expected {NUM_CLASSES} classes, got {n_classes}. "
            "Binary model is forbidden by spec."
        )
    print(f"      Multiclass check passed: {n_classes} classes")

    # Проверка признаков
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise AssertionError(f"Missing feature columns: {missing}")
    print(f"\n[2.5/7] Feature contract check passed: {len(FEATURE_COLUMNS)} features")

    print("\n[3/7] Time split (train/val/test)...")
    train, val, test = time_split(df, date_column=DATE_COLUMN)
    print(f"      Train: {len(train)} ({len(train)/len(df)*100:.0f}%)")
    print(f"      Val:   {len(val)} ({len(val)/len(df)*100:.0f}%)")
    print(f"      Test:  {len(test)} ({len(test)/len(df)*100:.0f}%)")

    X_train = train[FEATURE_COLUMNS]
    y_train = train[LABEL_COLUMN]
    X_val = val[FEATURE_COLUMNS]
    y_val = val[LABEL_COLUMN]
    X_test = test[FEATURE_COLUMNS]
    y_test = test[LABEL_COLUMN]

    print(f"\n[4/7] Features: {len(FEATURE_COLUMNS)}")
    print(f"      {FEATURE_COLUMNS}")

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