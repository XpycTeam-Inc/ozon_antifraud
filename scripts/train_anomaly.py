"""
Обучение детектора аномалий (Isolation Forest) на нормальных заказах.
Третий слой системы: правила -> ML -> аномалии.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.data.feature_engineering import compute_features
from src.models.anomaly import AnomalyDetector
from src.models.class_mapping import LABEL_COLUMN


def generate_normal_data(n_samples: int = 3000) -> pd.DataFrame:
    """Синтетические нормальные заказы для обучения детектора."""
    np.random.seed(42)
    data = {
        "order_id": range(n_samples),
        "order_date": pd.date_range("2024-01-01", periods=n_samples, freq="10min"),
        "account_id": np.random.randint(1, 500, n_samples),
        "ip_hash": [f"ip_{i}" for i in np.random.randint(1, 200, n_samples)],
        "device_hash": [f"dev_{i}" for i in np.random.randint(1, 300, n_samples)],
        "account_created_at": pd.date_range("2023-01-01", periods=n_samples, freq="1h"),
        "is_bought": np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
        "is_banned_self": np.zeros(n_samples, dtype=int),
        "is_banned_linked": np.zeros(n_samples, dtype=int),
        "pvz_incident": np.zeros(n_samples, dtype=int),
        "pvz_fault_client": np.zeros(n_samples, dtype=int),
        "is_fraud": np.zeros(n_samples, dtype=int),
        "is_new_account": np.zeros(n_samples, dtype=int),
        "days_since_last_ban": np.full(n_samples, 999.0),
        "item_rarity": np.random.uniform(0.3, 0.7, n_samples),
    }
    df = pd.DataFrame(data)
    df[LABEL_COLUMN] = "normal"
    return df


def main():
    print("=" * 60)
    print("Training Anomaly Detector (Isolation Forest)")
    print("=" * 60)

    print("\n[1/4] Generating normal data...")
    raw_df = generate_normal_data(n_samples=3000)
    print(f"      Shape: {raw_df.shape}")

    print("\n[2/4] Computing features...")
    X = compute_features(raw_df, raw_df)
    print(f"      Features shape: {X.shape}")

    print("\n[3/4] Training Isolation Forest...")
    detector = AnomalyDetector(contamination=0.05, random_state=42)
    detector.fit(X)

    print("\n[4/4] Testing on synthetic anomaly...")
    anomaly_sample = pd.DataFrame([{
        "order_id": 99999,
        "order_date": pd.Timestamp("2024-01-02"),
        "account_id": 999,
        "ip_hash": "ip_999",
        "device_hash": "dev_999",
        "account_created_at": pd.Timestamp("2024-01-01"),
        "is_bought": 0,
        "is_banned_self": 1,
        "is_banned_linked": 1,
        "pvz_incident": 1,
        "pvz_fault_client": 1,
        "is_fraud": 1,
        "is_new_account": 1,
        "days_since_last_ban": 5,
        "item_rarity": 0.95,
    }])
    X_anomaly = compute_features(anomaly_sample, raw_df)
    result = detector.to_api_response(X_anomaly)
    print(f"      Anomaly score: {result['anomaly_score']:.4f}")
    print(f"      Is anomaly: {result['is_anomaly']}")

    detector.save("artifacts/models/anomaly_detector.joblib")
    print("\nTraining complete")


if __name__ == "__main__":
    main()




