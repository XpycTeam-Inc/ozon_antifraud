"""
Сборка матрицы признаков: сырые таблицы -> features.parquet + labels.parquet.

Usage:
    python scripts/build_features.py [--n-samples 1000] [--output-dir data/features]

features.parquet: ключи order_id/account_id + ровно 19 колонок FEATURE_COLUMNS.
labels.parquet: order_id/account_id + метка scheme_type и created_at заказа
отдельно от матрицы X (он нужен только для time_split и в признаки не входит).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.feature_engineering import FEATURE_COLUMNS, compute_all_features
from src.data.load import load_raw_tables
from src.data.preprocess import preprocess_tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 19-feature parquet dataset")
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--output-dir", default="data/features")
    args = parser.parse_args()

    tables = preprocess_tables(load_raw_tables(args.n_samples))
    features_df = compute_all_features(
        tables["orders"],
        tables["accounts"],
        tables["ip_events"],
        tables["dev_events"],
        tables["bans"],
        tables["pvz_cases"],
    )

    missing = [col for col in FEATURE_COLUMNS if col not in features_df.columns]
    if missing:
        raise ValueError(f"Не хватает колонок в признаках: {missing}")
    nan_columns = features_df[FEATURE_COLUMNS].isna().any()
    if nan_columns.any():
        bad = nan_columns[nan_columns].index.tolist()
        raise ValueError(f"NaN в признаках (sentinel 9999 вместо NaN): {bad}")

    features_out = features_df[["order_id", "account_id", *FEATURE_COLUMNS]]
    labels_out = tables["orders"][["order_id", "account_id", "created_at"]].merge(
        tables["accounts"][["account_id", "scheme_type"]], on="account_id", how="left"
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    features_path = output_dir / "features.parquet"
    labels_path = output_dir / "labels.parquet"
    features_out.to_parquet(features_path, index=False)
    labels_out.to_parquet(labels_path, index=False)
    print(f"Saved {features_path} shape={features_out.shape}")
    print(f"Saved {labels_path} shape={labels_out.shape}")


if __name__ == "__main__":
    main()
