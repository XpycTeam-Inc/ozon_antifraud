"""
Заморозка финального датасета для обучения и демо.

Usage:
    python scripts/freeze_dataset.py [--n-samples 1000] [--output-dir data/processed]

Пишет features_final.parquet (ключи + 19 признаков FEATURE_COLUMNS) и
labels_final.parquet (order_id/account_id, метка scheme_type, created_at
отдельно от матрицы X для time_split) — ровно те файлы, которые ждёт
scripts/train.py. Рядом кладёт dataset_manifest.json с версией данных
DATA_VERSION, счётчиками классов, sentinel и sha256 файлов.
Сами parquet в git не попадают (data/processed/* в .gitignore):
датасет пересобирается этим скриптом, в репозитории живут скрипт,
версия и отчёт качества в docs/dataset_report.md.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.versions import DATA_VERSION
from src.data.feature_engineering import FEATURE_COLUMNS, compute_all_features
from src.data.load import load_raw_tables
from src.data.preprocess import preprocess_tables


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze final dataset (DATA_VERSION)")
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--output-dir", default="data/processed")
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
    if features_df[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("NaN в признаках финального датасета")

    features_out = features_df[["order_id", "account_id", *FEATURE_COLUMNS]]
    labels_out = tables["orders"][["order_id", "account_id", "created_at"]].merge(
        tables["accounts"][["account_id", "scheme_type"]], on="account_id", how="left"
    )
    if labels_out["scheme_type"].isna().any():
        raise ValueError("Не всем заказам нашлась метка scheme_type")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    features_path = output_dir / "features_final.parquet"
    labels_path = output_dir / "labels_final.parquet"
    features_out.to_parquet(features_path, index=False)
    labels_out.to_parquet(labels_path, index=False)

    manifest = {
        "data_version": DATA_VERSION,
        "n_accounts": len(tables["accounts"]),
        "n_orders": len(labels_out),
        "feature_columns": FEATURE_COLUMNS,
        "classes_by_orders": {
            str(name): int(count)
            for name, count in labels_out["scheme_type"].value_counts().sort_index().items()
        },
        "sentinel_9999_rows": {
            "days_since_own_ban": int((features_out["days_since_own_ban"] == 9999).sum()),
            "days_since_related_ban": int((features_out["days_since_related_ban"] == 9999).sum()),
        },
        "nan_in_features": int(features_out[FEATURE_COLUMNS].isna().sum().sum()),
        "files": {
            features_path.name: {"rows": len(features_out), "sha256": _sha256(features_path)},
            labels_path.name: {"rows": len(labels_out), "sha256": _sha256(labels_path)},
        },
    }
    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved {features_path} shape={features_out.shape}")
    print(f"Saved {labels_path} shape={labels_out.shape}")
    print(f"Saved {manifest_path}")
    print(f"DATA_VERSION={DATA_VERSION}")


if __name__ == "__main__":
    main()
