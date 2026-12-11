"""
Калибровка порога review на validation под precision@K (top 5%).

Usage:
    python scripts/calibrate_threshold.py

Обучает baseline LR/RF/LightGBM на train-сплите (как scripts/train.py),
выбирает лучшую по macro_precision на validation и считает для неё
precision@K (top 5%, metrics.md) как ранговую метрику очереди. Операционный
порог при этом выбирается не границей top-5% — на уверенных скорах модели
она вырождается к ~1.0 и почти всё уходит в pass, — а сеткой по validation:
берётся порог с максимальным macro_precision уже после решения pass/review
(pass = normal, review = argmax среди fraud-классов), при равенстве — меньший.

Артефакты: artifacts/models/{model}_baseline.joblib по каждой модели,
artifacts/metrics/{model}_baseline_metrics.json по каждой модели,
artifacts/metrics/threshold.json и metrics.json по лучшей модели.
В git они не попадают (artifacts/* в .gitignore), скрипт пересоздаёт их на месте.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score

from src.data.feature_engineering import FEATURE_COLUMNS, compute_all_features
from src.data.load import load_raw_tables
from src.data.preprocess import preprocess_tables
from src.models.class_mapping import CLASS_MAPPING
from src.models.evaluate import save_metrics_report
from src.models.train import (
    evaluate_model,
    load_model_config,
    save_model,
    time_split,
    train_model,
)

CONFIGS = ["configs/model_lr.yaml", "configs/model_rf.yaml", "configs/model_lgbm.yaml"]
TOP_FRACTION = 0.05


def load_dataset() -> pd.DataFrame:
    features_path = Path("data/processed/features_final.parquet")
    labels_path = Path("data/processed/labels_final.parquet")
    if features_path.exists() and labels_path.exists():
        print("Loading frozen dataset from data/processed/ ...")
        features = pd.read_parquet(features_path)
        labels = pd.read_parquet(labels_path)
        return features.merge(labels, on=["order_id", "account_id"], how="left")

    print("Frozen dataset not found, building from synthetic tables ...")
    tables = preprocess_tables(load_raw_tables())
    features_df = compute_all_features(
        tables["orders"],
        tables["accounts"],
        tables["ip_events"],
        tables["dev_events"],
        tables["bans"],
        tables["pvz_cases"],
    )
    features_df = features_df.merge(
        tables["orders"][["order_id", "created_at"]], on="order_id", how="left"
    )
    labels_df = tables["accounts"][["account_id", "scheme_type"]]
    return features_df.merge(labels_df, on="account_id", how="left")


def fraud_probabilities(model, le, X: pd.DataFrame) -> np.ndarray:
    proba = model.predict_proba(X)
    normal_idx = list(le.classes_).index("normal")
    return 1.0 - proba[:, normal_idx]


def precision_at_k(scores: np.ndarray, y_true: pd.Series, fraction: float = TOP_FRACTION) -> tuple[float, int, float]:
    """precision@K, K = ceil(fraction * N); порог — скор на границе top-K."""
    k = max(1, math.ceil(fraction * len(scores)))
    order = np.argsort(-scores, kind="stable")
    top_scores = scores[order[:k]]
    threshold = float(top_scores[-1])
    is_fraud = (y_true.to_numpy()[order[:k]] != "normal")
    return float(is_fraud.mean()), k, threshold


def metrics_at_threshold(model, le, X: pd.DataFrame, y_true: pd.Series, threshold: float) -> dict:
    """argmax-метрики, когда решение pass/review принимает порог, а не argmax модели."""
    proba = model.predict_proba(X)
    class_names = list(le.classes_)
    fraud_classes = [cls for cls in class_names if cls != "normal"]
    fraud_idx = [class_names.index(cls) for cls in fraud_classes]
    scores = fraud_probabilities(model, le, X)

    predicted = []
    for i, score in enumerate(scores):
        if score < threshold:
            predicted.append("normal")
        else:
            predicted.append(fraud_classes[int(np.argmax(proba[i, fraud_idx]))])

    y_encoded = le.transform(y_true)
    pred_encoded = le.transform(predicted)
    return {
        "macro_precision": float(
            precision_score(y_encoded, pred_encoded, average="macro", zero_division=0)
        ),
        "n_predicted_review": int(sum(1 for score in scores if score >= threshold)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate review threshold on validation")
    parser.add_argument("--output-dir", default="artifacts/metrics")
    parser.add_argument("--models-dir", default="artifacts/models")
    args = parser.parse_args()

    df = load_dataset()
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Не хватает колонок в признаках: {missing}")

    train, val, test = time_split(df, date_column="created_at")
    print(f"train={len(train)} val={len(val)} test={len(test)}")

    results = []
    for config_path in CONFIGS:
        config = load_model_config(config_path)
        model, le = train_model(train[FEATURE_COLUMNS], train["scheme_type"], config["model_type"], config["params"])
        val_metrics = evaluate_model(model, le, val[FEATURE_COLUMNS], val["scheme_type"])
        scores = fraud_probabilities(model, le, val[FEATURE_COLUMNS])
        pk, k, _ = precision_at_k(scores, val["scheme_type"])
        model_name = f"{config['model_type']}_baseline"
        save_model(model, le, args.models_dir, model_name)
        save_metrics_report(
            {**val_metrics, "precision_at_k": pk},
            args.output_dir,
            model_name,
            config["model_type"],
            config["params"],
        )
        results.append(
            {
                "model_name": model_name,
                "model_type": config["model_type"],
                "params": config["params"],
                "model": model,
                "le": le,
                "val_metrics": val_metrics,
                "precision_at_k": pk,
                "k": k,
                "scores": scores,
            }
        )
        print(
            f"{model_name}: val macro_precision={val_metrics['macro_precision']:.4f} "
            f"precision@{k}={pk:.4f}"
        )

    best = max(results, key=lambda result: result["val_metrics"]["macro_precision"])

    scan = []
    for candidate in np.arange(0.05, 1.0, 0.05):
        scanned = metrics_at_threshold(
            best["model"], best["le"], val[FEATURE_COLUMNS], val["scheme_type"], float(candidate)
        )
        scan.append((float(candidate), scanned))
    threshold, at_threshold = max(scan, key=lambda item: item[1]["macro_precision"])
    threshold = round(threshold, 4)
    test_metrics = evaluate_model(
        best["model"], best["le"], test[FEATURE_COLUMNS], test["scheme_type"]
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    threshold_payload = {
        "threshold": threshold,
        "criterion": "max_macro_precision_at_threshold_on_validation_grid_0.05_step",
        "precision_at_k": best["precision_at_k"],
        "k": best["k"],
        "n_validation": len(val),
        "best_model": best["model_name"],
        "macro_precision_at_threshold": at_threshold["macro_precision"],
        "n_predicted_review_at_threshold": at_threshold["n_predicted_review"],
    }
    (output_dir / "threshold.json").write_text(
        json.dumps(threshold_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    metrics_payload = {
        "model_name": best["model_name"],
        "model_type": best["model_type"],
        "params": best["params"],
        "metrics": {
            **best["val_metrics"],
            "test_macro_precision": test_metrics["macro_precision"],
            "precision_at_k": best["precision_at_k"],
            "threshold": threshold,
            "macro_precision_at_threshold": at_threshold["macro_precision"],
        },
        "classes": list(CLASS_MAPPING.values()),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Best model: {best['model_name']}")
    print(f"Threshold (max macro_precision on validation grid): {threshold:.4f}")
    print(f"Precision@{best['k']}: {best['precision_at_k']:.4f}")
    print(f"Saved {output_dir / 'threshold.json'} and {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
