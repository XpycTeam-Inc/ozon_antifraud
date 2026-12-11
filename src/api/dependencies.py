"""Зависимости API: история заказов, модели и детектор аномалий.

Пока нет боевого хранилища заказов, история для /predict собирается из тех же
синтетических таблиц, что и в scripts/build_features.py: load_raw_tables +
preprocess_tables, дальше лениво и один раз на процесс. Заказ ищется в orders,
нет заказа — 404. Как только появится настоящее хранилище, поменяется только
get_history_tables, расчёт признаков в /predict не тронет.
"""

import logging
import sqlite3
from pathlib import Path

import pandas as pd

from src.core.versions import CLASS_MAPPING_VERSION
from src.data.feature_engineering import (
    FEATURE_COLUMNS,
    calculate_pit_features,
    compute_all_features,
)
from src.data.load import load_raw_tables
from src.data.preprocess import preprocess_tables
from src.models.anomaly import AnomalyDetector
from src.models.predict import ModelPredictor, get_predictor

logger = logging.getLogger(__name__)

class_mapping_version = CLASS_MAPPING_VERSION

REVIEWS_DB = Path("data/reviews/reviews.db")
ANOMALY_ARTIFACT = Path("artifacts/models/anomaly_detector.joblib")
ANOMALY_FIT_SAMPLE = 200

_history_tables: dict[str, pd.DataFrame] | None = None
_anomaly_detector: AnomalyDetector | None = None


def load_artifacts() -> None:
    # Тяжёлое грузим лениво в момент первого /predict (predict_ml так же делает
    # с моделью), на старте только версии подтягиваем для /health.
    logger.info(
        "Артефакты: class_mapping=%s, модели и детектор аномалий загрузятся лениво",
        class_mapping_version,
    )


def get_history_tables() -> dict[str, pd.DataFrame]:
    global _history_tables
    if _history_tables is None:
        _history_tables = preprocess_tables(load_raw_tables())
    return _history_tables


def get_model_predictor() -> ModelPredictor | None:
    """Лучшая обученная модель из ModelRegistry или None, если артефактов ещё нет."""
    return get_predictor()


def get_anomaly_detector() -> AnomalyDetector:
    """Детектор аномалий: сохранённый артефакт, иначе fit на нормальных заказах."""
    global _anomaly_detector
    if _anomaly_detector is not None:
        return _anomaly_detector
    if ANOMALY_ARTIFACT.exists():
        _anomaly_detector = AnomalyDetector.load(str(ANOMALY_ARTIFACT))
        return _anomaly_detector

    tables = get_history_tables()
    normal_account_ids = tables["accounts"].loc[
        tables["accounts"]["scheme_type"] == "normal", "account_id"
    ]
    normal_orders = tables["orders"][
        tables["orders"]["account_id"].isin(normal_account_ids)
    ].head(ANOMALY_FIT_SAMPLE)
    normal_features = compute_all_features(
        normal_orders,
        tables["accounts"],
        tables["ip_events"],
        tables["dev_events"],
        tables["bans"],
        tables["pvz_cases"],
    )
    _anomaly_detector = AnomalyDetector().fit(normal_features[FEATURE_COLUMNS])
    logger.info("Детектор аномалий обучен на %d нормальных заказах", len(normal_features))
    return _anomaly_detector


def get_reviews() -> list[dict]:
    if not REVIEWS_DB.exists():
        return []
    conn = sqlite3.connect(REVIEWS_DB)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT order_id, verdict, fault_side, scheme_type FROM reviews ORDER BY id"
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    return [dict(row) for row in rows]


def pvz_cases_with_reviews(
    pvz_cases: pd.DataFrame, reviews: list[dict]
) -> pd.DataFrame:
    """fault_side из разметки ревью поверх синтетических кейсов.

    Разметка ревьюера по заказу правит fault_side существующего кейса этого
    заказа: pvz/seller перестают считаться клиентской виной в последующих
    заказах аккаунта, а client наоборот становится клиентской. unknown и
    отсутствие кейса не трогаем: fault_side живёт на кейсе, а не на заказе.
    """
    cases = pvz_cases.copy()
    if "order_id" not in cases.columns:
        return cases
    for review in reviews:
        if review.get("fault_side") not in ("client", "pvz", "seller"):
            continue
        mask = cases["order_id"] == review.get("order_id")
        if mask.any():
            cases.loc[mask, "fault_side"] = review["fault_side"]
    return cases


def compute_order_features(order_id: str) -> dict | None:
    """19 PIT-признаков заказа через общий feature_engineering, None если заказа нет."""
    tables = get_history_tables()
    matches = tables["orders"].loc[tables["orders"]["order_id"] == order_id]
    if matches.empty:
        return None
    order_row = matches.iloc[0]
    pvz_cases = pvz_cases_with_reviews(tables["pvz_cases"], get_reviews())
    features = calculate_pit_features(
        order_row,
        tables["accounts"],
        tables["orders"],
        tables["ip_events"],
        tables["dev_events"],
        tables["bans"],
        pvz_cases,
    )
    return {col: features[col] for col in FEATURE_COLUMNS}
