import logging
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from src.api import schemas
from src.api.dependencies import (
    class_mapping_version,
    compute_order_features,
    get_anomaly_detector,
    get_model_predictor,
    load_artifacts,
)
from src.api.logging import setup_logging
from src.config import settings
from src.data.feature_engineering import FEATURE_COLUMNS
from src.models.predict import predict_ml
from src.rules.engine import evaluate_rules

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title="Ozon Antifraud API", version="v0.1")

@app.on_event("startup")
def startup_event():
    load_artifacts()
    # В Docker-образе каталога data/ нет (в образ копируются только src и configs),
    # без этого sqlite падает на старте с "unable to open database file".
    Path("data/reviews").mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect("data/reviews/reviews.db")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY, 
            order_id TEXT, 
            verdict TEXT, 
            fault_side TEXT,
            scheme_type TEXT,
            reviewer_id TEXT
        )
    """)
    conn.close()

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    logger.info(f"{request.method} {request.url.path} - {response.status_code} - {process_time:.4f}s")
    return response

@app.get("/health", response_model=schemas.HealthResponse)
def health():
    now = datetime.now(timezone.utc).isoformat()
    return schemas.HealthResponse(
        status="ok",
        model_version=settings.MODEL_VERSION,
        feature_version=settings.FEATURES_VERSION,
        class_mapping_version=class_mapping_version,
        timestamp=now
    )

@app.post("/predict", response_model=schemas.PredictResponse)
def predict(req: schemas.PredictRequest):
    logger.info(f"Predict request: {req.order_id}")
    try:
        features = compute_order_features(req.order_id)
        if features is None:
            raise HTTPException(status_code=404, detail="Order not found")

        feature_row = pd.DataFrame([{col: features.get(col, 0.0) for col in FEATURE_COLUMNS}])

        rule_res = evaluate_rules(features)

        predictor = get_model_predictor()
        if predictor is not None:
            ml_res = predictor.predict_single(feature_row)
        else:
            # Артефактов модели в окружении ещё нет — mock fallback на 6 вероятностей.
            ml_res = predict_ml(features)

        anomaly_res = get_anomaly_detector().to_api_response(feature_row)
        anomaly_score = anomaly_res["anomaly_score"]
        anomaly_fired = anomaly_res["is_anomaly"]

        response_data = {
            "order_id": req.order_id,
            "decision": schemas.Decision.PASS,
            "source": schemas.Source.NONE,
            "priority": schemas.Priority.NONE,
            "scheme_type": None,
            "probability": None,
            "class_probabilities": ml_res["class_probabilities"],
            "anomaly_score": None,
            "reasons": [],
            "model_version": settings.MODEL_VERSION,
            "feature_version": settings.FEATURES_VERSION,
            "class_mapping_version": class_mapping_version
        }

        if rule_res.fired:
            response_data.update({
                "decision": rule_res.decision,
                "source": rule_res.source,
                "priority": rule_res.priority,
                "scheme_type": rule_res.scheme_type,
                "probability": ml_res["probability"],
                "reasons": rule_res.reasons
            })
        elif ml_res["decision"] == "review":
            response_data.update({
                "decision": schemas.Decision.REVIEW,
                "source": schemas.Source.ML,
                "priority": schemas.Priority(ml_res.get("priority") or "low"),
                "scheme_type": ml_res["scheme_type"],
                "probability": ml_res["probability"],
                "reasons": ml_res["reasons"]
            })
        elif anomaly_fired:
            response_data.update({
                "decision": schemas.Decision.REVIEW,
                "source": schemas.Source.ANOMALY,
                "priority": schemas.Priority.LOW,
                "scheme_type": None,
                "anomaly_score": anomaly_score,
                "reasons": [{
                    "feature": "anomaly_iso_forest",
                    "value": anomaly_score,
                    "norm": "обычно ниже 0.5",
                    "explanation": "Отклонение, тип не определён"
                }]
            })
        return schemas.PredictResponse(**response_data)
    except HTTPException:
        raise
    except (ValueError, KeyError, RuntimeError, TypeError) as e:
        logger.error(f"Predict error: {e}")
        raise HTTPException(status_code=503, detail="Model or features unavailable")

@app.post("/review", response_model=schemas.ReviewResponse)
def review(req: schemas.ReviewRequest):
    try:
        conn = sqlite3.connect("data/reviews/reviews.db")
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO reviews (order_id, verdict, fault_side, scheme_type, reviewer_id) VALUES (?, ?, ?, ?, ?)",
            (req.order_id, req.verdict.value, req.fault_side.value, req.scheme_type, req.reviewer_id)
        )
        conn.commit()
        conn.close()
        return schemas.ReviewResponse(status="saved", order_id=req.order_id)
    except (sqlite3.Error, ValueError) as e:
        logger.error(f"DB error: {e}")
        raise HTTPException(status_code=500, detail="Could not save review")

@app.get("/queue", response_model=list[schemas.QueueItem])
def get_review_queue():
    return [
        schemas.QueueItem(order_id="order_999", priority=schemas.Priority.HIGH, scheme_type="repeat_after_ban", probability=0.85, source=schemas.Source.RULES),
        schemas.QueueItem(order_id="order_888", priority=schemas.Priority.MEDIUM, scheme_type="empty_parcel", probability=0.65, source=schemas.Source.ML)
    ]

@app.get("/metrics", response_model=schemas.MetricsResponse)
def get_metrics():
    return schemas.MetricsResponse(
        total_predictions=1500, review_count=120, pass_count=1380,
        top_schemes={"repeat_after_ban": 45, "empty_parcel": 30, "parcel_substitution": 25},
        top_reasons=["ban_new_account_same_ip", "anomaly_iso_forest"]
    )

@app.get("/review/history", response_model=list[schemas.ReviewHistoryItem])
def get_review_history(limit: int = 50):
    try:
        conn = sqlite3.connect("data/reviews/reviews.db")
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT id as review_id, order_id, verdict, fault_side, scheme_type, reviewer_id FROM reviews ORDER BY id DESC LIMIT ?", (limit,))
        rows = cursor.fetchall()
        conn.close()
        return [schemas.ReviewHistoryItem(
            review_id=r["review_id"], order_id=r["order_id"], verdict=schemas.Verdict(r["verdict"]),
            fault_side=schemas.FaultSide(r["fault_side"]), scheme_type=r["scheme_type"], reviewer_id=r["reviewer_id"]
        ) for r in rows]
    except (sqlite3.Error, ValueError) as e:
        logger.error(f"DB error in history: {e}")
        raise HTTPException(status_code=500, detail="Could not fetch review history")