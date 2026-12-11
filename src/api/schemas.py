from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Decision(str, Enum):
    REVIEW = "review"
    PASS = "pass"

class Source(str, Enum):
    RULES = "rules"
    ML = "ml"
    ANOMALY = "anomaly"
    NONE = "none"

class Priority(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NONE = "none"

class Verdict(str, Enum):
    FRAUD = "fraud"
    NOT_FRAUD = "not_fraud"

class FaultSide(str, Enum):
    CLIENT = "client"
    PVZ = "pvz"
    SELLER = "seller"
    UNKNOWN = "unknown"

# --- Predict ---
class PredictRequest(BaseModel):
    order_id: str = Field(..., min_length=1)

class Reason(BaseModel):
    feature: str
    value: Any
    norm: str | None = None
    explanation: str

class PredictResponse(BaseModel):
    order_id: str
    decision: Decision
    source: Source
    priority: Priority
    scheme_type: str | None = None
    probability: float | None = None
    class_probabilities: dict[str, float] = Field(default_factory=dict)
    anomaly_score: float | None = None
    reasons: list[Reason] = Field(default_factory=list)
    model_version: str | None = None
    feature_version: str | None = None
    class_mapping_version: str | None = None

# --- Review ---
class ReviewRequest(BaseModel):
    order_id: str
    verdict: Verdict
    fault_side: FaultSide
    scheme_type: str | None = None
    reviewer_id: str | None = None

class ReviewResponse(BaseModel):
    status: str = "saved"
    order_id: str

# --- Health ---
class HealthResponse(BaseModel):
    status: str
    model_version: str | None
    feature_version: str | None
    class_mapping_version: str | None
    timestamp: str

# --- Dashboard ---
class QueueItem(BaseModel):
    order_id: str
    priority: Priority
    scheme_type: str | None
    probability: float | None
    source: Source

class MetricsResponse(BaseModel):
    total_predictions: int
    review_count: int
    pass_count: int
    top_schemes: dict[str, int]
    top_reasons: list[str]

class ReviewHistoryItem(BaseModel):
    review_id: int
    order_id: str
    verdict: Verdict
    fault_side: FaultSide
    scheme_type: str | None = None
    reviewer_id: str | None = None