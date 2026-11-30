from enum import Enum
from typing import List, Optional, Dict, Any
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
    norm: Optional[str] = None
    explanation: str

class PredictResponse(BaseModel):
    order_id: str
    decision: Decision
    source: Source
    priority: Priority
    scheme_type: Optional[str] = None
    probability: Optional[float] = None
    class_probabilities: Dict[str, float] = Field(default_factory=dict)
    anomaly_score: Optional[float] = None
    reasons: List[Reason] = Field(default_factory=list)
    model_version: Optional[str] = None
    feature_version: Optional[str] = None
    class_mapping_version: Optional[str] = None

# --- Review ---
class ReviewRequest(BaseModel):
    order_id: str
    verdict: Verdict
    fault_side: FaultSide
    scheme_type: Optional[str] = None
    reviewer_id: Optional[str] = None

class ReviewResponse(BaseModel):
    status: str = "saved"
    order_id: str

# --- Health ---
class HealthResponse(BaseModel):
    status: str
    model_version: Optional[str]
    feature_version: Optional[str]
    class_mapping_version: Optional[str]
    timestamp: str

# --- Dashboard ---
class QueueItem(BaseModel):
    order_id: str
    priority: Priority
    scheme_type: Optional[str]
    probability: Optional[float]
    source: Source

class MetricsResponse(BaseModel):
    total_predictions: int
    review_count: int
    pass_count: int
    top_schemes: Dict[str, int]
    top_reasons: List[str]

class ReviewHistoryItem(BaseModel):
    review_id: int
    order_id: str
    verdict: Verdict
    fault_side: FaultSide
    scheme_type: Optional[str] = None
    reviewer_id: Optional[str] = None