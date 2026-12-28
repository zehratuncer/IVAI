"""
Adım 5.1: FastAPI İstek / Yanıt Veri Modelleri (Pydantic Şemaları)

Pydantic şemaları API'den dönen JSON verilerinin tip güvenli, tutarlı ve
Swagger UI (/docs) üzerinde otomatik belgelenmiş olmasını sağlar.
"""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    device: str = Field(..., examples=["cuda"])
    yolo_loaded: bool
    patchcore_loaded: bool
    default_threshold: float = 0.50


class InspectionRecord(BaseModel):
    id: int
    created_at: str
    source: str  # "manual" veya "conveyor"
    track_id: int
    status: str  # "GOOD" veya "DEFECTIVE"
    is_defective: bool
    anomaly_score: float
    threshold: float
    yolo_confidence: float
    inference_ms: float
    original_url: str
    heatmap_url: str
    overlay_url: str


class StatsResponse(BaseModel):
    total: int
    good: int
    defective: int
    defect_rate: float  # %0.0 - %100.0
    avg_anomaly_score: float
    avg_inference_ms: float


class MessageResponse(BaseModel):
    message: str
    deleted_count: int | None = None
