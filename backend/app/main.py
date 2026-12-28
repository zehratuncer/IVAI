"""
Adım 5.1: Industrial Vision AI (IVAI) — FastAPI Backend Servisi

Bu servis eğittiğimiz YOLO11n + PatchCore modellerini web API'sine dönüştürür:
- GET  /api/health              : Sistem ve GPU / model sağlık durumu
- POST /api/inspect             : Tekil şişe fotoğrafı yükleyip anında kusur + ısı haritası analizi
- GET  /api/inspections         : Geçmiş kalite kontrol kayıtları (filtrelemeli)
- GET  /api/inspections/{id}    : Tek bir kaydın detayları
- GET  /api/stats               : Anlık özet istatistikler (Toplam, Sağlam, Kusurlu, Hata %)
- DELETE /api/inspections       : Kayıt geçmişini sıfırlama
- GET  /captures/{filename}     : Kaydedilen orijinal/ısı haritası/bindirme görselleri

Çalıştırmak için (proje kökünden):
    backend/venv/Scripts/python.exe -m uvicorn backend.app.main:app --reload --port 8000
Swagger API Dokümantasyonu:
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import threading

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.database import CAPTURES_DIR, InspectionStorage
from backend.app.schemas import HealthResponse, InspectionRecord, MessageResponse, StatsResponse
from backend.ml.pipeline import QualityInspectionPipeline

# Uygulama genelinde tek bir AI hattı (model belleğe 1 kez yüklenir!) ve GPU kilidi
pipeline: QualityInspectionPipeline | None = None
storage = InspectionStorage()
inference_lock = threading.Lock()
DEFAULT_THRESHOLD = 0.50


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Sunucu açılırken YOLO + PatchCore modellerini GPU'ya 1 kez yükler."""
    global pipeline
    print("[IVAI API] AI modelleri (YOLO11n + PatchCore) yükleniyor...")
    pipeline = QualityInspectionPipeline()
    print(f"[IVAI API] Modeller hazır! Cihaz: {pipeline.device.upper()}")
    yield
    print("[IVAI API] Sunucu kapatılıyor...")


app = FastAPI(
    title="Industrial Vision AI (IVAI) — Kalite Kontrol API",
    description="YOLO11n (Ürün Tespiti) + PatchCore (Kusur Tespiti) tabanlı akıllı kalite kontrol servisi.",
    version="1.0.0",
    lifespan=lifespan,
)

# Angular (http://localhost:4200) ve geliştirme ortamları için CORS izni
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200", "http://127.0.0.1:4200", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Yakalanan şişe görsellerini ve ısı haritalarını tarayıcıya statik dosya olarak sun
CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/captures", StaticFiles(directory=str(CAPTURES_DIR)), name="captures")


@app.get("/api/health", response_model=HealthResponse, tags=["Sistem"])
def health_check() -> HealthResponse:
    """API'nin ayakta olduğunu, GPU'nun ve modellerin yüklendiğini doğrular."""
    return HealthResponse(
        status="ok",
        device=pipeline.device if pipeline else "not_loaded",
        yolo_loaded=pipeline is not None,
        patchcore_loaded=pipeline is not None,
        default_threshold=DEFAULT_THRESHOLD,
    )


@app.post("/api/inspect", response_model=InspectionRecord, tags=["Kalite Kontrol"])
async def inspect_bottle_image(
    file: UploadFile = File(..., description="Analiz edilecek şişe fotoğrafı (PNG/JPG)"),
    threshold: float = Query(
        default=DEFAULT_THRESHOLD,
        ge=0.05,
        le=0.95,
        description="Kusur karar eşiği (0.05 - 0.95 arası; varsayılan 0.50)",
    ),
) -> InspectionRecord:
    """Yüklenen şişe fotoğrafını PatchCore (+ gerekirse YOLO) ile analiz eder ve kaydeder."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="AI modelleri henüz yüklenmedi.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Boş dosya yüklendi.")

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(status_code=400, detail="Geçersiz görüntü dosyası. PNG veya JPG yükleyin.")

    with inference_lock:
        result = pipeline.inspect_single_image(image_bgr, threshold=threshold)

    record = storage.save_inspection(
        source="manual",
        track_id=result.track_id,
        is_defective=result.is_defective,
        anomaly_score=result.anomaly_score,
        threshold=result.threshold,
        yolo_confidence=result.yolo_confidence,
        inference_ms=result.inference_ms,
        crop_bgr=result.crop_bgr,
        heatmap_bgr=result.heatmap_bgr,
        overlay_bgr=result.overlay_bgr,
    )
    return InspectionRecord(**record)


@app.get("/api/inspections", response_model=list[InspectionRecord], tags=["Kayıtlar"])
def list_inspections(
    limit: int = Query(default=50, ge=1, le=500),
    status: str | None = Query(default=None, description="Filtre: GOOD veya DEFECTIVE"),
) -> list[InspectionRecord]:
    """Son kalite kontrol kayıtlarını listeler."""
    normalized_status = status.upper() if status else None
    if normalized_status and normalized_status not in ("GOOD", "DEFECTIVE"):
        raise HTTPException(status_code=400, detail="status sadece GOOD veya DEFECTIVE olabilir.")
    records = storage.list_inspections(limit=limit, status_filter=normalized_status)
    return [InspectionRecord(**r) for r in records]


@app.get("/api/inspections/{inspection_id}", response_model=InspectionRecord, tags=["Kayıtlar"])
def get_inspection(inspection_id: int) -> InspectionRecord:
    """Belirli bir kalite kontrol kaydının detaylarını döner."""
    record = storage.get_inspection(inspection_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"#{inspection_id} numaralı kayıt bulunamadı.")
    return InspectionRecord(**record)


@app.get("/api/stats", response_model=StatsResponse, tags=["Raporlama"])
def get_stats() -> StatsResponse:
    """Toplam, sağlam, kusurlu sayısı ve hata oranı istatistiklerini döner."""
    return StatsResponse(**storage.get_stats())


@app.delete("/api/inspections", response_model=MessageResponse, tags=["Kayıtlar"])
def clear_inspections() -> MessageResponse:
    """Veritabanındaki tüm kontrol kayıtlarını ve yakalanan görselleri temizler."""
    deleted = storage.clear_all()
    return MessageResponse(message="Tüm kalite kontrol kayıtları temizlendi.", deleted_count=deleted)
