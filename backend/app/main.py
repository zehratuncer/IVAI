"""
Adım 5.1 & 5.2: Industrial Vision AI (IVAI) — FastAPI Backend Servisi

Uç Noktalar:
- GET  /api/health              : Sistem ve GPU / model sağlık durumu
- POST /api/inspect             : Tekil şişe fotoğrafı yükleyip anında kusur + ısı haritası analizi
- GET  /api/inspections         : Geçmiş kalite kontrol kayıtları (filtrelemeli)
- GET  /api/inspections/{id}    : Tek bir kaydın detayları
- GET  /api/stats               : Anlık özet istatistikler (Toplam, Sağlam, Kusurlu, Hata %)
- DELETE /api/inspections       : Kayıt geçmişini sıfırlama
- GET  /api/stream/video        : Canlı işaretli üretim bandı video akışı (MJPEG)
- GET  /api/stream/status       : Akış durumu (çalışıyor/duraklatıldı, FPS, ilerleme %, eşik, hız)
- POST /api/stream/start        : Üretim bandını başlat / devam ettir
- POST /api/stream/pause        : Üretim bandını duraklat
- POST /api/stream/reset        : Videoyu başa sar (opsiyonel geçmiş temizleme)
- POST /api/stream/config       : Canlı eşik (threshold), hız (speed) ve döngü (loop) ayarı
- WS   /ws/events               : Gerçek zamanlı WebSocket bildirimleri (yeni şişe, durum, istatistik)
- GET  /captures/{filename}     : Kaydedilen orijinal / ısı haritası / bindirme görselleri

Çalıştırmak için (proje kökünden):
    backend/venv/Scripts/python.exe -m uvicorn backend.app.main:app --port 8000
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import threading

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.app.database import CAPTURES_DIR, InspectionStorage
from backend.app.schemas import (
    HealthResponse,
    InspectionRecord,
    MessageResponse,
    StatsResponse,
    StreamConfigRequest,
    StreamStatusResponse,
)
from backend.app.stream_manager import ConveyorStreamManager
from backend.ml.pipeline import QualityInspectionPipeline

# Uygulama genelinde paylaşılan nesneler
pipeline: QualityInspectionPipeline | None = None
stream_manager: ConveyorStreamManager | None = None
storage = InspectionStorage()
inference_lock = threading.Lock()
DEFAULT_THRESHOLD = 0.50


class WebSocketHub:
    """Bağlı tüm Angular istemcilerine arka plan thread'inden güvenli canlı bildirim gönderir."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._connections.discard(ws)

    async def broadcast_async(self, payload: dict) -> None:
        dead: list[WebSocket] = []
        for ws in list(self._connections):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._connections.discard(ws)

    def broadcast_threadsafe(self, payload: dict) -> None:
        if self._loop is None or not self._connections:
            return
        asyncio.run_coroutine_threadsafe(self.broadcast_async(payload), self._loop)


ws_hub = WebSocketHub()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Sunucu açılırken YOLO + PatchCore modellerini ve canlı bant yöneticisini başlatır."""
    global pipeline, stream_manager
    ws_hub.set_loop(asyncio.get_running_loop())

    print("[IVAI API] AI modelleri (YOLO11n + PatchCore) yükleniyor...")
    pipeline = QualityInspectionPipeline()
    stream_manager = ConveyorStreamManager(
        pipeline=pipeline,
        storage=storage,
        inference_lock=inference_lock,
        on_event=ws_hub.broadcast_threadsafe,
    )
    print(f"[IVAI API] Modeller ve canlı akış yöneticisi hazır! Cihaz: {pipeline.device.upper()}")
    yield
    print("[IVAI API] Sunucu kapatılıyor...")
    if stream_manager is not None:
        stream_manager.shutdown()


app = FastAPI(
    title="Industrial Vision AI (IVAI) — Kalite Kontrol API",
    description="YOLO11n (Ürün Tespiti) + PatchCore (Kusur Tespiti) tabanlı canlı akıllı kalite kontrol servisi.",
    version="1.1.0",
    lifespan=lifespan,
)

# Angular (http://localhost:4200) için CORS izni
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200", "http://127.0.0.1:4200", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Yakalanan şişe görsellerini ve ısı haritalarını statik dosya olarak sun
CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/captures", StaticFiles(directory=str(CAPTURES_DIR)), name="captures")


# ---------------------------------------------------------------------------
# Sistem & Manuel Kalite Kontrol Uç Noktaları
# ---------------------------------------------------------------------------


@app.get("/api/health", response_model=HealthResponse, tags=["Sistem"])
def health_check() -> HealthResponse:
    """API'nin ayakta olduğunu, GPU'nun ve modellerin yüklendiğini doğrular."""
    return HealthResponse(
        status="ok",
        device=pipeline.device if pipeline else "not_loaded",
        yolo_loaded=pipeline is not None,
        patchcore_loaded=pipeline is not None,
        default_threshold=stream_manager.threshold if stream_manager else DEFAULT_THRESHOLD,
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

    # Manuel kontrol sonucunu da WebSocket üzerinden dashboard'a anında yansıt
    await ws_hub.broadcast_async(
        {"type": "inspection", "record": record, "stats": storage.get_stats()}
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
async def clear_inspections() -> MessageResponse:
    """Veritabanındaki tüm kontrol kayıtlarını ve yakalanan görselleri temizler."""
    deleted = storage.clear_all()
    if pipeline is not None:
        with inference_lock:
            pipeline.reset_tracker(reset_counters=True)
    await ws_hub.broadcast_async({"type": "cleared", "stats": storage.get_stats()})
    return MessageResponse(message="Tüm kalite kontrol kayıtları temizlendi.", deleted_count=deleted)


# ---------------------------------------------------------------------------
# Canlı Üretim Bandı Akışı (MJPEG + Kontrol + WebSocket)
# ---------------------------------------------------------------------------


def _require_stream() -> ConveyorStreamManager:
    if stream_manager is None:
        raise HTTPException(status_code=503, detail="Canlı akış yöneticisi henüz hazır değil.")
    return stream_manager


@app.get("/api/stream/video", tags=["Canlı Akış"])
def stream_video():
    """İşaretli canlı üretim bandı görüntüsünü MJPEG formatında tarayıcıya aktarır."""
    mgr = _require_stream()
    return StreamingResponse(
        mgr.iter_mjpeg(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/api/stream/status", response_model=StreamStatusResponse, tags=["Canlı Akış"])
def stream_status() -> StreamStatusResponse:
    """Canlı üretim bandının çalışma durumunu, FPS ve ayarlarını döner."""
    return StreamStatusResponse(**_require_stream().get_status())


@app.post("/api/stream/start", response_model=StreamStatusResponse, tags=["Canlı Akış"])
def stream_start() -> StreamStatusResponse:
    """Üretim bandı canlı denetimini başlatır veya duraklatıldıysa devam ettirir."""
    return StreamStatusResponse(**_require_stream().start())


@app.post("/api/stream/pause", response_model=StreamStatusResponse, tags=["Canlı Akış"])
def stream_pause() -> StreamStatusResponse:
    """Üretim bandı canlı denetimini duraklatır."""
    return StreamStatusResponse(**_require_stream().pause())


@app.post("/api/stream/reset", response_model=StreamStatusResponse, tags=["Canlı Akış"])
def stream_reset(
    clear_history: bool = Query(default=False, description="True ise geçmiş SQLite kayıtlarını da siler")
) -> StreamStatusResponse:
    """Üretim bandı videosunu başa sarar."""
    return StreamStatusResponse(**_require_stream().reset(clear_history=clear_history))


@app.post("/api/stream/config", response_model=StreamStatusResponse, tags=["Canlı Akış"])
def stream_config(config: StreamConfigRequest) -> StreamStatusResponse:
    """Çalışma sırasında eşik değerini (threshold), oynatma hızını (speed) veya döngüyü günceller."""
    return StreamStatusResponse(
        **_require_stream().update_config(
            threshold=config.threshold, speed=config.speed, loop=config.loop
        )
    )


@app.websocket("/ws/events")
async def websocket_events(ws: WebSocket):
    """Angular paneline yeni kontrol edilen şişeleri ve durum değişikliklerini anlık iter."""
    await ws_hub.connect(ws)
    try:
        # Bağlanır bağlanmaz mevcut özet durumu ve istatistikleri gönder
        await ws.send_json(
            {
                "type": "init",
                "status": stream_manager.get_status() if stream_manager else None,
                "stats": storage.get_stats(),
            }
        )
        while True:
            # İstemciden gelen ping/keepalive mesajlarını dinle
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_hub.disconnect(ws)
    except Exception:
        ws_hub.disconnect(ws)
