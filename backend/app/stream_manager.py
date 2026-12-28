"""
Adım 5.2: Canlı Üretim Bandı Akış Yöneticisi (MJPEG Stream + Arka Plan AI İşçisi)

Bu modül üretim bandı videosunu (`conveyor_demo.mp4`) arka planda kare kare okur:
- Her kareyi YOLO + PatchCore birleşik hattından (`QualityInspectionPipeline`) geçirir.
- Kontrol çizgisinden geçen her yeni şişeyi anında SQLite'a + captures/ altına kaydeder
  ve bağlı Angular istemcilerine WebSocket üzerinden gerçek zamanlı bildirir.
- Son işlenmiş kareyi JPEG olarak bellekte tutar; böylece birden fazla tarayıcı sekmesi
  aynı anda `/api/stream/video` (MJPEG) akışını GPU'yu iki kez yormadan izleyebilir!
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from backend.app.database import InspectionStorage
from backend.ml.pipeline import DEFAULT_VIDEO_PATH, QualityInspectionPipeline


class ConveyorStreamManager:
    """Canlı üretim bandı simülasyon akışı ve durum yönetimi."""

    def __init__(
        self,
        pipeline: QualityInspectionPipeline,
        storage: InspectionStorage,
        inference_lock: threading.Lock,
        video_path: Path = DEFAULT_VIDEO_PATH,
        on_event: Callable[[dict], None] | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.storage = storage
        self.inference_lock = inference_lock
        self.video_path = Path(video_path)
        self.on_event = on_event

        if not self.video_path.exists():
            raise FileNotFoundError(f"Üretim bandı videosu bulunamadı: {self.video_path}")

        # Video meta bilgilerini oku
        cap = cv2.VideoCapture(str(self.video_path))
        self.video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, first_frame = cap.read()
        cap.release()

        # Durum değişkenleri
        self._state_lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self._running = False
        self._paused = False
        self._stop_requested = False
        self._reset_requested = False

        self.frame_index = 0
        self.current_fps = 0.0
        self.threshold = 0.50
        self.speed = 1.0
        self.loop = True

        # İlk bekleme karesini hazırla (bant başlatılmadan önce bile temiz önizleme görünsün)
        self._latest_jpeg: bytes = self._encode_idle_frame(first_frame if ok else None)
        self._frame_seq = 0

        # Arka plan işçi thread'ini başlat (başlangıçta beklemede)
        self._worker = threading.Thread(target=self._run_loop, name="ivai-conveyor-worker", daemon=True)
        self._worker.start()

    @staticmethod
    def _encode_jpeg(frame_bgr: np.ndarray, quality: int = 80) -> bytes:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else b""

    def _encode_idle_frame(self, base_frame: np.ndarray | None) -> bytes:
        if base_frame is None:
            canvas = np.full((720, 1280, 3), 30, dtype=np.uint8)
        else:
            canvas = base_frame.copy()
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (canvas.shape[1], canvas.shape[0]), (15, 23, 42), -1)
        canvas = cv2.addWeighted(canvas, 0.55, overlay, 0.45, 0)
        cv2.putText(
            canvas,
            "IVAI KALITE KONTROL BANDI HAZIR",
            (310, 345),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.15,
            (248, 250, 252),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Canli denetimi baslatmak icin 'Bandi Baslat' butonuna basin",
            (325, 395),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (148, 163, 184),
            2,
            cv2.LINE_AA,
        )
        return self._encode_jpeg(canvas, quality=85)

    def _emit(self, payload: dict) -> None:
        if self.on_event is not None:
            try:
                self.on_event(payload)
            except Exception:
                pass

    def get_status(self) -> dict:
        with self._state_lock:
            progress = (
                (self.frame_index / self.total_frames * 100.0) if self.total_frames > 0 else 0.0
            )
            return {
                "running": self._running,
                "paused": self._paused,
                "frame_index": self.frame_index,
                "total_frames": self.total_frames,
                "progress_percent": round(progress, 1),
                "fps": round(self.current_fps, 1),
                "threshold": round(self.threshold, 2),
                "speed": round(self.speed, 2),
                "loop": self.loop,
                "video_name": self.video_path.name,
            }

    def start(self) -> dict:
        with self._state_lock:
            self._running = True
            self._paused = False
        status = self.get_status()
        self._emit({"type": "status", "status": status})
        return status

    def pause(self) -> dict:
        with self._state_lock:
            if self._running:
                self._paused = True
            self.current_fps = 0.0
        status = self.get_status()
        self._emit({"type": "status", "status": status})
        return status

    def reset(self, clear_history: bool = False) -> dict:
        with self._state_lock:
            self._reset_requested = True
            self.frame_index = 0
            self.current_fps = 0.0
        if clear_history:
            self.storage.clear_all()
            self._emit({"type": "cleared", "stats": self.storage.get_stats()})
        status = self.get_status()
        self._emit({"type": "status", "status": status})
        return status

    def update_config(
        self, *, threshold: float | None = None, speed: float | None = None, loop: bool | None = None
    ) -> dict:
        with self._state_lock:
            if threshold is not None:
                self.threshold = float(threshold)
            if speed is not None:
                self.speed = float(speed)
            if loop is not None:
                self.loop = bool(loop)
        status = self.get_status()
        self._emit({"type": "status", "status": status})
        return status

    def shutdown(self) -> None:
        with self._state_lock:
            self._stop_requested = True
            self._running = False
        with self._frame_cond:
            self._frame_cond.notify_all()

    def iter_mjpeg(self):
        """FastAPI StreamingResponse için MJPEG kare üreticisi (generator)."""
        last_seq = -1
        while not self._stop_requested:
            with self._frame_cond:
                if self._frame_seq == last_seq:
                    # Duraklatılmışsa veya yeni kare bekleniyorsa 0.4 sn'de bir mevcut kareyi tazele
                    self._frame_cond.wait(timeout=0.4)
                jpeg = self._latest_jpeg
                last_seq = self._frame_seq

            if jpeg:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )

    def _run_loop(self) -> None:
        cap = cv2.VideoCapture(str(self.video_path))
        try:
            while not self._stop_requested:
                with self._state_lock:
                    should_reset = self._reset_requested
                    if should_reset:
                        self._reset_requested = False
                    running = self._running
                    paused = self._paused
                    threshold = self.threshold
                    speed = self.speed
                    loop_enabled = self.loop

                if should_reset:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    with self.inference_lock:
                        self.pipeline.reset_tracker(reset_counters=True)
                    ok_first, first_frame = cap.read()
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    if ok_first and not running:
                        jpeg = self._encode_idle_frame(first_frame)
                        with self._frame_cond:
                            self._latest_jpeg = jpeg
                            self._frame_seq += 1
                            self._frame_cond.notify_all()

                if not running or paused:
                    time.sleep(0.05)
                    continue

                t0 = time.perf_counter()
                ok, frame_bgr = cap.read()

                if not ok:
                    if loop_enabled:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        with self.inference_lock:
                            # Döngüde takip izlerini temizle ama sayaçlar akmaya devam etsin
                            self.pipeline.reset_tracker(reset_counters=False)
                        with self._state_lock:
                            self.frame_index = 0
                        continue
                    else:
                        with self._state_lock:
                            self._running = False
                            self._paused = False
                            self.current_fps = 0.0
                        self._emit({"type": "status", "status": self.get_status()})
                        continue

                # AI Hattı ile kareyi işle (YOLO + Takip + Tetikleme Çizgisinde PatchCore)
                with self.inference_lock:
                    annotated_bgr, newly_inspected = self.pipeline.process_frame(
                        frame_bgr, threshold=threshold
                    )

                # Yeni denetlenen şişe varsa SQLite'a kaydet ve WebSocket ile anında yayınla
                for res in newly_inspected:
                    record = self.storage.save_inspection(
                        source="conveyor",
                        track_id=res.track_id,
                        is_defective=res.is_defective,
                        anomaly_score=res.anomaly_score,
                        threshold=res.threshold,
                        yolo_confidence=res.yolo_confidence,
                        inference_ms=res.inference_ms,
                        crop_bgr=res.crop_bgr,
                        heatmap_bgr=res.heatmap_bgr,
                        overlay_bgr=res.overlay_bgr,
                    )
                    self._emit(
                        {
                            "type": "inspection",
                            "record": record,
                            "stats": self.storage.get_stats(),
                        }
                    )

                # MJPEG tamponunu güncelle
                jpeg = self._encode_jpeg(annotated_bgr, quality=78)
                with self._frame_cond:
                    self._latest_jpeg = jpeg
                    self._frame_seq += 1
                    self._frame_cond.notify_all()

                # Hedef oynatma hızına göre kare zamanlaması (30 FPS * speed)
                elapsed = time.perf_counter() - t0
                target_dt = 1.0 / max(1.0, self.video_fps * speed)
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)
                    total_dt = target_dt
                else:
                    total_dt = elapsed

                with self._state_lock:
                    self.frame_index += 1
                    inst_fps = 1.0 / max(0.001, total_dt)
                    # Yumuşatılmış (EMA) FPS göstergesi
                    self.current_fps = (
                        inst_fps if self.current_fps == 0.0 else (0.85 * self.current_fps + 0.15 * inst_fps)
                    )
        finally:
            cap.release()
