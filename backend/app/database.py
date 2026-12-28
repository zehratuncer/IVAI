"""
Adım 5.1: SQLite Kalite Kontrol Veritabanı ve Görsel Kayıt Yönetimi

Her kontrol edilen şişe için:
1. Kırpılmış orijinal fotoğraf, PatchCore ısı haritası ve bindirme görseli
   `backend/outputs/captures/` altına JPEG olarak kaydedilir.
2. Tüm sayısal sonuçlar (skor, eşik, durum, süre, zaman damgası) SQLite tablosuna yazılır.
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BACKEND_DIR / "outputs"
CAPTURES_DIR = OUTPUT_DIR / "captures"
DB_PATH = OUTPUT_DIR / "ivai.db"


class InspectionStorage:
    """SQLite veritabanı ve kontrol görselleri yönetim sınıfı."""

    def __init__(self, db_path: Path = DB_PATH, captures_dir: Path = CAPTURES_DIR) -> None:
        self.db_path = db_path
        self.captures_dir = captures_dir
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    track_id INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    is_defective INTEGER NOT NULL,
                    anomaly_score REAL NOT NULL,
                    threshold REAL NOT NULL,
                    yolo_confidence REAL NOT NULL,
                    inference_ms REAL NOT NULL,
                    original_file TEXT NOT NULL,
                    heatmap_file TEXT NOT NULL,
                    overlay_file TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        return {
            "id": row["id"],
            "created_at": row["created_at"],
            "source": row["source"],
            "track_id": row["track_id"],
            "status": row["status"],
            "is_defective": bool(row["is_defective"]),
            "anomaly_score": round(float(row["anomaly_score"]), 4),
            "threshold": round(float(row["threshold"]), 4),
            "yolo_confidence": round(float(row["yolo_confidence"]), 4),
            "inference_ms": round(float(row["inference_ms"]), 2),
            "original_url": f"/captures/{row['original_file']}",
            "heatmap_url": f"/captures/{row['heatmap_file']}",
            "overlay_url": f"/captures/{row['overlay_file']}",
        }

    def save_inspection(
        self,
        *,
        source: str,
        track_id: int,
        is_defective: bool,
        anomaly_score: float,
        threshold: float,
        yolo_confidence: float,
        inference_ms: float,
        crop_bgr: np.ndarray,
        heatmap_bgr: np.ndarray,
        overlay_bgr: np.ndarray,
    ) -> dict:
        """Görselleri diske, kalite kontrol sonucunu SQLite'a kaydeder."""
        token = uuid.uuid4().hex[:10]
        ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        status = "DEFECTIVE" if is_defective else "GOOD"

        orig_name = f"{token}_orig.jpg"
        heat_name = f"{token}_heat.jpg"
        over_name = f"{token}_over.jpg"

        # Görselleri 360x360 civarı temiz boyutta kaydet (dashboard hızlı yüklesin)
        for fname, img in (
            (orig_name, crop_bgr),
            (heat_name, heatmap_bgr),
            (over_name, overlay_bgr),
        ):
            resized = cv2.resize(img, (384, 384), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(self.captures_dir / fname), resized, [cv2.IMWRITE_JPEG_QUALITY, 90])

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO inspections (
                    created_at, source, track_id, status, is_defective,
                    anomaly_score, threshold, yolo_confidence, inference_ms,
                    original_file, heatmap_file, overlay_file
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    source,
                    track_id,
                    status,
                    int(is_defective),
                    float(anomaly_score),
                    float(threshold),
                    float(yolo_confidence),
                    float(inference_ms),
                    orig_name,
                    heat_name,
                    over_name,
                ),
            )
            new_id = cursor.lastrowid
            row = conn.execute("SELECT * FROM inspections WHERE id = ?", (new_id,)).fetchone()
            conn.commit()

        return self._row_to_dict(row)

    def list_inspections(self, limit: int = 50, status_filter: str | None = None) -> list[dict]:
        """Son kalite kontrol kayıtlarını yeniden eskiye sıralı döner."""
        query = "SELECT * FROM inspections"
        params: list = []
        if status_filter in ("GOOD", "DEFECTIVE"):
            query += " WHERE status = ?"
            params.append(status_filter)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_inspection(self, inspection_id: int) -> dict | None:
        """Tek bir kalite kontrol kaydını ID ile getirir."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def get_stats(self) -> dict:
        """Toplam, sağlam, kusurlu, hata oranı ve ortalama metrikleri hesaplar."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN is_defective = 0 THEN 1 ELSE 0 END) AS good,
                    SUM(CASE WHEN is_defective = 1 THEN 1 ELSE 0 END) AS defective,
                    AVG(anomaly_score) AS avg_score,
                    AVG(inference_ms) AS avg_ms
                FROM inspections
                """
            ).fetchone()

        total = int(row["total"] or 0)
        good = int(row["good"] or 0)
        defective = int(row["defective"] or 0)
        defect_rate = (defective / total * 100.0) if total > 0 else 0.0

        return {
            "total": total,
            "good": good,
            "defective": defective,
            "defect_rate": round(defect_rate, 2),
            "avg_anomaly_score": round(float(row["avg_score"] or 0.0), 4),
            "avg_inference_ms": round(float(row["avg_ms"] or 0.0), 2),
        }

    def clear_all(self) -> int:
        """Tüm kayıtları ve yakalanan görselleri sıfırlar (temiz demo başlangıcı için)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT original_file, heatmap_file, overlay_file FROM inspections"
            ).fetchall()
            deleted = len(rows)
            conn.execute("DELETE FROM inspections")
            conn.commit()

        for row in rows:
            for col in ("original_file", "heatmap_file", "overlay_file"):
                (self.captures_dir / row[col]).unlink(missing_ok=True)
        return deleted
