"""
Adım 4.3: Birleşik AI Kalite Kontrol Hattı (OpenCV + YOLO11n + PatchCore)

Bu modül projenin "beyni"dir ve iki amaçla kullanılır:
1. Tek başına çalıştırıldığında `conveyor_demo.mp4` videosundaki tüm 24 şişeyi canlı
   işler, işaretli videoyu (`06_inspected_demo.mp4`) kaydeder ve sonuçları
   `conveyor_demo_manifest.json` gerçek etiketleriyle karşılaştırarak uçtan uca
   doğruluğu ölçer.
2. Faz 5'te FastAPI backend servisi tarafından doğrudan import edilerek hem
   canlı üretim bandı akışı (`/api/stream`) hem de manuel fotoğraf testi (`/api/inspect`)
   için kullanılır.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

# Kendi eğittiğimiz yerel PatchCore .pt ağırlığını yüklemek için
os.environ["TRUST_REMOTE_CODE"] = "1"
warnings.filterwarnings("ignore")

import cv2
import matplotlib
import numpy as np
import torch
from anomalib.deploy import TorchInferencer
from ultralytics import YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_YOLO_WEIGHTS = BACKEND_DIR / "weights" / "bottle_yolo.pt"
DEFAULT_PATCHCORE_WEIGHTS = BACKEND_DIR / "weights" / "patchcore_bottle.pt"
DEFAULT_VIDEO_PATH = BACKEND_DIR / "data" / "videos" / "conveyor_demo.mp4"
DEFAULT_MANIFEST_PATH = BACKEND_DIR / "data" / "videos" / "conveyor_demo_manifest.json"
OUTPUT_DIR = BACKEND_DIR / "outputs"

# Üretim bandındaki üst/alt metal ray yüksekliği (1280x720 referans)
REF_RAIL_RATIO = 115.0 / 720.0


@dataclass
class InspectionResult:
    """Tek bir şişenin kalite kontrol sonucunu tutan veri yapısı."""

    track_id: int
    is_defective: bool
    status: str  # "DEFECTIVE" veya "GOOD"
    anomaly_score: float
    threshold: float
    yolo_confidence: float
    inference_ms: float
    bbox: tuple[int, int, int, int]
    crop_bgr: np.ndarray
    heatmap_bgr: np.ndarray
    overlay_bgr: np.ndarray


@dataclass
class TrackedBottle:
    """Bant üzerinde hareket eden tekil bir şişenin takip durumu."""

    track_id: int
    cx: float
    cy: float
    bbox: tuple[int, int, int, int]
    yolo_conf: float
    missed_frames: int = 0
    inspected: bool = False
    result: InspectionResult | None = field(default=None)


class QualityInspectionPipeline:
    """OpenCV + YOLO (Ürün Tespiti) + PatchCore (Kusur Tespiti) birleşik hattı."""

    def __init__(
        self,
        yolo_weights: Path | str = DEFAULT_YOLO_WEIGHTS,
        patchcore_weights: Path | str = DEFAULT_PATCHCORE_WEIGHTS,
        device: str | None = None,
        yolo_conf: float = 0.55,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.yolo_conf = yolo_conf

        yolo_path = Path(yolo_weights)
        pc_path = Path(patchcore_weights)
        if not yolo_path.exists():
            raise FileNotFoundError(f"YOLO modeli bulunamadı: {yolo_path}")
        if not pc_path.exists():
            raise FileNotFoundError(f"PatchCore modeli bulunamadı: {pc_path}")

        self.yolo = YOLO(str(yolo_path))
        self.patchcore = TorchInferencer(path=pc_path, device=self.device)

        # Takip (Tracking) durumu
        self._next_track_id = 1
        self._tracks: dict[int, TrackedBottle] = {}
        self.session_total = 0
        self.session_good = 0
        self.session_defective = 0

        # GPU ısınması (ilk gerçek karede gecikme olmaması için)
        self._warmup()

    def _warmup(self) -> None:
        dummy = np.full((256, 256, 3), 255, dtype=np.uint8)
        self.yolo.predict(dummy, imgsz=640, device=0 if self.device == "cuda" else "cpu", verbose=False)
        self.patchcore.predict(image=dummy)
        if self.device == "cuda":
            torch.cuda.synchronize()

    def reset_tracker(self, reset_counters: bool = True) -> None:
        """Video başa sardığında takip edilen aktif şişeleri temizler."""
        self._tracks.clear()
        if reset_counters:
            self._next_track_id = 1
            self.session_total = 0
            self.session_good = 0
            self.session_defective = 0

    @staticmethod
    def build_heatmap_and_overlay(
        crop_bgr: np.ndarray, anomaly_map: np.ndarray, is_defective: bool, pixel_threshold: float = 0.50
    ) -> tuple[np.ndarray, np.ndarray]:
        """PatchCore anomaly_map'ten renkli ısı haritası (BGR) ve konturlu bindirme üretir."""
        h, w = crop_bgr.shape[:2]
        amap = cv2.resize(anomaly_map.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        amap_clipped = np.clip(amap, 0.0, 1.0)
        amap_u8 = (amap_clipped * 255).astype(np.uint8)

        heatmap_bgr = cv2.applyColorMap(amap_u8, cv2.COLORMAP_JET)

        # Sağlam pikselleri fazla boyamamak için adaptif alpha
        alpha = np.clip(amap_clipped * 0.72, 0.0, 0.62)[..., None]
        overlay_bgr = (
            crop_bgr.astype(np.float32) * (1.0 - alpha) + heatmap_bgr.astype(np.float32) * alpha
        ).astype(np.uint8)

        if is_defective:
            binary = (amap_clipped >= pixel_threshold).astype(np.uint8)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay_bgr, contours, -1, (40, 40, 255), 3)

        return heatmap_bgr, overlay_bgr

    @staticmethod
    def crop_bottle_for_patchcore(
        frame_bgr: np.ndarray, bbox: tuple[int, int, int, int], margin_scale: float = 1.18
    ) -> np.ndarray:
        """
        YOLO'nun bulduğu şişe kutusunu, MVTec eğitim formatına %100 uyumlu olacak şekilde
        ortalanmış ve beyaz arka planlı bir kare tuvale (square canvas) kırpar.
        Metal konveyör rayları kırpma alanından otomatik dışlanır!
        """
        fh, fw = frame_bgr.shape[:2]
        rail_h = int(fh * REF_RAIL_RATIO)
        x1, y1, x2, y2 = bbox
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        side = int(max(bw, bh) * margin_scale)

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # İstenen kare bölge koordinatları
        req_x1 = cx - side // 2
        req_y1 = cy - side // 2
        req_x2 = req_x1 + side
        req_y2 = req_y1 + side

        # Beyaz tuval oluştur (MVTec bottle arka planı)
        canvas = np.full((side, side, 3), 255, dtype=np.uint8)

        # Kareyi beyaz bant sınırlarına kırp (metal raylar asla içine sızmasın)
        valid_y_min = rail_h + 2
        valid_y_max = fh - rail_h - 2
        src_x1 = max(0, req_x1)
        src_y1 = max(valid_y_min, req_y1)
        src_x2 = min(fw, req_x2)
        src_y2 = min(valid_y_max, req_y2)

        if src_x2 > src_x1 and src_y2 > src_y1:
            dst_x1 = src_x1 - req_x1
            dst_y1 = src_y1 - req_y1
            dst_x2 = dst_x1 + (src_x2 - src_x1)
            dst_y2 = dst_y1 + (src_y2 - src_y1)
            canvas[dst_y1:dst_y2, dst_x1:dst_x2] = frame_bgr[src_y1:src_y2, src_x1:src_x2]

        return canvas

    def inspect_crop(
        self, crop_bgr: np.ndarray, threshold: float = 0.50
    ) -> tuple[float, bool, np.ndarray, np.ndarray, float]:
        """Tek bir kırpılmış şişe görselini PatchCore ile analiz eder."""
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        pred = self.patchcore.predict(image=crop_rgb)
        if self.device == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        score = float(pred.pred_score.squeeze().item())
        is_defective = score >= threshold
        amap = pred.anomaly_map.squeeze().detach().cpu().numpy()

        heatmap_bgr, overlay_bgr = self.build_heatmap_and_overlay(crop_bgr, amap, is_defective)
        return score, is_defective, heatmap_bgr, overlay_bgr, infer_ms

    def inspect_single_image(
        self, image_bgr: np.ndarray, threshold: float = 0.50
    ) -> InspectionResult:
        """
        Manuel fotoğraf yükleme (POST /api/inspect) için tek bir görüntüyü analiz eder.
        Eğer görüntü bir konveyör sahnesi ise önce YOLO ile şişeyi bulup kırpar;
        doğrudan tek şişe fotoğrafı (örn. MVTec) ise doğrudan PatchCore'a gönderir.
        """
        h, w = image_bgr.shape[:2]
        yolo_res = self.yolo.predict(
            image_bgr,
            imgsz=640,
            conf=self.yolo_conf,
            device=0 if self.device == "cuda" else "cpu",
            verbose=False,
        )[0]

        yolo_conf = 1.0
        bbox = (0, 0, w, h)
        crop_bgr = image_bgr

        if len(yolo_res.boxes) > 0:
            # En yüksek güvenli şişeyi seç
            best_idx = int(torch.argmax(yolo_res.boxes.conf).item())
            box = yolo_res.boxes[best_idx]
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            yolo_conf = float(box.conf[0].item())
            area_ratio = ((x2 - x1) * (y2 - y1)) / max(1, w * h)

            # Eğer kare geniş bir bant sahnesiyse (şişe görüntünün %60'ından küçükse) şişeyi kırp
            if area_ratio < 0.60 and (w / max(1, h)) > 1.25:
                bbox = (x1, y1, x2, y2)
                crop_bgr = self.crop_bottle_for_patchcore(image_bgr, bbox)
            else:
                bbox = (x1, y1, x2, y2)

        score, is_defective, heatmap_bgr, overlay_bgr, infer_ms = self.inspect_crop(
            crop_bgr, threshold=threshold
        )

        return InspectionResult(
            track_id=0,
            is_defective=is_defective,
            status="DEFECTIVE" if is_defective else "GOOD",
            anomaly_score=round(score, 4),
            threshold=threshold,
            yolo_confidence=round(yolo_conf, 4),
            inference_ms=round(infer_ms, 2),
            bbox=bbox,
            crop_bgr=crop_bgr,
            heatmap_bgr=heatmap_bgr,
            overlay_bgr=overlay_bgr,
        )

    def _update_tracks(
        self, detections: list[tuple[tuple[int, int, int, int], float]]
    ) -> list[TrackedBottle]:
        """Basit ve kararlı merkez tabanlı (centroid) konveyör takibi."""
        unmatched_tracks = set(self._tracks.keys())
        matched_det_indices: set[int] = set()

        # Mevcut izleri en yakın yeni tespitlerle eşleştir
        for tid in list(self._tracks.keys()):
            track = self._tracks[tid]
            best_det_idx = -1
            best_dist = 150.0  # İki kare arası maksimum piksel sıçraması

            for d_idx, (bbox, _conf) in enumerate(detections):
                if d_idx in matched_det_indices:
                    continue
                x1, y1, x2, y2 = bbox
                dcx = (x1 + x2) / 2.0
                dcy = (y1 + y2) / 2.0
                dx = dcx - track.cx
                dy = abs(dcy - track.cy)
                dist = float(np.hypot(dx, dy))

                # Bant soldan sağa aktığı için geri sıçrama eşleştirmesini önle
                if -25 <= dx <= 150 and dy <= 70 and dist < best_dist:
                    best_dist = dist
                    best_det_idx = d_idx

            if best_det_idx != -1:
                bbox, conf = detections[best_det_idx]
                x1, y1, x2, y2 = bbox
                track.cx = (x1 + x2) / 2.0
                track.cy = (y1 + y2) / 2.0
                track.bbox = bbox
                track.yolo_conf = conf
                track.missed_frames = 0
                unmatched_tracks.discard(tid)
                matched_det_indices.add(best_det_idx)

        # Eşleşmeyen izleri yaşlandır ve ekrandan çıkanları sil
        for tid in unmatched_tracks:
            self._tracks[tid].missed_frames += 1
            if self._tracks[tid].missed_frames > 6:
                del self._tracks[tid]

        # Yeni giren şişeler için yeni ID aç
        for d_idx, (bbox, conf) in enumerate(detections):
            if d_idx in matched_det_indices:
                continue
            x1, y1, x2, y2 = bbox
            tid = self._next_track_id
            self._next_track_id += 1
            self._tracks[tid] = TrackedBottle(
                track_id=tid,
                cx=(x1 + x2) / 2.0,
                cy=(y1 + y2) / 2.0,
                bbox=bbox,
                yolo_conf=conf,
            )

        return list(self._tracks.values())

    def process_frame(
        self, frame_bgr: np.ndarray, threshold: float = 0.50
    ) -> tuple[np.ndarray, list[InspectionResult]]:
        """
        Tek bir video karesini işler:
        1. YOLO ile tüm şişeleri tespit eder.
        2. Centroid Tracker ile her şişeye benzersiz ID verir.
        3. Şişe ortadaki 'Kontrol Bölgesi'ne (Trigger Zone) girdiğinde PatchCore'u 1 kez çalıştırır.
        4. Canlı HUD (kontrol çizgisi, kutular, kusurlu şişe üstünde canlı ısı haritası, sayaç) çizer.
        """
        fh, fw = frame_bgr.shape[:2]
        rail_h = int(fh * REF_RAIL_RATIO)
        trigger_x = fw // 2
        trigger_band = 55  # Kontrol çizgisi çevresinde tetikleme penceresi

        # 1. YOLO Tespiti
        yolo_res = self.yolo.predict(
            frame_bgr,
            imgsz=640,
            conf=self.yolo_conf,
            device=0 if self.device == "cuda" else "cpu",
            verbose=False,
        )[0]

        detections: list[tuple[tuple[int, int, int, int], float]] = []
        for box in yolo_res.boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            conf = float(box.conf[0].item())
            detections.append(((x1, y1, x2, y2), conf))

        # 2. Şişe Takibi
        active_tracks = self._update_tracks(detections)
        newly_inspected: list[InspectionResult] = []

        # 3. Tetikleme Bölgesinde PatchCore Kusur Kontrolü (her şişe için tam 1 kez!)
        for track in active_tracks:
            x1, y1, x2, y2 = track.bbox
            fully_inside = x1 > 15 and x2 < fw - 15
            in_trigger_zone = (trigger_x - trigger_band) <= track.cx <= (trigger_x + trigger_band)

            if not track.inspected and fully_inside and in_trigger_zone:
                crop_bgr = self.crop_bottle_for_patchcore(frame_bgr, track.bbox)
                score, is_defective, heatmap_bgr, overlay_bgr, infer_ms = self.inspect_crop(
                    crop_bgr, threshold=threshold
                )

                res = InspectionResult(
                    track_id=track.track_id,
                    is_defective=is_defective,
                    status="DEFECTIVE" if is_defective else "GOOD",
                    anomaly_score=round(score, 4),
                    threshold=threshold,
                    yolo_confidence=round(track.yolo_conf, 4),
                    inference_ms=round(infer_ms, 2),
                    bbox=track.bbox,
                    crop_bgr=crop_bgr,
                    heatmap_bgr=heatmap_bgr,
                    overlay_bgr=overlay_bgr,
                )
                track.inspected = True
                track.result = res
                newly_inspected.append(res)

                self.session_total += 1
                if is_defective:
                    self.session_defective += 1
                else:
                    self.session_good += 1

        # 4. Canlı Görselleştirme (HUD)
        annotated = frame_bgr.copy()

        # Ortadaki optik sensör / kontrol çizgisini çiz
        line_color = (0, 215, 255) if not newly_inspected else (0, 255, 120)
        for y in range(rail_h + 6, fh - rail_h - 6, 20):
            cv2.line(annotated, (trigger_x, y), (trigger_x, min(fh - rail_h - 6, y + 10)), line_color, 2)
        cv2.putText(
            annotated,
            "KONTROL CIZGISI (AI SENSOR)",
            (trigger_x - 135, rail_h - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (110, 235, 255),
            2,
            cv2.LINE_AA,
        )

        # Her aktif şişeyi çiz
        for track in active_tracks:
            if track.missed_frames > 0:
                continue
            x1, y1, x2, y2 = track.bbox

            if not track.inspected or track.result is None:
                # Henüz kontrol çizgisine gelmedi: Turkuaz takip kutusu
                color = (230, 175, 45)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
                badge = f"#{track.track_id} TAKIP ({track.yolo_conf * 100:.0f}%)"
                cv2.rectangle(annotated, (x1, max(rail_h, y1 - 30)), (x1 + 215, y1), color, -1)
                cv2.putText(
                    annotated,
                    badge,
                    (x1 + 8, max(rail_h + 20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (20, 20, 20),
                    2,
                    cv2.LINE_AA,
                )
            else:
                res = track.result
                if res.is_defective:
                    # Kusurlu şişenin üstüne canlı ısı haritasını hareket halindeyken bindir!
                    roi_w = x2 - x1
                    roi_h = y2 - y1
                    if roi_w > 10 and roi_h > 10:
                        # Kırpılan kare tuvalin içindeki orta şişe bölgesini geri hizala
                        oh, ow = res.overlay_bgr.shape[:2]
                        pad = int(ow * (1.0 - 1.0 / 1.18) / 2.0)
                        inner = res.overlay_bgr[pad : oh - pad, pad : ow - pad]
                        if inner.size > 0:
                            resized_overlay = cv2.resize(inner, (roi_w, roi_h))
                            annotated[y1:y2, x1:x2] = resized_overlay

                    color = (45, 45, 235)
                    badge = f"#{track.track_id} KUSURLU ({res.anomaly_score:.2f})"
                else:
                    color = (75, 195, 55)
                    badge = f"#{track.track_id} SAGLAM ({res.anomaly_score:.2f})"

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 4)
                badge_w = 240
                cv2.rectangle(annotated, (x1, max(rail_h, y1 - 32)), (x1 + badge_w, y1), color, -1)
                cv2.putText(
                    annotated,
                    badge,
                    (x1 + 8, max(rail_h + 22, y1 - 9)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        # Üst-sol canlı sayaç şeridi (metal ray üzerinde temiz okunur)
        defect_rate = (self.session_defective / self.session_total * 100.0) if self.session_total else 0.0
        hud_text = (
            f"IVAI CANLI KALITE KONTROL  |  "
            f"TOPLAM: {self.session_total}   "
            f"SAGLAM: {self.session_good}   "
            f"KUSURLU: {self.session_defective}   "
            f"HATA ORANI: %{defect_rate:.1f}"
        )
        cv2.putText(
            annotated,
            hud_text,
            (24, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            (245, 248, 250),
            2,
            cv2.LINE_AA,
        )

        return annotated, newly_inspected


def run_demo_evaluation() -> None:
    """Tüm conveyor_demo.mp4 videosunu baştan sona işler ve manifest ile doğruluğu kıyaslar."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("ADIM 4.3: BİRLEŞİK AI HATTI (OpenCV + YOLO + PatchCore) CANLI TESTİ")
    print("=" * 68)

    pipeline = QualityInspectionPipeline()
    print(f"Cihaz   : {pipeline.device.upper()}")
    print(f"Video   : {DEFAULT_VIDEO_PATH}")

    cap = cv2.VideoCapture(str(DEFAULT_VIDEO_PATH))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_video_path = OUTPUT_DIR / "06_inspected_demo.mp4"
    writer = cv2.VideoWriter(str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    all_results: list[InspectionResult] = []
    showcase_frames: list[tuple[str, np.ndarray]] = []
    t_start = time.perf_counter()
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        annotated, new_results = pipeline.process_frame(frame, threshold=0.50)
        writer.write(annotated)

        if new_results:
            all_results.extend(new_results)
            # Görsel vitrin için 2 sağlam + 2 kusurlu anlık kare yakala
            for r in new_results:
                n_good_saved = sum(1 for tag, _ in showcase_frames if tag.startswith("SAĞLAM"))
                n_def_saved = sum(1 for tag, _ in showcase_frames if tag.startswith("KUSURLU"))
                if not r.is_defective and n_good_saved < 2:
                    showcase_frames.append(
                        (
                            f"SAĞLAM — Şişe #{r.track_id} (Skor: {r.anomaly_score:.2f})",
                            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        )
                    )
                elif r.is_defective and n_def_saved < 2:
                    showcase_frames.append(
                        (
                            f"KUSURLU — Şişe #{r.track_id} (Skor: {r.anomaly_score:.2f})",
                            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        )
                    )

        frame_idx += 1

    cap.release()
    writer.release()
    elapsed = time.perf_counter() - t_start
    avg_fps = frame_idx / max(0.001, elapsed)

    # Manifest ile uçtan uca doğruluk kontrolü
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_seq = manifest["sequence"]

    correct = 0
    print("\n" + "-" * 68)
    print(f"{'No':<4} {'Gerçek Kategori':<16} {'Gerçek':<9} {'AI Tahmin':<10} {'Skor':<7} {'Süre':<8} {'Durum'}")
    print("-" * 68)
    for i, (exp, res) in enumerate(zip(expected_seq, all_results), start=1):
        gt_txt = "KUSURLU" if exp["is_defective"] else "SAĞLAM"
        pr_txt = "KUSURLU" if res.is_defective else "SAĞLAM"
        ok_match = exp["is_defective"] == res.is_defective
        if ok_match:
            correct += 1
        mark = "DOĞRU" if ok_match else "HATA!"
        print(
            f"#{i:<3} {exp['category']:<16} {gt_txt:<9} {pr_txt:<10} "
            f"{res.anomaly_score:<7.3f} {res.inference_ms:<6.1f}ms {mark}"
        )

    print("=" * 68)
    print("UÇTAN UCA CANLI VİDEO SONUÇLARI")
    print("=" * 68)
    print(f"Beklenen Şişe Sayısı : {len(expected_seq)}")
    print(f"Tespit & Kontrol     : {len(all_results)} şişe (çift sayım yok!)")
    print(f"Doğru Karar Oranı    : {correct}/{len(expected_seq)} (%{correct / max(1, len(expected_seq)) * 100:.2f})")
    print(f"İşlenen Kare / Hız   : {frame_idx} kare, {elapsed:.1f} sn (~{avg_fps:.1f} FPS canlı hız!)")
    print(f"İşaretli Video       : {out_video_path}")

    # Vitrin görselini kaydet
    if showcase_frames:
        fig, axes = plt.subplots(2, 2, figsize=(15, 8.5), dpi=135)
        for ax, (title, img_rgb) in zip(axes.ravel(), showcase_frames[:4]):
            ax.imshow(img_rgb)
            color = "#c0392b" if title.startswith("KUSURLU") else "#1e8449"
            ax.set_title(title, fontsize=11.5, fontweight="bold", color=color)
            ax.axis("off")
        fig.suptitle(
            f"Adım 4.3: Birleşik AI Kalite Kontrol Hattı (YOLO + PatchCore) — {correct}/{len(expected_seq)} Doğru",
            fontsize=13.5,
            fontweight="bold",
            y=0.98,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        showcase_path = OUTPUT_DIR / "06_pipeline_showcase.png"
        fig.savefig(showcase_path)
        plt.close(fig)
        print(f"Vitrin Görseli       : {showcase_path}")
    print("=" * 68)


if __name__ == "__main__":
    run_demo_evaluation()
