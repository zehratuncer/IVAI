"""
Adım 4.2: Tepeden (Top-Down) Şişe Tespiti için YOLO İnce Ayar (Fine-Tuning) Eğitimi

Neden Transfer Learning / Fine-Tuning yapıyoruz?
Standart COCO veri setiyle eğitilmiş hazır YOLO modelleri şişeleri genelde YANDAN
tanır. Bizim kameramız üretim bandına TEPEDEN baktığı için, hafif ve çok hızlı olan
YOLO11n (nano) modelini temel alıp 20 epoch boyunca kendi 160+40 bant görüntümüzle
ince ayar (fine-tuning) yapıyoruz.

Sonuç:
- Eğitilmiş model: backend/weights/bottle_yolo.pt
- Eğitim özeti   : backend/weights/yolo_info.json
- Test görseli   : backend/outputs/05_yolo_predictions.png (conveyor_demo.mp4 karelerinde)
"""

import json
import shutil
import time
from pathlib import Path

import cv2
import matplotlib
import torch
from ultralytics import YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATASET_YAML = BACKEND_DIR / "data" / "yolo_dataset" / "dataset.yaml"
VIDEO_PATH = BACKEND_DIR / "data" / "videos" / "conveyor_demo.mp4"
WEIGHTS_DIR = BACKEND_DIR / "weights"
PRETRAINED_DIR = WEIGHTS_DIR / "pretrained"
OUTPUT_DIR = BACKEND_DIR / "outputs"

BASE_MODEL_NAME = "yolo11n.pt"
EPOCHS = 20
IMG_SIZE = 640
BATCH_SIZE = 8


def visualize_video_predictions(model: YOLO) -> Path:
    """Eğitilmiş YOLO modelini hiç görmediği conveyor_demo.mp4 karelerinde görsel test eder."""
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_indices = [
        int(total_frames * 0.14),
        int(total_frames * 0.38),
        int(total_frames * 0.64),
        int(total_frames * 0.88),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), dpi=135)
    axes_flat = axes.ravel()

    for ax, fidx in zip(axes_flat, sample_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame_bgr = cap.read()
        if not ok:
            continue

        results = model.predict(frame_bgr, imgsz=IMG_SIZE, conf=0.5, verbose=False)[0]
        vis = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        count = 0
        for box in results.boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            conf = float(box.conf[0].item())
            count += 1
            cv2.rectangle(vis, (x1, y1), (x2, y2), (46, 204, 113), 4)
            label = f"bottle {conf * 100:.1f}%"
            cv2.rectangle(vis, (x1, max(0, y1 - 32)), (x1 + 210, y1), (46, 204, 113), -1)
            cv2.putText(
                vis,
                label,
                (x1 + 6, max(22, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )

        ax.imshow(vis)
        ax.set_title(
            f"Demo Video Kare #{fidx} — Tespit Edilen: {count} şişe",
            fontsize=11,
            fontweight="bold",
        )
        ax.axis("off")

    cap.release()
    fig.suptitle(
        "Adım 4.2: Fine-Tuned YOLO11n — Üretim Bandı Videosu Üzerinde Şişe Tespiti",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = OUTPUT_DIR / "05_yolo_predictions.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[KAYDEDİLDİ] YOLO video test önizlemesi -> {out_path}")
    return out_path


def main() -> None:
    if not DATASET_YAML.exists():
        raise FileNotFoundError(
            f"YOLO veri seti bulunamadı: {DATASET_YAML}. Önce 04_generate_conveyor.py çalıştırın."
        )

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    use_gpu = torch.cuda.is_available()
    device = 0 if use_gpu else "cpu"
    device_name = torch.cuda.get_device_name(0) if use_gpu else "CPU"

    print("=" * 64)
    print("ADIM 4.2: YOLO11n TEPEDEN ŞİŞE TESPİTİ EĞİTİMİ (FINE-TUNING)")
    print("=" * 64)
    print(f"Cihaz (Device) : {device_name}")
    print(f"Temel Model    : {BASE_MODEL_NAME}")
    print(f"Epoch / Batch  : {EPOCHS} epoch | batch={BATCH_SIZE} | imgsz={IMG_SIZE}")
    print(f"Veri Seti      : {DATASET_YAML}")
    print("=" * 64)

    t0 = time.time()

    # Temel modeli backend/weights/pretrained/ altında sakla (proje kökü temiz kalsın)
    base_weights = PRETRAINED_DIR / BASE_MODEL_NAME
    model = YOLO(str(base_weights))

    # GTX 1650 (Turing) kartlarda FP16 AMP bazen NaN kayıp üretebildiği için amp=False kullanıyoruz
    train_results = model.train(
        data=str(DATASET_YAML),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=device,
        workers=0,
        amp=False,
        patience=10,
        project=str(OUTPUT_DIR / "yolo_train"),
        name="bottle_detector",
        exist_ok=True,
        verbose=True,
    )

    best_pt = Path(train_results.save_dir) / "weights" / "best.pt"
    final_pt = WEIGHTS_DIR / "bottle_yolo.pt"
    shutil.copy2(best_pt, final_pt)

    # En iyi modeli yükleyip doğrulama (val) metriklerini ve demo video tahmin hızını ölç
    best_model = YOLO(str(final_pt))
    val_metrics = best_model.val(data=str(DATASET_YAML), imgsz=IMG_SIZE, device=device, workers=0, verbose=False)

    # Hız testi (10 kare ortalama)
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    ok, sample_frame = cap.read()
    cap.release()
    speed_ms = 0.0
    if ok:
        # 2 ısınma tahmini
        for _ in range(2):
            best_model.predict(sample_frame, imgsz=IMG_SIZE, verbose=False)
        t_start = time.perf_counter()
        runs = 15
        for _ in range(runs):
            best_model.predict(sample_frame, imgsz=IMG_SIZE, verbose=False)
        if use_gpu:
            torch.cuda.synchronize()
        speed_ms = ((time.perf_counter() - t_start) / runs) * 1000.0

    visualize_video_predictions(best_model)

    elapsed = time.time() - t0
    info = {
        "model": "YOLO11n (fine-tuned)",
        "base_weights": BASE_MODEL_NAME,
        "epochs": EPOCHS,
        "imgsz": IMG_SIZE,
        "device": device_name,
        "mAP50": round(float(val_metrics.box.map50), 4),
        "mAP50_95": round(float(val_metrics.box.map), 4),
        "precision": round(float(val_metrics.box.mp), 4),
        "recall": round(float(val_metrics.box.mr), 4),
        "avg_inference_ms_per_frame": round(speed_ms, 2),
        "training_seconds": round(elapsed, 2),
        "weights_path": str(final_pt),
        "weights_size_mb": round(final_pt.stat().st_size / (1024 * 1024), 2),
    }
    info_path = WEIGHTS_DIR / "yolo_info.json"
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 64)
    print("YOLO EĞİTİMİ TAMAMLANDI!")
    print("=" * 64)
    print(f"Toplam Süre        : {elapsed:.1f} saniye")
    print(f"mAP@50             : {info['mAP50'] * 100:.2f}%")
    print(f"mAP@50-95          : {info['mAP50_95'] * 100:.2f}%")
    print(f"Precision / Recall : {info['precision'] * 100:.2f}% / {info['recall'] * 100:.2f}%")
    print(f"Tahmin Hızı (GPU)  : {info['avg_inference_ms_per_frame']:.1f} ms / kare (~{1000.0 / max(1.0, speed_ms):.0f} FPS)")
    print(f"Model Dosyası      : {final_pt} ({info['weights_size_mb']} MB)")
    print("=" * 64)


if __name__ == "__main__":
    main()
