"""
Adım 3.2: PatchCore Modelini Test Etme, Metrik Analizi ve Isı Haritası (Heatmap) Üretme

Bu script eğittiğimiz PatchCore modelini (patchcore_bottle.pt) eğitimde HİÇ GÖRMEDİĞİ
83 test şişesi üzerinde değerlendirir:
1. Görüntü bazlı (Image-level) başarıyı ölçer: AUROC, Accuracy, Precision, Recall, F1.
2. Piksel bazlı (Pixel-level) başarıyı ölçer: Model kusurun tam yerini doğru boyuyor mu?
3. GPU üzerinde tek bir şişenin analiz süresini (milisaniye) hesaplar.
4. İki eğitici görsel üretir:
   - 03_patchcore_heatmaps.png: Orijinal / Gerçek Maske / Isı Haritası / Bindirme (4 sınıf)
   - 03_patchcore_metrics.png : Skor Dağılımı + Eşik Çizgisi ve Karışıklık Matrisi (Confusion Matrix)
"""

import json
import os
import time
import warnings
from pathlib import Path

# Kendi eğittiğimiz yerel .pt modelini yüklemek için Anomalib'in güvenlik onayını açıyoruz
os.environ["TRUST_REMOTE_CODE"] = "1"
warnings.filterwarnings("ignore")

import cv2
import matplotlib
import numpy as np
import torch
from anomalib.deploy import TorchInferencer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BACKEND_DIR = Path(__file__).resolve().parent.parent
BOTTLE_DIR = BACKEND_DIR / "data" / "mvtec" / "bottle"
WEIGHTS_PATH = BACKEND_DIR / "weights" / "patchcore_bottle.pt"
OUTPUT_DIR = BACKEND_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def build_heatmap_overlay(
    rgb: np.ndarray, anomaly_map: np.ndarray, is_defective: bool
) -> tuple[np.ndarray, np.ndarray]:
    """
    PatchCore'un ürettiği 0-1 aralığındaki anomaly_map matrisini:
    1) Renkli ısı haritasına (mavi=normal, sarı/kırmızı=kusur) dönüştürür.
    2) Orijinal şişe fotoğrafı üzerine yarı saydam şekilde bindirir.
    """
    h, w = rgb.shape[:2]
    amap = cv2.resize(anomaly_map.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    amap_clipped = np.clip(amap, 0.0, 1.0)
    amap_u8 = (amap_clipped * 255).astype(np.uint8)

    heatmap_bgr = cv2.applyColorMap(amap_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # Sağlam alanları fazla boyamamak için adaptif saydamlık: yüksek kusurlu piksel daha belirgin görünür
    alpha = np.clip(amap_clipped * 0.75, 0.0, 0.65)[..., None]
    overlay = (rgb.astype(np.float32) * (1.0 - alpha) + heatmap_rgb.astype(np.float32) * alpha).astype(
        np.uint8
    )

    # Eğer kusurlu ise 0.5 üzerindeki piksel bölgelerinin etrafına net kırmızı kontur çiz
    if is_defective:
        binary = (amap_clipped >= 0.5).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 40, 40), 4)

    return heatmap_rgb, overlay


def main() -> None:
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(
            f"Model dosyası bulunamadı: {WEIGHTS_PATH}. Önce 02_train_patchcore.py çalıştırın."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 64)
    print("ADIM 3.2: PATCHCORE MODEL DEĞERLENDİRME VE ISI HARİTASI TESTİ")
    print("=" * 64)
    print(f"Model   : {WEIGHTS_PATH.name}")
    print(f"Cihaz   : {device.upper()}")

    inferencer = TorchInferencer(path=WEIGHTS_PATH, device=device)

    # Tüm test görüntülerini topla
    test_dir = BOTTLE_DIR / "test"
    gt_dir = BOTTLE_DIR / "ground_truth"
    categories = ["good", "broken_large", "broken_small", "contamination"]

    y_true = []
    y_pred = []
    y_scores = []
    category_scores: dict[str, list[float]] = {cat: [] for cat in categories}

    pixel_trues = []
    pixel_preds = []
    infer_times_ms = []

    # Görselleştirme için her kategoriden ilk örneği sakla
    showcase_samples = {}

    # İlk tahmin GPU ısınması (warm-up) içerdiği için hız ölçümüne 2. görüntüden başla
    first_pass = True

    for cat in categories:
        img_paths = sorted((test_dir / cat).glob("*.png"))
        is_gt_defect = 0 if cat == "good" else 1

        for idx, img_path in enumerate(img_paths):
            t0 = time.perf_counter()
            prediction = inferencer.predict(image=img_path)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if not first_pass:
                infer_times_ms.append(elapsed_ms)
            first_pass = False

            score = float(prediction.pred_score.squeeze().item())
            pred_label = int(bool(prediction.pred_label.squeeze().item()))
            amap = prediction.anomaly_map.squeeze().detach().cpu().numpy()

            y_true.append(is_gt_defect)
            y_pred.append(pred_label)
            y_scores.append(score)
            category_scores[cat].append(score)

            # Piksel bazlı AUROC için Ground Truth maskesini 256x256 boyutunda hizala
            if cat == "good":
                gt_mask_small = np.zeros_like(amap, dtype=np.uint8)
                gt_mask_full = np.zeros((900, 900), dtype=np.uint8)
            else:
                gt_path = gt_dir / cat / f"{img_path.stem}_mask.png"
                gt_mask_full = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
                gt_mask_small = (
                    cv2.resize(gt_mask_full, (amap.shape[1], amap.shape[0]), interpolation=cv2.INTER_NEAREST)
                    > 127
                ).astype(np.uint8)

            pixel_trues.append(gt_mask_small.ravel())
            pixel_preds.append(amap.ravel())

            if idx == 0:
                bgr = cv2.imread(str(img_path))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                showcase_samples[cat] = {
                    "rgb": rgb,
                    "gt_mask": gt_mask_full,
                    "amap": amap,
                    "score": score,
                    "pred_label": pred_label,
                    "filename": img_path.name,
                }

    # --- Metrikleri Hesapla ---
    image_auroc = float(roc_auc_score(y_true, y_scores))
    pixel_auroc = float(roc_auc_score(np.concatenate(pixel_trues), np.concatenate(pixel_preds)))
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    avg_ms = float(np.mean(infer_times_ms))

    print("\n" + "=" * 64)
    print(f"TEST SONUÇLARI ({len(y_true)} Görüntü — Modelin Hiç Görmediği Test Seti)")
    print("=" * 64)
    print(f"Görüntü Bazlı AUROC (Image AUROC) : {image_auroc * 100:.2f}%")
    print(f"Piksel Bazlı AUROC  (Pixel AUROC) : {pixel_auroc * 100:.2f}%")
    print(f"Doğruluk (Accuracy)               : {acc * 100:.2f}%")
    print(f"Kesinlik (Precision)              : {prec * 100:.2f}%")
    print(f"Duyarlılık (Recall)               : {rec * 100:.2f}%")
    print(f"F1 Skoru                          : {f1 * 100:.2f}%")
    print(f"Ortalama Tahmin Süresi (GPU)      : {avg_ms:.1f} ms / şişe (~{1000.0 / avg_ms:.1f} şişe/sn)")
    print("-" * 64)
    print(f"Doğru Sağlam (TN): {tn} | Yanlış Alarm (FP): {fp}")
    print(f"Kaçırılan Kusur (FN): {fn} | Doğru Kusurlu (TP): {tp}")
    print("-" * 64)
    print("Kategori Bazlı Ortalama Kusur Skorları (0.00 = Sağlam, 1.00 = Kusurlu):")
    for cat in categories:
        vals = category_scores[cat]
        print(f"  - {cat:<16}: ort={np.mean(vals):.3f} | min={np.min(vals):.3f} | max={np.max(vals):.3f}")
    print("=" * 64)

    # --- Görsel 1: Isı Haritaları Karşılaştırması ---
    cat_titles = {
        "good": "Sağlam (good)",
        "broken_large": "Büyük Kırık",
        "broken_small": "Küçük Kırık",
        "contamination": "Kirlilik / Leke",
    }
    row_labels = [
        "1. Orijinal + Karar",
        "2. Gerçek Kusur\n(Ground Truth)",
        "3. PatchCore\nIsı Haritası",
        "4. Dashboard Görünümü\n(Bindirme + Kontur)",
    ]

    fig, axes = plt.subplots(4, 4, figsize=(14, 13.5), dpi=140)
    for col, cat in enumerate(categories):
        s = showcase_samples[cat]
        heatmap_rgb, overlay = build_heatmap_overlay(s["rgb"], s["amap"], bool(s["pred_label"]))
        decision_txt = "KUSURLU" if s["pred_label"] == 1 else "SAĞLAM"
        decision_color = "#c0392b" if s["pred_label"] == 1 else "#27ae60"

        axes[0, col].imshow(s["rgb"])
        axes[0, col].set_title(
            f"{cat_titles[cat]}\nTahmin: {decision_txt} (Skor: {s['score']:.2f})",
            fontsize=10.5,
            fontweight="bold",
            color=decision_color,
            pad=8,
        )

        axes[1, col].imshow(s["gt_mask"], cmap="gray", vmin=0, vmax=255)
        axes[2, col].imshow(heatmap_rgb)
        axes[3, col].imshow(overlay)

        for r in range(4):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])

    for r, rlabel in enumerate(row_labels):
        axes[r, 0].set_ylabel(rlabel, fontsize=10, fontweight="bold", labelpad=10)

    fig.suptitle(
        f"PatchCore Kusur Tespit Sonuçları — Image AUROC: %{image_auroc*100:.1f} | Pixel AUROC: %{pixel_auroc*100:.1f}",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    heatmaps_path = OUTPUT_DIR / "03_patchcore_heatmaps.png"
    fig.savefig(heatmaps_path)
    plt.close(fig)
    print(f"[KAYDEDİLDİ] Isı haritaları görseli -> {heatmaps_path}")

    # --- Görsel 2: Skor Dağılımı + Karışıklık Matrisi ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=140)

    # Sol panel: Kategoriye göre skor noktaları ve Eşik (0.50) çizgisi
    palette = {
        "good": "#27ae60",
        "broken_large": "#e74c3c",
        "broken_small": "#e67e22",
        "contamination": "#9b59b6",
    }
    rng = np.random.default_rng(42)
    for idx, cat in enumerate(categories):
        vals = category_scores[cat]
        jitter = rng.uniform(-0.18, 0.18, size=len(vals))
        ax1.scatter(
            np.full(len(vals), idx) + jitter,
            vals,
            color=palette[cat],
            alpha=0.85,
            s=48,
            edgecolors="#2c3e50",
            linewidth=0.5,
            label=cat_titles[cat],
        )

    ax1.axhline(0.5, color="#c0392b", linestyle="--", linewidth=1.8, label="Karar Eşiği (0.50)")
    ax1.set_xticks(range(len(categories)))
    ax1.set_xticklabels([cat_titles[c] for c in categories], fontsize=9.5)
    ax1.set_ylim(-0.05, 1.08)
    ax1.set_ylabel("Kusur Skoru (0 = Sağlam, 1 = Kusurlu)", fontsize=10.5)
    ax1.set_title("Test Şişelerinin Kusur Skoru Dağılımı", fontsize=12, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Sağ panel: Confusion Matrix
    im = ax2.imshow(cm, cmap="Blues")
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(["Tahmin: SAĞLAM", "Tahmin: KUSURLU"], fontsize=10)
    ax2.set_yticklabels(["Gerçek: SAĞLAM", "Gerçek: KUSURLU"], fontsize=10)
    ax2.set_title(
        f"Karışıklık Matrisi (Accuracy: %{acc*100:.1f} | F1: %{f1*100:.1f})",
        fontsize=12,
        fontweight="bold",
    )

    cell_labels = [["Doğru Sağlam\n(TN)", "Yanlış Alarm\n(FP)"], ["Kaçırılan Kusur\n(FN)", "Doğru Kusurlu\n(TP)"]]
    max_val = cm.max() if cm.max() > 0 else 1
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            text_color = "white" if val > max_val * 0.5 else "#2c3e50"
            ax2.text(
                j,
                i,
                f"{val}\n{cell_labels[i][j]}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=11.5,
                fontweight="bold",
            )

    plt.tight_layout()
    metrics_path = OUTPUT_DIR / "03_patchcore_metrics.png"
    fig.savefig(metrics_path)
    plt.close(fig)
    print(f"[KAYDEDİLDİ] Metrik ve skor grafiği -> {metrics_path}")

    # JSON özet kaydet
    eval_summary = {
        "total_test_images": len(y_true),
        "image_auroc": round(image_auroc, 4),
        "pixel_auroc": round(pixel_auroc, 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "avg_inference_ms_per_bottle": round(avg_ms, 2),
        "category_score_stats": {
            cat: {
                "count": len(vals),
                "mean": round(float(np.mean(vals)), 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
            }
            for cat, vals in category_scores.items()
        },
    }
    eval_json_path = OUTPUT_DIR / "03_patchcore_eval.json"
    eval_json_path.write_text(json.dumps(eval_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[KAYDEDİLDİ] Değerlendirme özeti   -> {eval_json_path}")


if __name__ == "__main__":
    main()
