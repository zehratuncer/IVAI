"""
Adım 2.2: MVTec AD 'bottle' Veri Setini Görselleştirme ve İnceleme (EDA)

Bu script derin öğrenmede her projenin ilk altın kuralı olan
"Model eğitmeden önce verini gözünle gör (Exploratory Data Analysis)" adımını uygular:
1. Eğitim ve test sınıflarının dağılım grafiğini çizer (01_dataset_distribution.png).
2. Sağlam ve 3 farklı kusur tipini (büyük kırık, küçük kırık, kirlilik)
   orijinal fotoğraf + Ground Truth maskesi + kırmızı bindirme (overlay) şeklinde
   yan yana karşılaştırır (01_dataset_samples.png).
3. Görüntülerin piksel istatistiklerini (ortalama parlaklık, RGB dağılımı) hesaplar.
"""

from pathlib import Path
import cv2
import matplotlib
import numpy as np

# Pencere açmadan doğrudan dosyaya yüksek kaliteli grafik kaydetmek için Agg backend
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BACKEND_DIR = Path(__file__).resolve().parent.parent
BOTTLE_DIR = BACKEND_DIR / "data" / "mvtec" / "bottle"
OUTPUT_DIR = BACKEND_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_pixel_stats() -> None:
    """Eğitim (sağlam) görüntülerinin temel piksel istatistiklerini hesaplar."""
    train_images = sorted((BOTTLE_DIR / "train" / "good").glob("*.png"))
    if not train_images:
        raise FileNotFoundError(
            f"Veri seti bulunamadı: {BOTTLE_DIR}. Önce 00_download_data.py çalıştırın."
        )

    sizes = set()
    channel_means = []
    channel_stds = []

    for img_path in train_images:
        bgr = cv2.imread(str(img_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        sizes.add((rgb.shape[1], rgb.shape[0]))
        channel_means.append(rgb.mean(axis=(0, 1)))
        channel_stds.append(rgb.std(axis=(0, 1)))

    mean_rgb = np.mean(channel_means, axis=0)
    std_rgb = np.mean(channel_stds, axis=0)

    print("=" * 60)
    print("EĞİTİM VERİSİ PİKSEL İSTATİSTİKLERİ (train/good)")
    print("=" * 60)
    print(f"Toplam görüntü sayısı  : {len(train_images)}")
    print(f"Farklı çözünürlükler   : {sizes}")
    print(
        f"RGB Ortalama (0-1)     : R={mean_rgb[0]:.3f}, G={mean_rgb[1]:.3f}, B={mean_rgb[2]:.3f}"
    )
    print(
        f"RGB Std Sapma (0-1)    : R={std_rgb[0]:.3f}, G={std_rgb[1]:.3f}, B={std_rgb[2]:.3f}"
    )
    print("=" * 60)


def plot_distribution() -> Path:
    """Eğitim ve test sınıflarının adet dağılım grafiğini kaydeder."""
    categories = [
        ("Eğitim:\nSağlam (good)", len(list((BOTTLE_DIR / "train" / "good").glob("*.png"))), "#2ecc71"),
        ("Test:\nSağlam (good)", len(list((BOTTLE_DIR / "test" / "good").glob("*.png"))), "#27ae60"),
        ("Test:\nBüyük Kırık", len(list((BOTTLE_DIR / "test" / "broken_large").glob("*.png"))), "#e74c3c"),
        ("Test:\nKüçük Kırık", len(list((BOTTLE_DIR / "test" / "broken_small").glob("*.png"))), "#e67e22"),
        ("Test:\nKirlilik / Leke", len(list((BOTTLE_DIR / "test" / "contamination").glob("*.png"))), "#9b59b6"),
    ]

    labels = [c[0] for c in categories]
    counts = [c[1] for c in categories]
    colors = [c[2] for c in categories]

    fig, ax = plt.subplots(figsize=(10, 5), dpi=140)
    bars = ax.bar(labels, counts, color=colors, edgecolor="#2c3e50", linewidth=0.8)

    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 3,
            f"{count}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_title(
        "MVTec AD 'bottle' Veri Seti Dağılımı (Eğitimde Sadece Sağlam Örnekler!)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Görüntü Sayısı", fontsize=11)
    ax.set_ylim(0, max(counts) + 28)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "01_dataset_distribution.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[KAYDEDİLDİ] Dağılım grafiği -> {out_path}")
    return out_path


def create_overlay(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Kusur maskesinin beyaz bölgelerini orijinal fotoğraf üstüne kırmızı yarı saydam çizer."""
    overlay = rgb.copy()
    defect_pixels = mask > 127
    if np.any(defect_pixels):
        red = np.array([255, 45, 45], dtype=np.float32)
        overlay[defect_pixels] = (
            0.55 * overlay[defect_pixels].astype(np.float32) + 0.45 * red
        ).astype(np.uint8)
        # Kusur çevresine net kırmızı kontur çiz
        contours, _ = cv2.findContours(
            (mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, (255, 0, 0), 4)
    return overlay


def plot_samples() -> Path:
    """Sağlam + 3 kusur tipini (Orijinal / Ground Truth Maske / Kırmızı Bindirme) çizer."""
    sample_specs = [
        ("Sağlam (train/good)", BOTTLE_DIR / "train" / "good" / "000.png", None),
        (
            "Büyük Kırık (broken_large)",
            BOTTLE_DIR / "test" / "broken_large" / "000.png",
            BOTTLE_DIR / "ground_truth" / "broken_large" / "000_mask.png",
        ),
        (
            "Küçük Kırık (broken_small)",
            BOTTLE_DIR / "test" / "broken_small" / "000.png",
            BOTTLE_DIR / "ground_truth" / "broken_small" / "000_mask.png",
        ),
        (
            "Kirlilik / Leke (contamination)",
            BOTTLE_DIR / "test" / "contamination" / "000.png",
            BOTTLE_DIR / "ground_truth" / "contamination" / "000_mask.png",
        ),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(14, 10.5), dpi=140)
    row_titles = [
        "1. Orijinal Fotoğraf",
        "2. Ground Truth Maske\n(Beyaz = Kusur)",
        "3. Kusurun Yeri\n(Kırmızı İşaretli)",
    ]

    for col_idx, (title, img_path, mask_path) in enumerate(sample_specs):
        bgr = cv2.imread(str(img_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if mask_path is not None and mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            defect_ratio = (mask > 127).mean() * 100
            mask_caption = f"Kusur alanı: %{defect_ratio:.2f}"
        else:
            mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
            mask_caption = "Kusur yok (%0.00)"

        overlay = create_overlay(rgb, mask)

        # Satır 0: Orijinal
        axes[0, col_idx].imshow(rgb)
        axes[0, col_idx].set_title(title, fontsize=11, fontweight="bold", pad=8)

        # Satır 1: Ground Truth Maske
        axes[1, col_idx].imshow(mask, cmap="gray", vmin=0, vmax=255)
        axes[1, col_idx].set_xlabel(mask_caption, fontsize=9.5, color="#34495e")

        # Satır 2: Bindirme (Overlay)
        axes[2, col_idx].imshow(overlay)

        for row_idx in range(3):
            axes[row_idx, col_idx].set_xticks([])
            axes[row_idx, col_idx].set_yticks([])

    for row_idx, r_title in enumerate(row_titles):
        axes[row_idx, 0].set_ylabel(r_title, fontsize=10.5, fontweight="bold", labelpad=10)

    fig.suptitle(
        "MVTec AD 'bottle' Örnek Görüntüler ve Kusur Maskeleri",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = OUTPUT_DIR / "01_dataset_samples.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[KAYDEDİLDİ] Örnek karşılaştırma görseli -> {out_path}")
    return out_path


if __name__ == "__main__":
    compute_pixel_stats()
    plot_distribution()
    plot_samples()
