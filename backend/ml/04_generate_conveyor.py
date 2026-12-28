"""
Adım 4.1: Gerçekçi Üretim Bandı Videosu ve Sentetik YOLO Eğitim Verisi Üretimi

Bu script iki kritik görev yapar:
1. Üretim Bandı Demo Videosu (backend/data/videos/conveyor_demo.mp4):
   - MVTec'in TEST klasöründeki (modelin eğitimde hiç görmediği) sağlam, kırık ve kirli
     şişeleri, fabrikalardaki arkadan aydınlatmalı (backlit) beyaz kalite kontrol bandı
     üzerinde soldan sağa kayacak şekilde 1280x720 @ 30 FPS HD videoya dönüştürür.
   - Gerçek etiket sırasını conveyor_demo_manifest.json olarak kaydeder (test doğrulaması için).

2. Sentetik YOLO Eğitim Veri Seti (backend/data/yolo_dataset/):
   - SADECE train/good şişelerini kullanarak (sıfır veri sızıntısı / no data leakage!)
     160 eğitim + 40 doğrulama görüntüsü ve otomatik YOLO etiket dosyaları (.txt) üretir.
   - Böylece Adım 4.2'de YOLO'ya "tepeden görünen şişe tam olarak nerede?" görevini öğreteceğiz.
"""

import json
import random
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BACKEND_DIR = Path(__file__).resolve().parent.parent
BOTTLE_DIR = BACKEND_DIR / "data" / "mvtec" / "bottle"
VIDEO_DIR = BACKEND_DIR / "data" / "videos"
YOLO_DIR = BACKEND_DIR / "data" / "yolo_dataset"
OUTPUT_DIR = BACKEND_DIR / "outputs"

# HD Üretim Bandı Sahne Ayarları
FRAME_W = 1280
FRAME_H = 720
RAIL_H = 115  # Üst ve alt metal ray yüksekliği (orta aydınlatmalı bant: y=115..605)
FPS = 30
BOTTLE_CANVAS_SIZE = 420  # 900x900 MVTec görselinin bant üzerindeki boyutu


def draw_conveyor_background(scroll_offset: float, width: int = FRAME_W, height: int = FRAME_H) -> np.ndarray:
    """
    Fabrikalarda cam şişe kontrolünde kullanılan arkadan aydınlatmalı (backlit)
    beyaz konveyör bandı ve üst/alt metal rayları çizer.
    scroll_offset değiştikçe raylardaki hareket işaretleri ve bant çizgileri kayar.
    """
    rail_h = int(RAIL_H * (height / FRAME_H))
    frame = np.full((height, width, 3), 255, dtype=np.uint8)

    # Üst ve alt metal konveyör rayları (koyu endüstriyel gri)
    frame[:rail_h, :] = (52, 56, 62)
    frame[height - rail_h :, :] = (52, 56, 62)

    # Ray iç kenarlarına metalik şerit ve hafif gölge
    border_h = max(4, int(10 * (height / FRAME_H)))
    frame[rail_h - border_h : rail_h, :] = (95, 102, 112)
    frame[height - rail_h : height - rail_h + border_h, :] = (95, 102, 112)

    # Rayların üzerinde akan hareket işaretleri (bandın aktığını gözle hissettirir)
    step = int(120 * (width / FRAME_W))
    tick_w = max(8, int(22 * (width / FRAME_W)))
    tick_h = max(4, int(10 * (height / FRAME_H)))
    offset_px = int(scroll_offset * (width / FRAME_W)) % step

    for x in range(-step + offset_px, width + step, step):
        # Üst rayda sarı-gri güvenlik / yön işaretleri
        x1, x2 = max(0, x), min(width, x + tick_w)
        if x2 > x1:
            cv2.rectangle(
                frame,
                (x1, int(rail_h * 0.42)),
                (x2, int(rail_h * 0.42) + tick_h),
                (70, 175, 225),
                -1,
            )
            cv2.rectangle(
                frame,
                (x1, height - int(rail_h * 0.42) - tick_h),
                (x2, height - int(rail_h * 0.42)),
                (70, 175, 225),
                -1,
            )
            # Ray vidaları / rulman noktaları
            cx = x + tick_w // 2
            if 0 <= cx < width:
                r = max(3, int(5 * (width / FRAME_W)))
                cv2.circle(frame, (cx, int(rail_h * 0.78)), r, (140, 146, 155), -1)
                cv2.circle(frame, (cx, height - int(rail_h * 0.78)), r, (140, 146, 155), -1)

    return frame


def get_bottle_tight_bbox(bottle_bgr: np.ndarray) -> tuple[int, int, int, int]:
    """
    Beyaz arka plan üzerindeki şişenin tam kapsayıcı kutusunu (x1, y1, x2, y2) otomatik bulur.
    Böylece YOLO etiketleri piksel hassasiyetinde şişeyi sarar.
    """
    gray = cv2.cvtColor(bottle_bgr, cv2.COLOR_BGR2GRAY)
    mask = gray < 240
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        h, w = bottle_bgr.shape[:2]
        return 0, 0, w, h
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def place_bottle_on_frame(
    frame: np.ndarray, bottle_bgr: np.ndarray, center_x: int, center_y: int
) -> tuple[int, int, int, int] | None:
    """
    Şişeyi beyaz arka plana dikişsiz (seamless) şekilde yerleştirir ve
    ekran içinde kalan gerçek bounding box koordinatlarını (x1, y1, x2, y2) döner.
    """
    fh, fw = frame.shape[:2]
    bh, bw = bottle_bgr.shape[:2]

    # Şişenin kendi içindeki sıkı kutusu
    bx1, by1, bx2, by2 = get_bottle_tight_bbox(bottle_bgr)

    # Hedef kare koordinatları (şişe görselinin tamamı)
    dst_x1 = center_x - bw // 2
    dst_y1 = center_y - bh // 2
    dst_x2 = dst_x1 + bw
    dst_y2 = dst_y1 + bh

    # Çerçeve sınırlarına kırp (şişe kenardan girerken veya çıkarken)
    clip_x1 = max(0, dst_x1)
    clip_y1 = max(0, dst_y1)
    clip_x2 = min(fw, dst_x2)
    clip_y2 = min(fh, dst_y2)

    if clip_x2 <= clip_x1 or clip_y2 <= clip_y1:
        return None

    src_x1 = clip_x1 - dst_x1
    src_y1 = clip_y1 - dst_y1
    src_x2 = src_x1 + (clip_x2 - clip_x1)
    src_y2 = src_y1 + (clip_y2 - clip_y1)

    roi_frame = frame[clip_y1:clip_y2, clip_x1:clip_x2]
    roi_bottle = bottle_bgr[src_y1:src_y2, src_x1:src_x2]

    # Beyaz arka plan (255) min işlemiyle tamamen şeffaf kalır, şişe net oturur
    frame[clip_y1:clip_y2, clip_x1:clip_x2] = np.minimum(roi_frame, roi_bottle)

    # Sıkı bounding box'ın sahnedeki koordinatları
    obj_x1 = max(0, dst_x1 + bx1)
    obj_y1 = max(0, dst_y1 + by1)
    obj_x2 = min(fw, dst_x1 + bx2)
    obj_y2 = min(fh, dst_y1 + by2)

    # Şişenin en az %25'i görünüyorsa geçerli kutu olarak dön
    visible_w = obj_x2 - obj_x1
    visible_h = obj_y2 - obj_y1
    full_w = max(1, bx2 - bx1)
    if visible_w < full_w * 0.25 or visible_h < 20:
        return None

    return obj_x1, obj_y1, obj_x2, obj_y2


def generate_conveyor_video() -> tuple[Path, list[np.ndarray]]:
    """MVTec test şişelerinden gerçekçi 1280x720 @ 30 FPS üretim bandı videosu üretir."""
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    test_dir = BOTTLE_DIR / "test"

    rng = random.Random(42)

    # Dengeli ve gerçekçi fabrika akışı: 12 sağlam + 4 büyük kırık + 4 küçük kırık + 4 kirlilik = 24 şişe
    selected: list[dict] = []
    picks = [
        ("good", 12),
        ("broken_large", 4),
        ("broken_small", 4),
        ("contamination", 4),
    ]
    for cat, count in picks:
        files = sorted((test_dir / cat).glob("*.png"))
        chosen = rng.sample(files, k=min(count, len(files)))
        for p in chosen:
            selected.append(
                {
                    "category": cat,
                    "is_defective": cat != "good",
                    "source_file": f"test/{cat}/{p.name}",
                    "path": p,
                }
            )

    rng.shuffle(selected)

    # Tüm seçilen şişeleri belleğe al (420x420)
    bottles_data = []
    for idx, item in enumerate(selected):
        img = cv2.imread(str(item["path"]))
        resized = cv2.resize(img, (BOTTLE_CANVAS_SIZE, BOTTLE_CANVAS_SIZE), interpolation=cv2.INTER_AREA)
        # Hafif dikey rastgelelik (gerçek bantta şişeler milimetrik hizada olmaz)
        y_jitter = rng.randint(-18, 18)
        bottles_data.append(
            {
                "order": idx + 1,
                "category": item["category"],
                "is_defective": item["is_defective"],
                "source_file": item["source_file"],
                "image": resized,
                "y": FRAME_H // 2 + y_jitter,
            }
        )

    speed_px_per_frame = 8  # 240 px/sn — pürüzsüz fabrika hızı
    spacing_px = 580  # İki şişe merkezi arası mesafe
    start_x = -BOTTLE_CANVAS_SIZE // 2 - 40
    last_bottle_start_x = start_x - (len(bottles_data) - 1) * spacing_px
    total_distance = (FRAME_W + BOTTLE_CANVAS_SIZE // 2 + 80) - last_bottle_start_x
    total_frames = int(np.ceil(total_distance / speed_px_per_frame))

    video_path = VIDEO_DIR / "conveyor_demo.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, FPS, (FRAME_W, FRAME_H))

    preview_frame_indices = {
        int(total_frames * 0.12),
        int(total_frames * 0.35),
        int(total_frames * 0.62),
        int(total_frames * 0.85),
    }
    preview_frames: list[np.ndarray] = []

    print(f"[1/2] Üretim bandı videosu oluşturuluyor: {len(bottles_data)} şişe, {total_frames} kare ({total_frames / FPS:.1f} sn)...")
    for frame_idx in range(total_frames):
        scroll = frame_idx * speed_px_per_frame
        frame = draw_conveyor_background(scroll_offset=scroll)

        for i, b in enumerate(bottles_data):
            cx = int(start_x - i * spacing_px + scroll)
            if -BOTTLE_CANVAS_SIZE <= cx <= FRAME_W + BOTTLE_CANVAS_SIZE:
                place_bottle_on_frame(frame, b["image"], cx, b["y"])

        writer.write(frame)
        if frame_idx in preview_frame_indices:
            preview_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    writer.release()

    # Manifest dosyasını kaydet (Adım 4.3'te uçtan uca doğruluk kontrolü için harika!)
    manifest = {
        "video_file": video_path.name,
        "resolution": [FRAME_W, FRAME_H],
        "fps": FPS,
        "total_frames": total_frames,
        "duration_seconds": round(total_frames / FPS, 2),
        "total_bottles": len(bottles_data),
        "good_count": sum(1 for b in bottles_data if not b["is_defective"]),
        "defective_count": sum(1 for b in bottles_data if b["is_defective"]),
        "sequence": [
            {
                "order": b["order"],
                "category": b["category"],
                "is_defective": b["is_defective"],
                "source_file": b["source_file"],
            }
            for b in bottles_data
        ],
    }
    manifest_path = VIDEO_DIR / "conveyor_demo_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    size_mb = video_path.stat().st_size / (1024 * 1024)
    print(f"      [TAMAM] Video kaydedildi -> {video_path} ({size_mb:.2f} MB)")
    print(f"      [TAMAM] Manifest kaydedildi -> {manifest_path}")
    return video_path, preview_frames


def rotate_bottle_on_white(img: np.ndarray, angle: float) -> np.ndarray:
    """Şişeyi beyaz arka planı bozmadan rastgele açıyla döndürür."""
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        img,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def generate_yolo_dataset() -> tuple[Path, list[tuple[np.ndarray, list[tuple[int, int, int, int]]]]]:
    """
    SADECE train/good şişelerini kullanarak YOLO formatında sentetik eğitim & doğrulama
    veri seti üretir (160 train + 40 val = 200 görüntü, 640x360).
    """
    rng = random.Random(123)
    train_good_files = sorted((BOTTLE_DIR / "train" / "good").glob("*.png"))

    # Eğitim ve doğrulama şişelerini ayır (YOLO val görselleri ayrı şişelerden üretilsin)
    rng.shuffle(train_good_files)
    split_idx = int(len(train_good_files) * 0.8)
    split_sources = {
        "train": (train_good_files[:split_idx], 160),
        "val": (train_good_files[split_idx:], 40),
    }

    yolo_w, yolo_h = 640, 360
    sample_labeled: list[tuple[np.ndarray, list[tuple[int, int, int, int]]]] = []

    print("[2/2] Sentetik YOLO eğitim veri seti üretiliyor (160 train + 40 val)...")
    for split_name, (source_files, num_images) in split_sources.items():
        img_dir = YOLO_DIR / "images" / split_name
        lbl_dir = YOLO_DIR / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        # Önceki çalıştırmadan kalma dosyaları temizle
        for old in list(img_dir.glob("*")) + list(lbl_dir.glob("*")):
            old.unlink()

        for i in range(num_images):
            scroll = rng.uniform(0, 1000)
            frame = draw_conveyor_background(scroll_offset=scroll, width=yolo_w, height=yolo_h)

            # %10 boş bant (negatif örnek — YOLO boş bantta şişe uydurmasın!), %55 1 şişe, %35 2 şişe
            r = rng.random()
            if r < 0.10:
                n_bottles = 0
            elif r < 0.65:
                n_bottles = 1
            else:
                n_bottles = 2

            boxes_px: list[tuple[int, int, int, int]] = []
            used_xs: list[int] = []

            for _ in range(n_bottles):
                src = rng.choice(source_files)
                bottle = cv2.imread(str(src))
                scale = rng.uniform(0.88, 1.08)
                b_size = int((BOTTLE_CANVAS_SIZE * (yolo_w / FRAME_W)) * scale)
                bottle = cv2.resize(bottle, (b_size, b_size), interpolation=cv2.INTER_AREA)
                bottle = rotate_bottle_on_white(bottle, rng.uniform(0, 360))

                # Çakışmayan X pozisyonu seç (kenardan kısmen giren şişeler dahil)
                for _attempt in range(20):
                    cx = rng.randint(40, yolo_w - 40)
                    if all(abs(cx - ux) > int(b_size * 0.95) for ux in used_xs):
                        used_xs.append(cx)
                        cy = yolo_h // 2 + rng.randint(-15, 15)
                        bbox = place_bottle_on_frame(frame, bottle, cx, cy)
                        if bbox is not None:
                            boxes_px.append(bbox)
                        break

            # Hafif ışık/kontrast çeşitliliği (gerçek kamera dayanıklılığı için)
            brightness = rng.uniform(0.94, 1.05)
            frame = np.clip(frame.astype(np.float32) * brightness, 0, 255).astype(np.uint8)

            img_path = img_dir / f"{split_name}_{i:04d}.jpg"
            lbl_path = lbl_dir / f"{split_name}_{i:04d}.txt"
            cv2.imwrite(str(img_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 94])

            # YOLO etiket formatı: <class_id> <x_center> <y_center> <width> <height> (0-1 arası normalize)
            yolo_lines = []
            for x1, y1, x2, y2 in boxes_px:
                xc = ((x1 + x2) / 2.0) / yolo_w
                yc = ((y1 + y2) / 2.0) / yolo_h
                bw = (x2 - x1) / yolo_w
                bh = (y2 - y1) / yolo_h
                yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            lbl_path.write_text("\n".join(yolo_lines), encoding="utf-8")

            if split_name == "train" and len(sample_labeled) < 2 and len(boxes_px) >= 1:
                sample_labeled.append((cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), boxes_px))

    # YOLO dataset.yaml yapılandırma dosyasını yaz
    yaml_content = (
        f"path: {YOLO_DIR.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"\n"
        f"names:\n"
        f"  0: bottle\n"
    )
    yaml_path = YOLO_DIR / "dataset.yaml"
    yaml_path.write_text(yaml_content, encoding="utf-8")
    print(f"      [TAMAM] YOLO veri seti ve yapılandırma hazır -> {yaml_path}")
    return yaml_path, sample_labeled


def save_preview(
    video_frames: list[np.ndarray],
    yolo_samples: list[tuple[np.ndarray, list[tuple[int, int, int, int]]]],
) -> Path:
    """Üretilen üretim bandı videosu ve etiketli YOLO örneklerinden önizleme görseli oluşturur."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), dpi=130)

    # Üst satır + sol alt: 4 video karesi
    for idx in range(min(4, len(video_frames))):
        r, c = (0, idx) if idx < 3 else (1, 0)
        axes[r, c].imshow(video_frames[idx])
        axes[r, c].set_title(f"Üretim Bandı Videosu — Örnek Kare #{idx + 1}", fontsize=10.5, fontweight="bold")
        axes[r, c].axis("off")

    # Sağ alt 2 kare: YOLO eğitim örnekleri + otomatik kutular
    for idx, (img_rgb, boxes) in enumerate(yolo_samples[:2]):
        vis = img_rgb.copy()
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (39, 174, 96), 3)
            cv2.putText(
                vis,
                "bottle (0)",
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (39, 174, 96),
                2,
            )
        axes[1, idx + 1].imshow(vis)
        axes[1, idx + 1].set_title(
            f"YOLO Eğitim Verisi #{idx + 1} ({len(boxes)} kutu etiketli)",
            fontsize=10.5,
            fontweight="bold",
            color="#1e8449",
        )
        axes[1, idx + 1].axis("off")

    fig.suptitle(
        "Adım 4.1: Üretim Bandı Simülasyon Videosu ve Otomatik Etiketli YOLO Verisi",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = OUTPUT_DIR / "04_conveyor_preview.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[KAYDEDİLDİ] Önizleme görseli -> {out_path}")
    return out_path


if __name__ == "__main__":
    print("=" * 64)
    print("ADIM 4.1: ÜRETİM BANDI VİDEOSU & YOLO EĞİTİM VERİSİ ÜRETİMİ")
    print("=" * 64)
    _, v_frames = generate_conveyor_video()
    _, y_samples = generate_yolo_dataset()
    save_preview(v_frames, y_samples)
    print("=" * 64)
    print("TÜM ÇIKTILAR HAZIR!")
