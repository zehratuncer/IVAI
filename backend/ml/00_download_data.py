"""
Adım 2.1: MVTec AD 'bottle' (Şişe) Veri Setini İndirme ve İnceleme Scripti

Neden ayrı bir script yazıyoruz?
Anomalib'in varsayılan indiricisi tüm MVTec arşivini (~5 GB, 15 kategori) indirir.
Biz sadece 'bottle' kategorisine odaklandığımız için doğrudan resmi MVTec sunucusundan
yalnızca bottle.tar.xz (~155 MB) dosyasını indirip açıyoruz.
"""

from pathlib import Path
import tarfile
import urllib.request
from PIL import Image
from tqdm import tqdm

# Proje yolları
BACKEND_DIR = Path(__file__).resolve().parent.parent
MVTEC_ROOT = BACKEND_DIR / "data" / "mvtec"
BOTTLE_DIR = MVTEC_ROOT / "bottle"
ARCHIVE_PATH = MVTEC_ROOT / "bottle.tar.xz"

BOTTLE_URL = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/bottle.tar.xz"


def download_with_progress(url: str, destination: Path) -> None:
    """Dosyayı ilerleme çubuğu (progress bar) ile indirir."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as response:
        total_size = int(response.headers.get("Content-Length", 0))
        with (
            open(destination, "wb") as out_file,
            tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc="bottle.tar.xz indiriliyor",
            ) as progress_bar,
        ):
            while True:
                chunk = response.read(1024 * 64)
                if not chunk:
                    break
                out_file.write(chunk)
                progress_bar.update(len(chunk))


def download_and_extract() -> None:
    """Veri seti klasörde yoksa indirir ve açar."""
    if BOTTLE_DIR.exists() and (BOTTLE_DIR / "train" / "good").exists():
        print(f"[BİLGİ] Veri seti zaten mevcut: {BOTTLE_DIR}")
        return

    print(f"[1/2] MVTec 'bottle' veri seti indiriliyor...\n      Kaynak: {BOTTLE_URL}")
    download_with_progress(BOTTLE_URL, ARCHIVE_PATH)

    print(f"[2/2] Arşiv açılıyor -> {MVTEC_ROOT}")
    with tarfile.open(ARCHIVE_PATH, mode="r:xz") as tar:
        tar.extractall(path=MVTEC_ROOT, filter="data")

    # Geçici arşiv dosyasını temizle
    ARCHIVE_PATH.unlink(missing_ok=True)
    print("[TAMAM] Veri seti başarıyla hazırlandı!\n")


def inspect_dataset() -> None:
    """İndirilen klasör yapısını, dosya sayılarını ve örnek çözünürlüğü özetler."""
    print("=" * 60)
    print("MVTec AD — 'bottle' Veri Seti Özeti")
    print("=" * 60)

    for split in ["train", "test", "ground_truth"]:
        split_dir = BOTTLE_DIR / split
        if not split_dir.exists():
            continue
        print(f"\n[{split.upper()}]")
        total = 0
        for sub_dir in sorted(split_dir.iterdir()):
            if sub_dir.is_dir():
                images = sorted(sub_dir.glob("*.png"))
                count = len(images)
                total += count
                sample_info = ""
                if images:
                    with Image.open(images[0]) as img:
                        sample_info = f"(örnek boyut: {img.size[0]}x{img.size[1]}, mod: {img.mode})"
                print(f"  - {sub_dir.name:<18}: {count:>3} görüntü {sample_info}")
        print(f"  Toplam ({split}): {total} görüntü")

    print("\n" + "=" * 60)


def verify_with_anomalib() -> None:
    """Anomalib'in MVTecAD sınıfının klasörümüzü tanıdığını doğrular."""
    from anomalib.data import MVTecAD

    datamodule = MVTecAD(root=MVTEC_ROOT, category="bottle")
    datamodule.prepare_data()
    datamodule.setup()
    print(
        f"[ANOMALIB DOĞRULAMA] Eğitim (train): {len(datamodule.train_data)} | "
        f"Test: {len(datamodule.test_data)} görüntü başarıyla yüklendi!"
    )


if __name__ == "__main__":
    download_and_extract()
    inspect_dataset()
    verify_with_anomalib()
