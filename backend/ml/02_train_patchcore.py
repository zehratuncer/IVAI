"""
Adım 3.1: Anomalib / PatchCore Kusur Tespit Modeli Eğitimi (Aşama 1)

PatchCore nasıl öğrenir?
1. Önceden milyonlarca görüntüyle eğitilmiş bir görme ağı (backbone: wide_resnet50_2)
   kullanarak 209 adet SAĞLAM şişeyi küçük yamalara (patch) böler ve sayısal özellikler çıkarır.
2. Tüm bu sağlam yama özelliklerinin en temsili %10'unu (coreset_sampling_ratio=0.1) seçerek
   kompakt bir "Sağlam Hafıza Bankası (Memory Bank)" oluşturur.
3. Yeni bir şişe geldiğinde onun yamalarını bu hafıza bankasıyla karşılaştırır:
   en yakın sağlam yamadan ne kadar uzaksa, o bölge o kadar KUSURLU kabul edilir!
"""

import json
import shutil
import time
import warnings
from pathlib import Path

import torch
from anomalib.data import MVTecAD
from anomalib.deploy import ExportType
from anomalib.engine import Engine
from anomalib.models import Patchcore

warnings.filterwarnings("ignore", category=FutureWarning)

BACKEND_DIR = Path(__file__).resolve().parent.parent
MVTEC_ROOT = BACKEND_DIR / "data" / "mvtec"
WEIGHTS_DIR = BACKEND_DIR / "weights"
RESULTS_DIR = BACKEND_DIR / "outputs" / "patchcore_train"

IMAGE_SIZE = (256, 256)
BACKBONE = "wide_resnet50_2"
BATCH_SIZE = 8  # GTX 1650 (4 GB VRAM) için güvenli paket boyutu


def main() -> None:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    use_gpu = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if use_gpu else "CPU"

    print("=" * 64)
    print("ADIM 3.1: PATCHCORE KUSUR TESPİT MODELİ EĞİTİMİ")
    print("=" * 64)
    print(f"Cihaz (Device)      : {device_name}")
    print(f"Omurga (Backbone)   : {BACKBONE}")
    print(f"Görüntü Boyutu      : {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}")
    print(f"Batch Size          : {BATCH_SIZE}")
    print(f"Veri Seti           : {MVTEC_ROOT / 'bottle'}")
    print("=" * 64)

    start_time = time.time()

    # 1. Veri Modülünü Hazırla
    # Windows'ta çoklu iş parçacığı (multiprocessing) sorunlarını önlemek için num_workers=0 kullanılır.
    datamodule = MVTecAD(
        root=MVTEC_ROOT,
        category="bottle",
        train_batch_size=BATCH_SIZE,
        eval_batch_size=BATCH_SIZE,
        num_workers=0,
    )

    # 2. PatchCore Modelini Oluştur
    pre_processor = Patchcore.configure_pre_processor(image_size=IMAGE_SIZE)
    model = Patchcore(
        backbone=BACKBONE,
        layers=("layer2", "layer3"),
        pre_trained=True,
        coreset_sampling_ratio=0.1,
        num_neighbors=9,
        pre_processor=pre_processor,
        visualizer=False,
    )

    # 3. Anomalib Engine ile Eğit (fit)
    engine = Engine(
        accelerator="gpu" if use_gpu else "cpu",
        devices=1,
        default_root_dir=RESULTS_DIR,
    )

    print("\n[1/2] PatchCore sağlam şişeleri öğreniyor (Hafıza Bankası oluşturuluyor)...")
    engine.fit(model=model, datamodule=datamodule)

    # 4. Modeli Bağımsız PyTorch (.pt) Formatında Dışa Aktar
    print("\n[2/2] Eğitilmiş model dışa aktarılıyor (.pt)...")
    exported_path = engine.export(
        model=model,
        export_type=ExportType.TORCH,
        export_root=RESULTS_DIR / "export",
        model_file_name="patchcore_bottle",
    )

    final_model_path = WEIGHTS_DIR / "patchcore_bottle.pt"
    shutil.copy2(exported_path, final_model_path)

    elapsed = time.time() - start_time
    memory_bank_shape = list(model.model.memory_bank.shape)

    # Eşik değerlerini (threshold) bilgi olarak kaydet
    def _extract_scalar(attr) -> float | None:
        if attr is None:
            return None
        val = attr.value if hasattr(attr, "value") else attr
        return float(val.item()) if hasattr(val, "item") else float(val)

    image_threshold = _extract_scalar(getattr(model.post_processor, "image_threshold", None))
    pixel_threshold = _extract_scalar(getattr(model.post_processor, "pixel_threshold", None))

    info = {
        "model": "Patchcore",
        "backbone": BACKBONE,
        "category": "bottle",
        "image_size": list(IMAGE_SIZE),
        "batch_size": BATCH_SIZE,
        "coreset_sampling_ratio": 0.1,
        "num_neighbors": 9,
        "device": device_name,
        "memory_bank_shape": memory_bank_shape,
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold,
        "training_seconds": round(elapsed, 2),
        "weights_path": str(final_model_path),
        "weights_size_mb": round(final_model_path.stat().st_size / (1024 * 1024), 2),
    }

    info_path = WEIGHTS_DIR / "patchcore_info.json"
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 64)
    print("EĞİTİM TAMAMLANDI!")
    print("=" * 64)
    print(f"Toplam Süre         : {elapsed:.1f} saniye")
    print(f"Hafıza Bankası Boyu : {memory_bank_shape} (seçilen sağlam yama x özellik)")
    print(f"Görüntü Eşiği       : {image_threshold}")
    print(f"Model Dosyası       : {final_model_path} ({info['weights_size_mb']} MB)")
    print(f"Özet Bilgiler       : {info_path}")
    print("=" * 64)


if __name__ == "__main__":
    main()
