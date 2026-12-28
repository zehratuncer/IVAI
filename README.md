# Industrial Vision AI (IVAI) — Akıllı Kalite Kontrol Sistemi

Gerçek zamanlı üretim bandı görüntülerinden **ürün tespiti (YOLO11n)** ve **piksel hassasiyetinde kusur/anomali tespiti (Anomalib / PatchCore)** yapan, sonuçları canlı **MJPEG + WebSocket** akışıyla modern bir **Angular 22 Dark SCADA** kontrol panelinde raporlayan uçtan uca derin öğrenme uygulaması.

---

## Sistem Mimarisi

```text
[Üretim Bandı Videosu (1280x720 @ 30 FPS)]
        │
        ▼  OpenCV (Kare Kare Okuma)
[YOLO11n — Fine-Tuned Ürün Tespiti]  ──► Şişeyi bulur + Centroid Tracker ile tekil ID verir
        │
        ▼  Optik Sensör / Kontrol Çizgisi (Trigger Zone — her şişe için tam 1 kez)
[PatchCore — Anomali & Kusur Tespiti] ──► Kusur skoru (0.00–1.00) + 256x256 Isı Haritası
        │
        ├──► Skor < Eşik  ──► SAĞLAM (Yeşil)
        └──► Skor ≥ Eşik  ──► KUSURLU (Kırmızı + Hareket Halinde Canlı Isı Haritası)
        │
        ▼  FastAPI + SQLite + MJPEG Stream + WebSocket (/ws/events)
[Angular 22 Kalite Kontrol Dashboard'u (TR / EN)]
  • Canlı Bant Akışı & Hız/Eşik Kontrolleri    • Sürükle-Bırak Manuel Fotoğraf Testi
  • Canlı SVG Skor Zaman Çizelgesi & Donut     • Filtrelenebilir Geçmiş + CSV Rapor
  • 3'lü Yan Yana Isı Haritası Detay Modalı    • Açıklayıcı Tooltip'ler & Özel Vektör İkon
```

---

## Ölçülen Model Başarısı (NVIDIA GTX 1650 4 GB VRAM)

| Bileşen | Veri Seti / Test | Sonuç | Hız (GPU) |
| :--- | :--- | :--- | :--- |
| **PatchCore** (`wide_resnet50_2`) | MVTec AD `bottle` (83 görülmemiş test şişesi) | **Image AUROC: `%100.00`** • **Pixel AUROC: `%98.39`** • **F1: `%100.00`** (`0 FP`, `0 FN`) | `~87.9 ms / şişe` |
| **YOLO11n** (Fine-Tuned) | Sentetik tepeden bant doğrulama seti (40 görsel) | **`mAP@50`: `%100.00`** • **`mAP@50-95`: `%100.00`** | `13.1 ms / kare (~76 FPS)` |
| **Birleşik Canlı Hat** (`pipeline.py`) | `conveyor_demo.mp4` (24 görülmemiş test şişesi, 1895 HD kare) | **Takip: `24/24`** • **Doğru Karar: `24/24 (%100.00)`** | **`45.3 FPS`** canlı |

---

## Teknoloji Yığını

- **Derin Öğrenme & Görüntü İşleme:** PyTorch (CUDA 12.6), Anomalib 2.9 (PatchCore), Ultralytics YOLO11n, OpenCV, scikit-learn, Matplotlib
- **Backend & Depolama:** FastAPI, Uvicorn, Pydantic, WebSockets, SQLite (`ivai.db`)
- **Frontend:** Angular 22 (Standalone + Signals), SCSS (Dark SCADA teması), yerleşik TR/EN dil desteği, saf etkileşimli SVG grafikler
- **Tasarım:** Figma ile özel olarak tasarlanmış vektör uygulama ikonu ve çoklu çözünürlüklü favicon

---

## Klasör Yapısı

```text
IVAI/
├── README.md                  # Proje dokümantasyonu ve kurulum rehberi
├── PLAN.md                    # Teknik mimari ve tasarım kararları
├── TODO.md                    # Adım adım öğrenme günlüğü ve geliştirme kayıtları
├── start_ivai.bat             # Tek tıkla Backend + Frontend başlatıcı (Windows)
├── backend/
│   ├── requirements.txt       # Python kütüphane sürümleri
│   ├── ml/
│   │   ├── 00_download_data.py        # MVTec AD 'bottle' indirici (~149 MB)
│   │   ├── 01_explore_data.py         # Keşifsel veri analizi (EDA) & görseller
│   │   ├── 02_train_patchcore.py      # Aşama 1: PatchCore kusur modeli eğitimi
│   │   ├── 03_test_patchcore.py       # 83 test şişesinde AUROC / ısı haritası testi
│   │   ├── 04_generate_conveyor.py    # HD üretim bandı videosu & YOLO veri seti üretimi
│   │   ├── 05_train_yolo.py           # Tepeden şişe tespiti için YOLO11n fine-tuning
│   │   └── pipeline.py                # Birleşik OpenCV + YOLO + PatchCore hattı
│   └── app/
│       ├── main.py                    # FastAPI REST + MJPEG + WebSocket servisi
│       ├── stream_manager.py          # Arka plan canlı bant yöneticisi
│       ├── database.py                # SQLite kayıt ve görsel saklama katmanı
│       └── schemas.py                 # Pydantic veri şemaları
└── frontend/
    ├── public/                        # Özel IVAI SVG ikonu, favicon.ico & favicon.png
    └── src/app/
        ├── services/                  # IvaiApiService (REST + WS) & I18nService (TR/EN)
        └── components/                # ConveyorMonitor, ManualInspector, AnalyticsPanel, History, Modal
```

---

## Sıfırdan Kurulum ve Çalıştırma

### 1. Gereksinimler
- Python `3.11+` (NVIDIA GPU varsa güncel sürücü + CUDA 12.6 önerilir; CPU'da da çalışır)
- Node.js `20+` & npm

### 2. Backend Ortamını Kurma
```powershell
python -m venv backend/venv
backend/venv/Scripts/python.exe -m pip install --upgrade pip

# NVIDIA GPU (CUDA 12.6) için PyTorch:
backend/venv/Scripts/pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Diğer derin öğrenme ve FastAPI bağımlılıkları:
backend/venv/Scripts/pip.exe install -r backend/requirements.txt
```

### 3. Veri Setini İndirme ve Modelleri Eğitme (İlk Seferlik ~5 Dakika)
```powershell
backend/venv/Scripts/python.exe backend/ml/00_download_data.py
backend/venv/Scripts/python.exe backend/ml/01_explore_data.py
backend/venv/Scripts/python.exe backend/ml/02_train_patchcore.py
backend/venv/Scripts/python.exe backend/ml/03_test_patchcore.py
backend/venv/Scripts/python.exe backend/ml/04_generate_conveyor.py
backend/venv/Scripts/python.exe backend/ml/05_train_yolo.py
backend/venv/Scripts/python.exe backend/ml/pipeline.py
```

### 4. Frontend Kurulumu
```powershell
cd frontend
npm install
cd ..
```

### 5. Uygulamayı Başlatma

**Tek tıkla (Windows):**
Klasördeki **`start_ivai.bat`** dosyasına (veya özel ikonlu **`IVAI`** kısayoluna) çift tıkla — hem Backend hem Frontend otomatik açılır ve tarayıcı `http://localhost:4200` adresini başlatır!

**Veya iki ayrı terminalde manuel olarak:**
```powershell
# 1. Terminal — FastAPI Backend (http://127.0.0.1:8000 | Swagger: /docs)
backend/venv/Scripts/python.exe -m uvicorn backend.app.main:app --port 8000

# 2. Terminal — Angular Dashboard (http://localhost:4200)
cd frontend
npm start
```

---

## Temel API Uç Noktaları

| Yöntem | Yol | Açıklama |
| :--- | :--- | :--- |
| `GET` | `/api/health` | GPU ve model yüklenme durumu |
| `POST` | `/api/inspect?threshold=0.50` | Tekil şişe fotoğrafı yükle ve anında kusur + ısı haritası al |
| `GET` | `/api/stats` | Toplam, sağlam, kusurlu, kusur (fire) oranı ve ortalama süre |
| `GET` | `/api/inspections?status=DEFECTIVE` | Geçmiş kalite kontrol kayıtları (filtrelemeli) |
| `DELETE` | `/api/inspections` | Kayıtları ve yakalanan görselleri temizle |
| `GET` | `/api/stream/video` | İşaretli canlı üretim bandı **MJPEG** video akışı |
| `POST` | `/api/stream/start` / `pause` / `reset` | Canlı üretim bandı oynatma kontrolü |
| `POST` | `/api/stream/config` | Canlı `threshold`, `speed` (`0.25x–2.0x`) ve `loop` ayarı |
| `WS` | `/ws/events` | Yeni analiz sonuçları ve istatistikler için anlık WebSocket akışı |
