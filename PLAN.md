# Industrial Vision AI (IVAI) — Akıllı Kalite Kontrol Projesi Planı

Bu belge, **Industrial Vision AI (Akıllı Kalite Kontrol)** projesinin mimarisini, kullanılacak derin öğrenme yaklaşımlarını, klasör yapısını ve geliştirme aşamalarını sıfırdan anlaşılır şekilde açıklar.

---

## 1. Projenin Amacı

Bir üretim bandından geçen **cam şişelerin** kamera görüntüsünü gerçek zamanlı olarak işleyip:
1. Bandın üzerindeki şişeyi tespit etmek (**Ürün Tespiti — Object Detection**),
2. Şişede kırık, çatlak, leke veya deformasyon olup olmadığını tespit etmek (**Anomali / Kusur Tespiti — Anomaly Detection**),
3. Kusurlu bölgeyi görsel ısı haritası (**Heatmap**) ile işaretlemek,
4. Her şişe için kalite kontrol kararı (`SAĞLAM` / `KUSURLU`) ve kusur skoru üretmek,
5. Tüm sonuçları ve canlı görüntüyü modern bir **Angular Kalite Kontrol Paneli** üzerinden raporlamak.

---

## 2. Donanım ve Teknoloji Yığını (Tech Stack)

| Katman | Teknoloji | Neden Bu Teknolojiyi Seçtik? |
| :--- | :--- | :--- |
| **Donanım** | NVIDIA GTX 1650 (4 GB VRAM) + Ryzen 5 5500 | PatchCore eğitimi (MVTec `bottle`) ve YOLO çıkarımı yerel GPU'da 1-2 dakikada rahatça çalışır. |
| **Veri Seti** | MVTec AD — `bottle` kategorisi | Endüstriyel kalite kontrol standardı. ~209 sağlam eğitim görseli + kırık/kirli/sağlam test görselleri içerir. |
| **Ürün Tespiti** | Ultralytics **YOLO** (`yolov8n` / `yolo11n`) | Çok hızlı ve hafif nesne tespit modeli. Tepeden (top-down) şişe tespiti için ince ayar (fine-tuning) yapılacak. |
| **Kusur Tespiti** | **Anomalib** — **PatchCore** | Sadece *sağlam* ürünlerle öğrenir. Daha önce hiç görmediği kusur tiplerini bile yakalayıp piksel bazında yerini işaretler. |
| **Görüntü / Video İşleme** | **OpenCV** | Video okuma, üretim bandı simülasyonu oluşturma, ürün kırpma ve görsel işaretleme işlemleri. |
| **Backend (API)** | **FastAPI** + Uvicorn + SQLite | Python tabanlı AI modellerini doğrudan ve yüksek performansla web servisi olarak sunar; canlı akış ve kayıt tutar. |
| **Frontend (Dashboard)** | **Angular** | Canlı üretim bandı akışını, KPI sayaçlarını, kusur ısı haritalarını ve geçmiş analizleri gösteren web arayüzü. |

---

## 3. Sistem Mimarisi (Büyük Resim)

Sistem iki ana aşamadan oluşur:

### Aşama 1 — Çevrimdışı Eğitim (Offline Training)
```
[MVTec Bottle: Sadece Sağlam Görseller]
        │
        ▼
[Anomalib / PatchCore] ──► "Normal şişe nasıl görünür?" hafıza bankasını oluşturur
        │
        ▼
[Kaydedilen Model: patchcore_bottle]


[Sentetik Bant Görselleri + Etiketler]
        │
        ▼
[YOLO Fine-Tuning] ──► "Tepeden görünen şişe nerede?" konum tespitini öğrenir
        │
        ▼
[Kaydedilen Model: bottle_yolo.pt]
```

### Aşama 2 — Gerçek Zamanlı Kalite Kontrol Hattı (Online Inference)
```
[Üretim Bandı Videosu (conveyor_demo.mp4)]
        │
        ▼ (OpenCV: Kare kare okuma)
[YOLO Modeli] ──► Şişeyi bulur ve konumunu (Bounding Box) çizer
        │
        ▼ (Şişe "Kontrol Bölgesi"ne girdiğinde 1 kez tetiklenir)
[Kırpılan Şişe Görüntüsü]
        │
        ▼
[PatchCore Modeli] ──► Kusur Skoru (0.0 - 1.0) + Isı Haritası (Heatmap) üretir
        │
        ├──► Skor < Eşik Değeri  ──► SAĞLAM (Yeşil)
        └──► Skor >= Eşik Değeri ──► KUSURLU (Kırmızı + Kusur Haritası)
        │
        ▼ (FastAPI + SQLite + MJPEG / WebSocket)
[Angular Kalite Kontrol Dashboard'u]
  • Canlı Bant Akışı        • Anlık Sayaçlar (Toplam / Sağlam / Kusurlu / Hata %)
  • Son Kontroller Tablosu  • Kusur Isı Haritası İnceleme  • Manuel Fotoğraf Testi
```

---

## 4. Önemli Derin Öğrenme Tasarım Kararları

1. **Neden MVTec Test Görsellerinden Üretim Bandı Videosu Üretiyoruz? (Domain Shift Önleme)**
   - MVTec `bottle` görselleri tam tepeden (top-down) ve sabit ışıkta çekilmiştir.
   - Modelin eğitimde *hiç görmediği* test klasöründeki sağlam ve kusurlu şişeleri hareketli bir üretim bandı videosuna dönüştürerek hem gerçek fabrika kamerasını (tepeden ağız/kırık kontrolü) simüle edeceğiz hem de **Domain Shift (Alan Kayması)** yaşamadan yüksek doğruluk alacağız.

2. **Neden Standart YOLO Yerine Fine-Tuned YOLO Kullanıyoruz?**
   - Hazır COCO YOLO modelleri şişeleri çoğunlukla *yandan* tanımaya eğitilmiştir.
   - Tepeden dairesel görünen şişeleri şaşmadan yakalaması için küçük ve hızlı bir **Transfer Learning (İnce Ayar)** eğitimi yapacağız. Bu sayede derin öğrenmede hem **Object Detection** hem **Anomaly Detection** deneyimi kazanacağız.

3. **Neden Her Video Karesinde Değil, Tetikleme Bölgesinde (Trigger Zone) Kontrol Yapıyoruz?**
   - 30 FPS bir videoda aynı şişe ekranda ~60 kare boyunca kalır. Aynı şişeyi 60 kez saymamak ve GPU'yu yormamak için gerçek fabrikalardaki sensör mantığını kullanacağız: Şişenin merkezi kameranın ortasındaki **Kontrol Çizgisinden (Trigger Zone)** geçtiği anda bir kez kırpılıp PatchCore'a gönderilecek!

4. **GTX 1650 (4 GB VRAM) Bellek Yönetimi**
   - PatchCore eğitiminde bellek taşması (`CUDA Out of Memory`) yaşamamak için optimize görüntü boyutu (`256x256`) ve uygun `batch_size` (8 veya 16) seçeceğiz.
   - Hafif ve güçlü omurga (backbone) seçimiyle (örn. `resnet18` veya `wide_resnet50_2` bellek durumuna göre) hem yüksek başarı hem hızlı çalışma sağlayacağız.

---

## 5. Proje Klasör Yapısı

```text
IVAI/
├── PLAN.md                     # Bu dosya: Projenin ana teknik planı
├── TODO.md                     # Adım adım yapılacaklar ve öğretici geliştirme günlüğü
├── Proje.txt                   # İlk proje tanımı
├── backend/                    # Python: Derin öğrenme modelleri + FastAPI servisi
│   ├── venv/                   # İzole Python sanal ortamı
│   ├── data/                   # Veri setleri
│   │   ├── mvtec/              # MVTec AD bottle veri seti
│   │   ├── yolo_dataset/       # Tepeden şişe tespiti için sentetik YOLO veri seti
│   │   └── videos/             # Üretim bandı simülasyon videoları (conveyor_demo.mp4)
│   ├── ml/                     # Derin öğrenme ve görüntü işleme kodları
│   │   ├── 01_explore_data.py        # Veri setini inceleme & örnek görsel oluşturma
│   │   ├── 02_train_patchcore.py     # PatchCore kusur tespit modeli eğitimi
│   │   ├── 03_test_patchcore.py      # Model değerlendirme & ısı haritası testi
│   │   ├── 04_generate_conveyor.py   # Üretim bandı videosu & YOLO veri seti üretimi
│   │   ├── 05_train_yolo.py          # Tepeden şişe tespiti için YOLO eğitimi
│   │   └── pipeline.py               # OpenCV + YOLO + PatchCore birleşik hattı
│   ├── weights/                # Eğitilmiş modellerin kaydedildiği klasör
│   ├── outputs/                # Test görselleri, ısı haritaları ve kaydedilen kusurlar
│   ├── app/                    # FastAPI Web Servisi
│   │   ├── main.py             # API rotaları, canlı video akışı, WebSocket
│   │   ├── schemas.py          # Veri doğrulama şemaları (Pydantic)
│   │   └── database.py         # SQLite kalite kontrol geçmişi ve istatistikler
│   └── requirements.txt        # Python kütüphane listesi
└── frontend/                   # Angular Kalite Kontrol Dashboard'u
    └── (Angular CLI projesi)
```

---

## 6. Fazlar Özeti

- **Faz 1:** Ortam Kurulumu ve Donanım Hazırlığı (Python, CUDA/GPU, Kütüphaneler)
- **Faz 2:** Veri Setini İndirme ve Tanıma (MVTec AD `bottle`)
- **Faz 3:** Kusur Tespit Modeli Eğitimi ve Testi (Anomalib / PatchCore)
- **Faz 4:** Üretim Bandı Simülasyonu ve Ürün Tespiti (OpenCV + YOLO + Birleşik Hat)
- **Faz 5:** FastAPI Backend Servisi (API, Canlı Akış, Kayıtlar, İstatistikler)
- **Faz 6:** Angular Kalite Kontrol Dashboard'u (Canlı İzleme, Isı Haritası, Grafikler)
- **Faz 7:** Uçtan Uca Test, Hassasiyet Ayarı ve Proje Dokümantasyonu

> Detaylı adım listesi ve her adımda öğrendiklerimizin kaydı için **[TODO.md](TODO.md)** dosyasını takip edeceğiz.
