# Industrial Vision AI (IVAI) — Adım Adım Yapılacaklar ve Öğrenme Günlüğü

Bu dosya hem yapılacak işlerin listesi hem de **derin öğrenme öğrenme günlüğümüz** olacak.  
Her adım tamamlandığında işaretlenecek (`[x]`) ve altına **ne yaptığımız** ile **neden yaptığımız / ne öğrendiğimiz** basitçe yazılacaktır.

---

## Faz 1: Ortam Kurulumu ve Hazırlık

### - [ ] Adım 1.1: Donanım ve Kurulu Araçların Kontrolü
- **Ne Yapılacak?**
  Bilgisayardaki NVIDIA GTX 1650 ekran kartının sürücü/CUDA desteğini, kurulu Python sürümünü, Node.js ve Angular CLI durumunu kontrol edeceğiz.
- **Ne Yaptık?**
  _Henüz yapılmadı._
- **Neden Yaptık? / Ne Öğrendik?**
  _Adım tamamlandığında doldurulacak._

### - [ ] Adım 1.2: Proje Klasör Yapısı, Sanal Ortam (`venv`) ve PyTorch (GPU) Kurulumu
- **Ne Yapılacak?**
  `backend/` alt klasörlerini oluşturacağız, projeye özel Python sanal ortamı (`venv`) açacağız ve GPU destekli PyTorch kurup ekran kartımızın Python tarafından göründüğünü doğrulayacağız.
- **Ne Yaptık?**
  _Henüz yapılmadı._
- **Neden Yaptık? / Ne Öğrendik?**
  _Adım tamamlandığında doldurulacak._

### - [ ] Adım 1.3: Derin Öğrenme ve API Kütüphanelerinin Kurulumu
- **Ne Yapılacak?**
  `anomalib`, `ultralytics` (YOLO), `opencv-python`, `fastapi`, `uvicorn` ve yardımcı kütüphaneleri kurup `requirements.txt` dosyasına kaydedeceğiz.
- **Ne Yaptık?**
  _Henüz yapılmadı._
- **Neden Yaptık? / Ne Öğrendik?**
  _Adım tamamlandığında doldurulacak._

---

## Faz 2: Veri Setini Tanıma (MVTec AD — Bottle)

### - [ ] Adım 2.1: MVTec `bottle` Veri Setini İndirme ve Klasör Yapısını İnceleme
- **Ne Yapılacak?**
  MVTec AD veri setinin `bottle` (şişe) kategorisini `backend/data/mvtec/` klasörüne indireceğiz. `train/good`, `test/good`, `test/broken_large`, `test/broken_small`, `test/contamination` ve `ground_truth` klasörlerini inceleyeceğiz.
- **Ne Yaptık?**
  _Henüz yapılmadı._
- **Neden Yaptık? / Ne Öğrendik?**
  _Adım tamamlandığında doldurulacak._

### - [ ] Adım 2.2: Veri Setini Görselleştirme ve Analiz (`01_explore_data.py`)
- **Ne Yapılacak?**
  Sağlam ve kusurlu şişelerin sayısını, çözünürlüğünü ve örnek fotoğraflarla kusur maskelerini (ground truth) tek bir karşılaştırma görselinde birleştiren script yazacağız.
- **Ne Yaptık?**
  _Henüz yapılmadı._
- **Neden Yaptık? / Ne Öğrendik?**
  _Adım tamamlandığında doldurulacak._

---

## Faz 3: Aşama 1 — Kusur Tespit Modeli Eğitimi (Anomalib / PatchCore)

### - [ ] Adım 3.1: PatchCore Modelini Eğitme (`02_train_patchcore.py`)
- **Ne Yapılacak?**
  Anomalib kütüphanesiyle PatchCore modelini sadece **sağlam** şişeler üzerinde GTX 1650 GPU ile eğiteceğiz ve eğitilmiş modeli `backend/weights/` altına kaydedeceğiz.
- **Ne Yaptık?**
  _Henüz yapılmadı._
- **Neden Yaptık? / Ne Öğrendik?**
  _Adım tamamlandığında doldurulacak._

### - [ ] Adım 3.2: Modeli Test Etme ve Kusur Isı Haritası Üretme (`03_test_patchcore.py`)
- **Ne Yapılacak?**
  Modeli eğitimde hiç görmediği sağlam ve kırık/kirli test şişeleri üzerinde çalıştıracağız. AUROC / F1 skorlarını, eşik değerini (threshold) inceleyecek ve kusurlu bölgeleri gösteren ısı haritaları (heatmap) üreteceğiz.
- **Ne Yaptık?**
  _Henüz yapılmadı._
- **Neden Yaptık? / Ne Öğrendik?**
  _Adım tamamlandığında doldurulacak._

---

## Faz 4: Aşama 2 — Üretim Bandı Simülasyonu ve Ürün Tespiti (OpenCV + YOLO)

### - [ ] Adım 4.1: Üretim Bandı Videosu ve YOLO Eğitim Verisi Üretimi (`04_generate_conveyor.py`)
- **Ne Yapılacak?**
  1) MVTec test şişelerinden hareketli, gerçekçi bir üretim bandı videosu (`conveyor_demo.mp4`) üreteceğiz.
  2) YOLO'nun tepeden şişe tespitini öğrenmesi için otomatik etiketli (bounding box) sentetik eğitim görüntüleri hazırlayacağız.
- **Ne Yaptık?**
  _Henüz yapılmadı._
- **Neden Yaptık? / Ne Öğrendik?**
  _Adım tamamlandığında doldurulacak._

### - [ ] Adım 4.2: Tepeden Şişe Tespiti için YOLO Eğitimi (`05_train_yolo.py`)
- **Ne Yapılacak?**
  Hafif bir YOLO modelini (`yolov8n` / `yolo11n`) oluşturduğumuz sentetik bant verisiyle ince ayar (fine-tuning) yaparak eğiteceğiz ve `backend/weights/bottle_yolo.pt` olarak kaydedeceğiz.
- **Ne Yaptık?**
  _Henüz yapılmadı._
- **Neden Yaptık? / Ne Öğrendik?**
  _Adım tamamlandığında doldurulacak._

### - [ ] Adım 4.3: Birleşik AI Kalite Kontrol Hattı (`pipeline.py`)
- **Ne Yapılacak?**
  OpenCV + YOLO + PatchCore üçlüsünü tek bir sınıfta birleştireceğiz: Video akışından kare okuyacak, YOLO ile şişeyi bulacak, şişe kontrol çizgisinden (trigger zone) geçerken kırpıp PatchCore'a gönderecek ve sonucu + ısı haritasını üretecek.
- **Ne Yaptık?**
  _Henüz yapılmadı._
- **Neden Yaptık? / Ne Öğrendik?**
  _Adım tamamlandığında doldurulacak._

---

## Faz 5: Backend Servisi Geliştirme (FastAPI)

### - [ ] Adım 5.1: FastAPI İskeleti, Veritabanı ve Manuel Görüntü Kontrolü
- **Ne Yapılacak?**
  FastAPI uygulamasını, CORS ayarlarını, SQLite kayıt tablosunu (`database.py`) ve tek bir şişe fotoğrafı yükleyip anında kusur analizi yaptıran `POST /api/inspect` uç noktasını geliştireceğiz.
- **Ne Yaptık?**
  _Henüz yapılmadı._
- **Neden Yaptık? / Ne Öğrendik?**
  _Adım tamamlandığında doldurulacak._

### - [ ] Adım 5.2: Canlı Üretim Bandı Akışı ve İstatistik API'leri
- **Ne Yapılacak?**
  Canlı işaretli video akışı (`/api/stream`), bant başlatma/durdurma/hız kontrolü, anlık sonuç bildirimi (WebSocket veya polling) ve özet istatistik/geçmiş kayıt endpoint'lerini (`/api/stats`, `/api/inspections`) ekleyeceğiz.
- **Ne Yaptık?**
  _Henüz yapılmadı._
- **Neden Yaptık? / Ne Öğrendik?**
  _Adım tamamlandığında doldurulacak._

---

## Faz 6: Kalite Kontrol Paneli (Angular Dashboard)

### - [ ] Adım 6.1: Angular Projesini Kurma ve Temel Dashboard İskeleti
- **Ne Yapılacak?**
  `frontend/` altında Angular projesini oluşturup FastAPI servisine bağlanacak API servisini ve modern endüstriyel kontrol paneli yerleşimini (layout) kuracağız.
- **Ne Yaptık?**
  _Henüz yapılmadı._
- **Neden Yaptık? / Ne Öğrendik?**
  _Adım tamamlandığında doldurulacak._

### - [ ] Adım 6.2: Canlı Bant İzleme, KPI Kartları ve Manuel Test Alanı
- **Ne Yapılacak?**
  Canlı kamera akışı ekranını, anlık KPI kartlarını (Toplam Şişe, Sağlam, Kusurlu, Hata Oranı %), başlat/durdur/eşik ayarı kontrollerini ve sürükle-bırak fotoğraf test ekranını yapacağız.
- **Ne Yaptık?**
  _Henüz yapılmadı._
- **Neden Yaptık? / Ne Öğrendik?**
  _Adım tamamlandığında doldurulacak._

### - [ ] Adım 6.3: Kalite Kontrol Geçmişi, Isı Haritası İnceleme ve Grafikler
- **Ne Yapılacak?**
  Geçmiş kontroller tablosunu (filtreleme: Tümü / Sağlam / Kusurlu), satıra tıklayınca orijinal görüntü ile PatchCore ısı haritasını yan yana gösteren inceleme penceresini ve özet grafikleri ekleyeceğiz.
- **Ne Yaptık?**
  _Henüz yapılmadı._
- **Neden Yaptık? / Ne Öğrendik?**
  _Adım tamamlandığında doldurulacak._

---

## Faz 7: Uçtan Uca Test ve Tamamlama

### - [ ] Adım 7.1: Sistem Testi, Hassasiyet Kalibrasyonu ve `README.md`
- **Ne Yapılacak?**
  Backend ve Frontend'i birlikte çalıştırıp uçtan uca test edeceğiz, eşik değerini (threshold) gözden geçirip projeyi çalıştırma rehberini (`README.md`) yazacağız.
- **Ne Yaptık?**
  _Henüz yapılmadı._
- **Neden Yaptık? / Ne Öğrendik?**
  _Adım tamamlandığında doldurulacak._
