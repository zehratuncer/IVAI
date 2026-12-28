# Industrial Vision AI (IVAI) — Adım Adım Yapılacaklar ve Öğrenme Günlüğü

Bu dosya hem yapılacak işlerin listesi hem de **derin öğrenme öğrenme günlüğümüz** olacak.  
Her adım tamamlandığında işaretlenecek (`[x]`) ve altına **ne yaptığımız** ile **neden yaptığımız / ne öğrendiğimiz** basitçe yazılacaktır.

---

## Faz 1: Ortam Kurulumu ve Hazırlık

### - [x] Adım 1.1: Donanım ve Kurulu Araçların Kontrolü
- **Ne Yapılacak?**
  Bilgisayardaki NVIDIA GTX 1650 ekran kartının sürücü/CUDA desteğini, kurulu Python sürümünü, Node.js ve Angular CLI durumunu kontrol edeceğiz.
- **Ne Yaptık?**
  Terminal üzerinden donanım ve geliştirme araçlarımızı taradık. Ortamımız tertemiz ve eksiksiz çıktı:
  - **Ekran Kartı (GPU):** `NVIDIA GeForce GTX 1650` (4 GB VRAM), Sürücü: `621.47`, CUDA Desteği: `13.5`
  - **Python & pip:** `Python 3.13.0` (64-bit) ve `pip 26.3`
  - **Anomalib Uyumluluğu:** Güncel `anomalib 2.9.1` sürümünün `Python >= 3.11` desteklediğini doğruladık (Python 3.13 ile uyumlu).
  - **Frontend Araçları:** `Node.js v24.18.0`, `npm 12.2.1` ve `Angular CLI 22.0.6` zaten kurulu.
  - **Boş Disk Alanı:** `C:` sürücüsünde ~98 GB boş yer var (veri seti ve kütüphaneler için fazlasıyla yeterli).
- **Neden Yaptık? / Ne Öğrendik?**
  - **CUDA nedir ve neden baktık?** Derin öğrenme modelleri aynı anda milyonlarca küçük matematik işlemi (matris çarpımı) yapar. İşlemci (CPU) bunları sırayla yaparken, NVIDIA ekran kartları **CUDA** teknolojisi sayesinde binlerce işlemi **aynı anda (paralel)** yapar. `nvidia-smi` ile ekran kartımızın ve sürücümüzün CUDA'yı desteklediğini teyit ettik — böylece eğitim saatler değil dakikalar sürecek.
  - **VRAM (4 GB) neden önemli?** Yapay zekâ modeli ve fotoğraflar eğitim sırasında ekran kartının kendi belleğine (VRAM) yüklenir. 4 GB VRAM'imiz olduğunu bilmek, sonraki adımlarda görüntü boyutunu ve paket sayısını (`batch_size`) belleği taşırmayacak şekilde doğru seçmemizi sağlar.
  - **Python sürüm uyumu neden kontrol edilir?** Derin öğrenme kütüphaneleri (PyTorch, Anomalib) bazen en yeni Python sürümlerini desteklemeyebilir. Kuruluma başlamadan `anomalib`'in Python 3.13 desteklediğini kontrol ederek ileride sürpriz kurulum hataları yaşamaktan kurtulduk.

### - [x] Adım 1.2: Proje Klasör Yapısı, Sanal Ortam (`venv`) ve PyTorch (GPU) Kurulumu
- **Ne Yapılacak?**
  `backend/` alt klasörlerini oluşturacağız, projeye özel Python sanal ortamı (`venv`) açacağız ve GPU destekli PyTorch kurup ekran kartımızın Python tarafından göründüğünü doğrulayacağız.
- **Ne Yaptık?**
  - `backend/` altında düzenli proje klasörlerimizi açtık: `data/mvtec`, `data/yolo_dataset`, `data/videos`, `ml`, `weights`, `outputs`, `app`.
  - `backend/venv` içinde bu projeye özel yalıtılmış Python sanal ortamını oluşturduk ve `pip`'i güncelledik (`26.3.1`).
  - GTX 1650 kartımızla tam uyumlu **CUDA 12.6** destekli `torch 2.14.1+cu126` ve `torchvision 0.29.1+cu126` kurduk.
  - Küçük bir GPU doğrulama testi çalıştırdık: `CUDA available: True`, `GPU: NVIDIA GeForce GTX 1650` ve `512x512` matris çarpımının ekran kartında sorunsuz çalıştığını (`GPU matmul OK`) doğruladık.
- **Neden Yaptık? / Ne Öğrendik?**
  - **Sanal Ortam (`venv`) nedir?** Bilgisayardaki her Python projesinin kendi özel kutusu gibidir. Bir projede kurduğumuz kütüphane sürümleri başka projeleri bozmaz; projeyi silmek veya taşımak istediğinde her şey düzenli kalır.
  - **PyTorch ve Torchvision nedir?** **PyTorch**, derin öğrenme modellerinin motorudur (sinir ağlarını kurup GPU üzerinde çalıştırır). Hem **Anomalib (PatchCore)** hem **YOLO** arka planda PyTorch kullanır. **Torchvision** ise görüntüler üzerinde boyutlandırma, kırpma, renk/normalizasyon gibi işlemleri yapmamızı sağlayan görüntü ek paketidir.
  - **Neden düz `pip install torch` demedik de `--index-url .../cu126` verdik?** Varsayılan kurulum Windows'ta çoğu zaman sadece işlemci (CPU) sürümünü kurar. Özellikle `cu126` adresini vererek ekran kartının CUDA çekirdeklerini kullanabilen GPU sürümünü kurduk ve küçük bir **tensör** (çok boyutlu sayı dizisi) çarpımıyla GPU'nun gerçekten hesaplama yaptığını test ettik.

### - [x] Adım 1.3: Derin Öğrenme ve API Kütüphanelerinin Kurulumu
- **Ne Yapılacak?**
  `anomalib`, `ultralytics` (YOLO), `opencv-python`, `fastapi`, `uvicorn` ve yardımcı kütüphaneleri kurup `requirements.txt` dosyasına kaydedeceğiz.
- **Ne Yaptık?**
  - Sanal ortamımıza projenin tüm temel kütüphanelerini kurduk ve sürümlerini doğruladık:
    - `anomalib 2.9.1` (PatchCore kusur tespit kütüphanesi)
    - `ultralytics 8.4.264` (YOLO nesne tespit kütüphanesi)
    - `opencv-python 5.1.0` (video & görüntü işleme)
    - `fastapi 0.169.1` & `uvicorn 0.58.0` (web API servisi)
    - `timm`, `scikit-learn`, `matplotlib`, `python-multipart` (model omurgası, metrikler, grafikler ve dosya yükleme)
  - Kurulum sonrasında GPU PyTorch'umuzun (`torch 2.14.1+cu126`, `CUDA: True`) bozulmadığını doğruladık.
  - Tüm ana paket sürümlerini [backend/requirements.txt](backend/requirements.txt) dosyasına kaydettik.
- **Neden Yaptık? / Ne Öğrendik?**
  - **Her kütüphane ne rol üstleniyor?**
    - `timm` (*PyTorch Image Models*): PatchCore'un görüntüleri anlamak için kullandığı, milyonlarca fotoğrafla önceden eğitilmiş (pretrained) görme ağlarını (örn. ResNet, WideResNet) sağlar.
    - `lightning`: Anomalib'in arka planda eğitim döngüsünü (GPU'ya taşıma, ilerleme çubuğu, model kaydetme) otomatik yönetmesini sağlar.
    - `python-multipart`: FastAPI'nin Angular'dan gelen fotoğraf yükleme (`multipart/form-data`) isteklerini okuyabilmesi için gerekir.
  - **`requirements.txt` neden önemli?** Projeyi yarın başka bir bilgisayara taşıdığında veya GitHub'a koyduğunda, herkesin tek komutla (`pip install -r requirements.txt`) aynı çalışan sürümleri kurabilmesini sağlar.
  - **Kritik kontrol:** Yeni paketler kurulduktan sonra `CUDA: True` kontrolünü tekrar yapmak iyi bir alışkanlıktır; çünkü bazı paketler farkında olmadan GPU PyTorch'un üstüne CPU sürümünü kurabilir. Bizde tertemiz kaldı!

---

## Faz 2: Veri Setini Tanıma (MVTec AD — Bottle)

### - [x] Adım 2.1: MVTec `bottle` Veri Setini İndirme ve Klasör Yapısını İnceleme
- **Ne Yapılacak?**
  MVTec AD veri setinin `bottle` (şişe) kategorisini `backend/data/mvtec/` klasörüne indireceğiz. `train/good`, `test/good`, `test/broken_large`, `test/broken_small`, `test/contamination` ve `ground_truth` klasörlerini inceleyeceğiz.
- **Ne Yaptık?**
  - [backend/ml/00_download_data.py](backend/ml/00_download_data.py) scriptini yazdık ve çalıştırdık.
  - Tüm 5 GB'lık MVTec arşivini indirmek yerine, resmi MVTec sunucusundan yalnızca `bottle.tar.xz` (~149 MB) arşivini indirip `backend/data/mvtec/bottle/` içine açtık.
  - İndirilen veri setinin yapısını inceledik:
    - **`train/good`:** 209 adet sağlam şişe (`900x900`, renkli `RGB`).
    - **`test/`:** Toplam 83 görüntü — `good` (20), `broken_large` / büyük kırık (20), `broken_small` / küçük kırık (22), `contamination` / kirlilik-leke (21).
    - **`ground_truth/`:** Kusurlu 63 şişenin her biri için kusurun tam piksel yerini gösteren 63 adet siyah-beyaz maske (`900x900`, `L` modu).
  - Anomalib'in `MVTecAD` sınıfının bu klasörü otomatik tanıdığını doğruladık (`Eğitim: 209 | Test: 83`).
- **Neden Yaptık? / Ne Öğrendik?**
  - **Neden `train` klasöründe SADECE `good` (sağlam) fotoğraflar var?** Bu, klasik sınıflandırma ile **Anomali Tespiti (Anomaly Detection)** arasındaki en büyük farktır! Fabrikada hangi tür kırık veya lekenin ne zaman çıkacağını önceden bilemeyiz. Bu yüzden modele sadece *"sağlam ürün nasıldır?"* öğretilir (**Tek Sınıflı / Gözetimsiz Anomali Öğrenmesi**). Test zamanında hiç görmediği bir kırık/leke bile gelse *"Bu normale benzemiyor!"* diyerek yakalar.
  - **`ground_truth` (Referans Maske) nedir?** Siyah-beyaz (`L`: tek kanal gri tonlamalı) bir cevap anahtarıdır. Siyah (0) yerler sağlam, beyaz (255) yerler gerçek kusurun bulunduğu piksellerdir. Modeli test ederken yapay zekânın çizdiği kırmızı ısı haritasının gerçekten doğru yere denk gelip gelmediğini bu cevap anahtarıyla ölçeriz.
  - **`RGB` vs `L` modu:** Renkli fotoğraflar 3 kanaldan oluşur (Kırmızı-Yeşil-Mavi = `RGB`), kusur maskesi ise sadece *"kusur var/yok"* dediği için tek kanallıdır (`L`).

### - [x] Adım 2.2: Veri Setini Görselleştirme ve Analiz (`01_explore_data.py`)
- **Ne Yapılacak?**
  Sağlam ve kusurlu şişelerin sayısını, çözünürlüğünü ve örnek fotoğraflarla kusur maskelerini (ground truth) tek bir karşılaştırma görselinde birleştiren script yazacağız.
- **Ne Yaptık?**
  - [backend/ml/01_explore_data.py](backend/ml/01_explore_data.py) scriptini yazdık ve çalıştırdık.
  - 209 sağlam eğitim görüntüsünün tüm piksel istatistiklerini hesapladık:
    - Tüm fotoğraflar standart **`900x900`** boyutunda (bozuk/farklı boyutlu görsel yok).
    - RGB Ortalama (`0-1` aralığında): `R=0.536, G=0.533, B=0.549` | Standart Sapma: `R=0.367, G=0.367, B=0.350`.
  - `backend/outputs/` klasörüne iki adet eğitici görsel ürettik:
    1. `01_dataset_distribution.png`: Eğitim (`209` sadece sağlam) ve test (`20` sağlam + `63` kusurlu) dağılım grafiği.
    2. `01_dataset_samples.png`: Sağlam, Büyük Kırık, Küçük Kırık ve Kirlilik/Leke örneklerinin **Orijinal Fotoğraf + Ground Truth Maske + Kırmızı Kusur Bindirmesi** şeklinde 3x4 karşılaştırması.
- **Neden Yaptık? / Ne Öğrendik?**
  - **EDA (*Exploratory Data Analysis* — Keşifsel Veri Analizi) neden şarttır?** Derin öğrenmede "çöp girerse çöp çıkar" (*garbage in, garbage out*) kuralı vardır. Model eğitmeden önce veriye gözümüzle bakarak tüm fotoğrafların aynı boyutta (`900x900`), aynı açıda (tam tepeden) ve temiz etiketlenmiş olduğunu doğruladık.
  - **Piksel Normalizasyonu (`0-255` → `0-1`) nedir?** Bilgisayar bir fotoğrafı 0 (siyah) ile 255 (beyaz) arasında sayılar tablosu olarak görür. Derin öğrenme modelleri küçük sayılarla (`0-1` arası veya ortalama 0 civarı) çok daha kararlı çalışır; bu yüzden pikselleri `255.0`'a bölerek ölçekleriz.
  - **Kusur Alanı Oranı (%):** Küçük kırıkların veya lekelerin tüm fotoğrafın sadece **%1-5'lik** çok ufak bir kısmını kapladığını gördük. Bu yüzden sonraki adımda görseli çok aşırı küçültmememiz (`256x256` uygun denge) ve piksel düzeyinde hassas çalışan **PatchCore** kullanmamız çok kritik!

---

## Faz 3: Aşama 1 — Kusur Tespit Modeli Eğitimi (Anomalib / PatchCore)

### - [x] Adım 3.1: PatchCore Modelini Eğitme (`02_train_patchcore.py`)
- **Ne Yapılacak?**
  Anomalib kütüphanesiyle PatchCore modelini sadece **sağlam** şişeler üzerinde GTX 1650 GPU ile eğiteceğiz ve eğitilmiş modeli `backend/weights/` altına kaydedeceğiz.
- **Ne Yaptık?**
  - [backend/ml/02_train_patchcore.py](backend/ml/02_train_patchcore.py) eğitim scriptini yazıp **NVIDIA GTX 1650 GPU** üzerinde çalıştırdık.
  - Milyonlarca görselle önceden eğitilmiş `wide_resnet50_2` omurgasını (backbone) kullanarak 209 sağlam şişeyi `256x256` boyutunda işledik (`batch_size=8`).
  - Eğitim **~2.4 dakikada** tamamlandı ve model **`[21401, 1536]`** boyutunda bir **Sağlam Hafıza Bankası (Memory Bank)** oluşturdu.
  - Eğitilmiş modeli bağımsız PyTorch formatında `backend/weights/patchcore_bottle.pt` (`220.53 MB`) ve özet bilgilerini `backend/weights/patchcore_info.json` olarak kaydettik.
  - Hızlı ilk duman testinde (smoke test):
    - Eğitimde hiç görmediği **sağlam şişe** → Kusur skoru: **`0.3386`** → **SAĞLAM** ✅
    - Eğitimde hiç görmediği **kırık şişe** → Kusur skoru: **`1.0000`** → **KUSURLU** ✅
- **Neden Yaptık? / Ne Öğrendik?**
  - **PatchCore neden sadece `1 epoch` (tek tur) sürdü?** Klasik derin öğrenmede ağın ağırlıklarını yüzlerce tur (epoch) güncelleyerek eğitirsin. **PatchCore** ise ağırlık güncellemek yerine, hazır görme ağıyla (`wide_resnet50_2`) sağlam şişeleri küçük yamalara (*patch*) bölüp sayısal parmak izlerini çıkarır.
  - **Hafıza Bankası `[21401, 1536]` ne demek?** 209 sağlam şişedeki yüz binlerce küçük yamanın en temsili **%10'u** (`coreset_sampling_ratio=0.1`) seçilerek **21.401 adet** sağlam yama parmak izi saklandı; her bir yama **1.536 sayıdan** oluşan bir vektörle tarif ediliyor! Yeni bir şişe geldiğinde yamaları bu 21.401 örnekle kıyaslanır; ne kadar uzaksa kusur skoru `1.0`'a o kadar yaklaşır.
  - **Export (`.pt`) neden önemli?** Modeli dışa aktararak (`.pt`) sonraki adımlarda veri seti veya eğitim ortamı olmadan, FastAPI ve canlı videoda saniyeler içinde yükleyip doğrudan tahmin (`inference`) yapabilir hale getirdik.

### - [x] Adım 3.2: Modeli Test Etme ve Kusur Isı Haritası Üretme (`03_test_patchcore.py`)
- **Ne Yapılacak?**
  Modeli eğitimde hiç görmediği sağlam ve kırık/kirli test şişeleri üzerinde çalıştıracağız. AUROC / F1 skorlarını, eşik değerini (threshold) inceleyecek ve kusurlu bölgeleri gösteren ısı haritaları (heatmap) üreteceğiz.
- **Ne Yaptık?**
  - [backend/ml/03_test_patchcore.py](backend/ml/03_test_patchcore.py) değerlendirme scriptini yazıp 83 test şişesinin tamamında GTX 1650 GPU ile çalıştırdık.
  - Elde edilen sonuçlar (eğitimde hiç görülmemiş 83 şişede):
    - **Image AUROC:** **`%100.00`** | **Pixel AUROC:** **`%98.39`**
    - **Accuracy / Precision / Recall / F1:** **`%100.00`** (`20/20` doğru sağlam, `63/63` doğru kusurlu — **0 yanlış alarm, 0 kaçırılan kusur!**)
    - **Hız:** Şişe başına ortalama **`87.9 ms`** (saniyede ~11.4 şişe analiz hızı — gerçek zamanlı üretim bandı için fazlasıyla hızlı!)
    - **Skor ayrımı:** En yüksek sağlam skor `0.390`, en düşük kusurlu skor `0.507` (eşik çizgisi `0.50` iki grubu tertemiz ayırdı).
  - Görsel raporları `backend/outputs/` klasörüne kaydettik:
    - `03_patchcore_heatmaps.png` (Orijinal / Gerçek Maske / Isı Haritası / Dashboard Bindirmesi)
    - `03_patchcore_metrics.png` (Skor Dağılımı + Karışıklık Matrisi)
    - `03_patchcore_eval.json` (tüm sayısal metrikler)
- **Neden Yaptık? / Ne Öğrendik?**
  - **AUROC nedir?** Modelin sağlam ile kusurluyu ayırma becerisini %0-%100 arasında ölçer. **Image AUROC (%100)** *"Şişe sağlam mı kusurlu mu?"* sorusundaki başarımızı, **Pixel AUROC (%98.39)** ise *"Kusurun tam yerini doğru piksellerde mi boyadı?"* sorusundaki başarımızı gösterir.
  - **Karışıklık Matrisi (Confusion Matrix) & Fabrika Gerçeği:**
    - **FP (Yanlış Alarm):** Sağlam şişeye kusurlu demek (gereksiz fire maliyeti).
    - **FN (Kaçırılan Kusur):** Kırık şişeye sağlam demek (müşteriye bozuk ürün gitmesi — fabrikada en tehlikelisi!).
    - Bizim modelimizde ikisi de **`0`** çıktı!
  - **Eşik Değeri (Threshold = 0.50):** Model her şişeye 0 ile 1 arasında bir kusur olasılık skoru verir. Eşiği aşağı çekersen (örn. `0.40`) model daha hassas/titiz olur; yukarı çekersen daha toleranslı olur. Dashboard'umuzda operatörün bu eşiği canlı ayarlayabilmesini sağlayacağız!

---

## Faz 4: Aşama 2 — Üretim Bandı Simülasyonu ve Ürün Tespiti (OpenCV + YOLO)

### - [x] Adım 4.1: Üretim Bandı Videosu ve YOLO Eğitim Verisi Üretimi (`04_generate_conveyor.py`)
- **Ne Yapılacak?**
  1) MVTec test şişelerinden hareketli, gerçekçi bir üretim bandı videosu (`conveyor_demo.mp4`) üreteceğiz.
  2) YOLO'nun tepeden şişe tespitini öğrenmesi için otomatik etiketli (bounding box) sentetik eğitim görüntüleri hazırlayacağız.
- **Ne Yaptık?**
  - [backend/ml/04_generate_conveyor.py](backend/ml/04_generate_conveyor.py) scriptini yazıp çalıştırdık.
  - **1) Üretim Bandı Videosu:** Modelin eğitimde *hiç görmediği* 24 test şişesinden (12 sağlam + 4 büyük kırık + 4 küçük kırık + 4 kirlilik) oluşan **`1280x720` @ 30 FPS**, **63.2 saniyelik** (`1895` kare, `11.37 MB`) hareketli konveyör bandı videosu ürettik (`backend/data/videos/conveyor_demo.mp4`) ve gerçek etiket sırasını `conveyor_demo_manifest.json` olarak kaydettik.
  - **2) Sentetik YOLO Eğitim Verisi:** Sadece `train/good` şişelerini kullanarak **160 eğitim + 40 doğrulama** görüntüsü (`640x360`), otomatik piksel hassasiyetinde YOLO etiket dosyaları (`.txt`) ve `dataset.yaml` yapılandırmasını oluşturduk (`backend/data/yolo_dataset/`).
  - Önizleme görselini `backend/outputs/04_conveyor_preview.png` olarak kaydettik.
- **Neden Yaptık? / Ne Öğrendik?**
  - **Veri Sızıntısını (Data Leakage) Önlemek:** YOLO eğitim verisinde *sadece* `train/good` şişelerini, demo videosunda ise *sadece* `test/` şişelerini kullandık. Böylece sistemin gerçek başarısını dürüstçe test edebiliriz.
  - **Negatif Örnekler (Boş Bant):** YOLO eğitim görsellerinin %10'unu **şişesiz (boş bant)** ürettik. Neden? Çünkü sadece şişeli görüntü gösterirsen, model boş bantta bile hayali bir kutu çizmeye çalışabilir (*False Positive*). Boş bant göstermek modele *"Ürün yoksa sessiz kal"* disiplinini öğretir.
  - **YOLO Etiket Formatı (`.txt`):** Her kutu tek bir satırda 5 sayıyla saklanır: `sınıf_id x_merkez y_merkez genişlik yükseklik` — koordinatların hepsi `0` ile `1` arasında normalize edilmiştir. Bu sayede `640x360` üzerinde eğitilen YOLO modeli, `1280x720` HD videoda bile birebir doğru koordinat verir!
  - **Arkadan Aydınlatmalı (Backlit) Beyaz Bant & Domain Uyumu:** Gerçek şişe fabrikalarında cam çatlaklarını net görmek için alttan aydınlatmalı beyaz bant kullanılır. Biz de bu sahneyi kurarak hem gerçekçi bir bant elde ettik hem de PatchCore'un eğitim arka planıyla %100 uyum (sıfır Domain Shift) sağladık.

### - [x] Adım 4.2: Tepeden Şişe Tespiti için YOLO Eğitimi (`05_train_yolo.py`)
- **Ne Yapılacak?**
  Hafif bir YOLO modelini (`yolov8n` / `yolo11n`) oluşturduğumuz sentetik bant verisiyle ince ayar (fine-tuning) yaparak eğiteceğiz ve `backend/weights/bottle_yolo.pt` olarak kaydedeceğiz.
- **Ne Yaptık?**
  - [backend/ml/05_train_yolo.py](backend/ml/05_train_yolo.py) eğitim scriptini yazıp **NVIDIA GTX 1650 GPU** üzerinde **20 epoch** boyunca çalıştırdık (`batch=8`, `imgsz=640`, GTX 1650 kararlılığı için `amp=False`).
  - Eğitim **2.1 dakikada (`130.2 sn`)** bitti ve en iyi ağırlıklar `backend/weights/bottle_yolo.pt` (`5.22 MB`) ile `backend/weights/yolo_info.json` olarak kaydedildi.
  - Doğrulama (val) setindeki sonuçlar (40 görsel, 48 şişe, 5 boş bant):
    - **`mAP@50`:** **`%100.00`** | **`mAP@50-95`:** **`%100.00`**
    - **Precision / Recall:** **`%99.89` / `%100.00`**
    - **Canlı Hız (GPU):** Kare başına **`13.1 ms`** (**~76 FPS** — 30 FPS videodan 2.5 kat daha hızlı!)
  - Hiç görmediği `conveyor_demo.mp4` kareleri üzerindeki tespitleri `backend/outputs/05_yolo_predictions.png` olarak görselleştirdik.
- **Neden Yaptık? / Ne Öğrendik?**
  - **Transfer Learning / Fine-Tuning (İnce Ayar) nedir?** YOLO'yu sıfırdan eğitmek yerine, önceden 80 farklı nesne (araba, insan, şişe...) tanımayı öğrenmiş **`yolo11n.pt`** modelinin göz/kenar/şekil bilgisini devraldık ve sadece son çıkış katmanını `80 sınıf → 1 sınıf (tepeden şişe)` olarak değiştirip 20 tur eğittik. Bu sayede sadece 160 fotoğrafla 2 dakikada %100 başarıya ulaştık!
  - **PatchCore vs. YOLO Eğitim Farkı:** PatchCore ağırlık güncellemez (tek turda hafıza bankası kurar); YOLO ise her epoch'ta 3 farklı hata kaybını (**`box_loss`** = kutu yeri hatası, **`cls_loss`** = sınıf hatası, **`dfl_loss`** = kenar hassasiyeti) geri yayılım (*backpropagation*) ile küçülterek öğrenir.
  - **`mAP@50` ve `mAP@50-95` nedir?** **mAP** (*mean Average Precision*), nesne tespitinde kutunun hem doğru sınıfta hem de gerçek nesnenin tam üstünde (**IoU** — kesişim/birleşim oranı) olup olmadığını ölçer. `mAP@50-95 = %100` demek, YOLO'nun çizdiği kutuların şişelere milimetrik oturduğu anlamına gelir!
  - **GTX 1650 için `amp=False` detayı:** Turing mimarili GTX 16xx kartlarda yarı hassasiyet (`FP16 / AMP`) bazen `NaN` kayıp üretebiliyor; tam hassasiyet (`FP32`) kullanarak sıfır hata ve sadece `~2.2 GB VRAM` ile tertemiz eğittik.

### - [x] Adım 4.3: Birleşik AI Kalite Kontrol Hattı (`pipeline.py`)
- **Ne Yapılacak?**
  OpenCV + YOLO + PatchCore üçlüsünü tek bir sınıfta birleştireceğiz: Video akışından kare okuyacak, YOLO ile şişeyi bulacak, şişe kontrol çizgisinden (trigger zone) geçerken kırpıp PatchCore'a gönderecek ve sonucu + ısı haritasını üretecek.
- **Ne Yaptık?**
  - [backend/ml/pipeline.py](backend/ml/pipeline.py) içinde hem FastAPI'nin doğrudan kullanabileceği `QualityInspectionPipeline` sınıfını hem de uçtan uca video testini yazdık ve çalıştırdık.
  - 24 şişelik (`1895` HD kare) `conveyor_demo.mp4` videosundaki uçtan uca sonuçlar:
    - **Şişe Takibi & Sayımı:** **`24/24`** (sıfır kaçırma, sıfır çift sayım!)
    - **Doğru Karar Oranı:** **`24/24 (%100.00)`** — `good`, `broken_large`, `broken_small` ve `contamination` sınıflarının tamamı hatasız ayrıldı!
    - **Canlı İşlem Hızı (GPU):** Ortalama **`45.3 FPS`** (30 FPS gerçek zamanlı HD videodan daha hızlı! PatchCore tekil kontrol süresi `~65 ms`).
    - Kusurlu şişelerin üzerine PatchCore ısı haritası **hareket halindeyken canlı olarak** bindirildi!
  - Çıktılar: `backend/outputs/06_inspected_demo.mp4` (işaretli HD demo video) ve `backend/outputs/06_pipeline_showcase.png` (vitrin kareleri).
- **Neden Yaptık? / Ne Öğrendik?**
  - **İki Aşamalı Mimari (Cascade Pipeline — YOLO → PatchCore):** YOLO çok hızlıdır (~13 ms) ve tüm karede *"Şişe nerede?"* sorusunu cevaplar. PatchCore daha detaylıdır (~65 ms) ve sadece YOLO'nun bulup kırptığı şişeye bakarak *"Kusur var mı?"* der. Bu iş bölümü sayesinde tüm sistem **45 FPS** canlı çalışabildi!
  - **Nesne Takibi (Centroid Tracking) + Tetikleme Çizgisi (Trigger Zone):** Aynı şişe ekranda 60+ kare boyunca kalır. Merkez koordinatlarını takip ederek her şişeye benzersiz ID (`#1, #2...`) verdik ve sadece kameranın ortasındaki **Kontrol Çizgisinden** geçerken PatchCore'u **tam 1 kez** tetikledik — gerçek fabrikalardaki optik sensör mantığının birebir aynısı!
  - **Kırpma Hizalaması (`crop_bottle_for_patchcore`):** YOLO'nun bulduğu kutuyu metal raylardan arındırıp MVTec'in beyaz arka planlı kare oranına (`1.18x`) oturtarak kırptık. Video sıkıştırmasına rağmen `24/24 (%100)` tutmasının sırrı bu **Domain Hizalaması**dır!
  - **GPU Isınması (Warm-up):** Yapay zekâ modelleri ilk karede CUDA bellek ayırdığı için yavaş başlar; başlangıçta tek bir sahte kareyle `_warmup()` yaparak ilk gerçek şişede bile gecikmesiz çalışma sağladık.

---

## Faz 5: Backend Servisi Geliştirme (FastAPI)

### - [x] Adım 5.1: FastAPI İskeleti, Veritabanı ve Manuel Görüntü Kontrolü
- **Ne Yapılacak?**
  FastAPI uygulamasını, CORS ayarlarını, SQLite kayıt tablosunu (`database.py`) ve tek bir şişe fotoğrafı yükleyip anında kusur analizi yaptıran `POST /api/inspect` uç noktasını geliştireceğiz.
- **Ne Yaptık?**
  - `backend/app/` altında 3 temiz modül oluşturduk:
    - [backend/app/schemas.py](backend/app/schemas.py): Pydantic istek/yanıt veri modelleri (`HealthResponse`, `InspectionRecord`, `StatsResponse`).
    - [backend/app/database.py](backend/app/database.py): SQLite kayıt tablosu (`backend/outputs/ivai.db`) ve orijinal/ısı haritası/bindirme görsellerini `backend/outputs/captures/` altına kaydeden `InspectionStorage` sınıfı.
    - [backend/app/main.py](backend/app/main.py): CORS destekli FastAPI sunucusu ve uç noktaları (`GET /api/health`, `POST /api/inspect`, `GET /api/inspections`, `GET /api/inspections/{id}`, `GET /api/stats`, `DELETE /api/inspections`, statik `/captures/...`).
  - Gerçek HTTP istekleriyle uçtan uca test ettik:
    - Sağlam şişe → `GOOD (0.3174)`, Büyük kırık → `DEFECTIVE (0.9167)`, Kirlilik → `DEFECTIVE (0.7183)` — her biri GPU'da **`~78 ms`** içinde analiz edilip SQLite'a ve `/captures/` altına kaydedildi!
- **Neden Yaptık? / Ne Öğrendik?**
  - **Model Serving (Modeli Servis Etmek) & `lifespan`:** Derin öğrenme modellerini (220 MB PatchCore + YOLO) her HTTP isteğinde yeniden yüklemek saniyeler sürerdi. FastAPI'nin `lifespan` yaşam döngüsüyle modelleri sunucu açılırken **yalnızca 1 kez** GPU belleğine yüklüyoruz; sonrasında her fotoğraf **`~78 ms`** gibi şimşek hızında cevap dönüyor!
  - **GPU Kilidi (`threading.Lock`):** Aynı anda iki istek gelirse ekran kartında bellek çakışması olmaması için tahmin bloğunu güvenli kilitle (`inference_lock`) koruduk.
  - **CORS nedir?** Angular tarayıcıda `localhost:4200` portunda, FastAPI ise `localhost:8000` portunda çalışır. Tarayıcı güvenlik nedeniyle farklı portlar arası iletişimi engeller; `CORSMiddleware` ekleyerek Angular'ın API'mizle sorunsuz konuşmasına izin verdik.
  - **Swagger UI (`/docs`):** FastAPI, yazdığımız Pydantic şemalarından otomatik interaktif test arayüzü üretir — frontend'i yazmadan bile tarayıcıdan fotoğraf yükleyip modelimizi test edebiliriz!

### - [x] Adım 5.2: Canlı Üretim Bandı Akışı ve İstatistik API'leri
- **Ne Yapılacak?**
  Canlı işaretli video akışı (`/api/stream`), bant başlatma/durdurma/hız kontrolü, anlık sonuç bildirimi (WebSocket veya polling) ve özet istatistik/geçmiş kayıt endpoint'lerini (`/api/stats`, `/api/inspections`) ekleyeceğiz.
- **Ne Yaptık?**
  - [backend/app/stream_manager.py](backend/app/stream_manager.py) içinde arka planda çalışan `ConveyorStreamManager` sınıfını yazdık.
  - [backend/app/main.py](backend/app/main.py) ve [backend/app/schemas.py](backend/app/schemas.py) içine canlı akış ve gerçek zamanlı kontrol uç noktalarını ekledik:
    - `GET /api/stream/video` — Tarayıcıda doğrudan `<img>` içinde oynayan canlı **MJPEG** akışı (işaretli kutular + canlı ısı haritası!).
    - `GET /api/stream/status` — Çalışma durumu, canlı FPS, ilerleme %, eşik ve hız.
    - `POST /api/stream/start`, `POST /api/stream/pause`, `POST /api/stream/reset` — Bant kontrolü.
    - `POST /api/stream/config` — Bandı durdurmadan canlı eşik (`threshold`), hız (`0.25x - 2.0x`) ve döngü (`loop`) ayarı.
    - `WS /ws/events` — Şişe sensör çizgisinden geçtiği salisede bağlı Angular istemcilerine yeni kayıt + güncel istatistikleri iten **WebSocket** yayın kanalı!
  - Uçtan uca otomatik testte canlı MJPEG akışı, **`47.7 FPS`** işleme hızı, anlık WebSocket olayları (`#1 DEFECTIVE 0.8756`, `#2 DEFECTIVE 1.0000`), duraklatma ve sıfırlama eksiksiz geçti!
- **Neden Yaptık? / Ne Öğrendik?**
  - **MJPEG (*Motion JPEG*) Akışı nedir?** Sunucu, AI'ın üzerine kutu ve ısı haritası çizdiği her kareyi JPEG'e çevirip `multipart/x-mixed-replace` başlığıyla tarayıcıya kesintisiz yollar. Tarayıcı bunu tek bir `<img>` etiketiyle düşük gecikmeli canlı yayın gibi gösterir!
  - **Neden tek bir Arka Plan İşçisi (Producer-Consumer) kullandık?** 5 kişi aynı anda dashboard'u açsa bile GPU videoyu 5 kez işlemez; arka plan thread'i her kareyi **1 kez** işleyip bellekteki tampona (`_latest_jpeg`) yazar, herkes oradan okur!
  - **WebSocket (`/ws/events`) vs. Polling:** Dashboard'un saniyede bir *"Yeni şişe geldi mi?"* diye sunucuyu darlaması (*polling*) yerine, WebSocket ile açık bir hat tutuyoruz; şişe çizgiden geçtiği an sunucu haberi anında Angular'a itiyor (*push*)!

---

## Faz 6: Kalite Kontrol Paneli (Angular Dashboard)

### - [x] Adım 6.1: Angular Projesini Kurma ve Temel Dashboard İskeleti
- **Ne Yapılacak?**
  `frontend/` altında Angular projesini oluşturup FastAPI servisine bağlanacak API servisini ve modern endüstriyel kontrol paneli yerleşimini (layout) kuracağız.
- **Ne Yaptık?**
  - Angular CLI 22 ile `frontend/` altında modern **standalone + Signals** mimarili Angular projesini kurduk.
  - [frontend/src/app/models/inspection.model.ts](frontend/src/app/models/inspection.model.ts) içinde FastAPI'nin tüm Pydantic şemalarıyla birebir eşleşen TypeScript arayüzlerini tanımladık.
  - [frontend/src/app/services/ivai-api.service.ts](frontend/src/app/services/ivai-api.service.ts) içinde hem tüm REST uç noktalarını (`HttpClient`) hem de otomatik yeniden bağlanan canlı **WebSocket (`/ws/events`)** bağlantısını yöneten servisi yazdık.
  - [frontend/src/styles.scss](frontend/src/styles.scss) ve [frontend/src/app/app.html](frontend/src/app/app.html) / [app.scss](frontend/src/app/app.scss) ile koyu endüstriyel kontrol odası (Dark SCADA) tema iskeletini kurduk: canlı API/WS bağlantı rozetleri, GPU donanım göstergesi, 4'lü KPI şeridi ve 2 sütunlu panel yerleşimi.
  - `npm run build` ile sıfır hata ile derlendiğini doğruladık.
- **Neden Yaptık? / Ne Öğrendik?**
  - **Angular Signals (`signal()`) nedir?** Modern Angular'da ekranı güncelleyen reaktif veri kaplarıdır. WebSocket'ten yeni bir şişe verisi geldiğinde `this.stats.set(...)` dediğimiz an ilgili KPI kartı ekstra kod yazmadan milisaniyeler içinde güncellenir.
  - **Tip Güvenli Sözleşme (Pydantic ↔ TypeScript):** Backend'deki Python şemalarıyla frontend'deki TypeScript `interface`'lerini birebir eşleştirerek *"alan adını yanlış yazdım"* türü çalışma zamanı hatalarını en baştan engelledik.
  - **Otomatik Yeniden Bağlanan WebSocket:** FastAPI sunucusunu yeniden başlattığında Angular 3 saniye sonra WebSocket'e kendiliğinden tekrar bağlanır; kullanıcıya sayfa yeniletmeye gerek kalmaz.

### - [x] Adım 6.2: Canlı Bant İzleme, KPI Kartları ve Manuel Test Alanı
- **Ne Yapılacak?**
  Canlı kamera akışı ekranını, anlık KPI kartlarını (Toplam Şişe, Sağlam, Kusurlu, Hata Oranı %), başlat/durdur/eşik ayarı kontrollerini ve sürükle-bırak fotoğraf test ekranını yapacağız.
- **Ne Yaptık?**
  - İki modüler standalone Angular bileşeni oluşturduk:
    1. [conveyor-monitor.component.ts](frontend/src/app/components/conveyor-monitor/conveyor-monitor.component.ts) — Canlı MJPEG video ekranı, yanıp sönen `CANLI DENETİM` göstergesi, canlı FPS / kare sayacı / ilerleme çubuğu, **Bandı Başlat / Duraklat / Başa Sar / Sıfırla & Temizle** butonları, **`0.5x - 2.0x`** hız seçici, döngü anahtarı, canlı **Kusur Eşiği (Threshold)** sürgüsü (`0.20 - 0.85`) ve kontrol edilen son şişenin anlık skor/ısı haritası bildirim şeridi.
    2. [manual-inspector.component.ts](frontend/src/app/components/manual-inspector/manual-inspector.component.ts) — Sürükle-bırak veya dosya seçerek tekil şişe fotoğrafı yükleme, GPU analiz göstergesi ve sonucu **Bindirme (Kontur) / Isı Haritası / Orijinal** sekmeleriyle anında inceleme paneli.
  - [app.ts](frontend/src/app/app.ts) üzerinden her iki bileşeni WebSocket (`/ws/events`) ile bağladık: banttan geçen veya manuel yüklenen her şişe KPI kartlarını (Toplam, Sağlam, Kusurlu, Hata Oranı, Ort. GPU süresi) **sayfa yenilemeden anında** güncelliyor.
  - `npm run build` sıfır hata ve sıfır uyarı ile geçti!
- **Neden Yaptık? / Ne Öğrendik?**
  - **Bileşen Tabanlı Mimari (Smart vs. Dumb Components):** Tüm kodları tek dosyaya yığmak yerine, ana `App` bileşeni veriyi/API'yi yönetiyor (*Smart*), alt bileşenler (`ConveyorMonitorComponent`, `ManualInspectorComponent`) ise Angular `input()` / `output()` sinyalleriyle temiz ve yeniden kullanılabilir biçimde çalışıyor.
  - **Canlı Eşik Ayarı (Human-in-the-Loop):** Gerçek fabrikalarda kalite mühendisleri üretim hassasiyetine göre karar eşiğini (`threshold`) canlı ayarlar. Sürgüyü `0.25`'e çekip sağlam şişeleri bile nasıl alarm verdiğini, `0.75`'e çekip küçük kusurlara nasıl tolerans gösterdiğini gözünle test edebilirsin!

### - [x] Adım 6.3: Kalite Kontrol Geçmişi, Isı Haritası İnceleme ve Grafikler
- **Ne Yapılacak?**
  Geçmiş kontroller tablosunu (filtreleme: Tümü / Sağlam / Kusurlu), satıra tıklayınca orijinal görüntü ile PatchCore ısı haritasını yan yana gösteren inceleme penceresini ve özet grafikleri ekleyeceğiz.
- **Ne Yaptık?**
  - Dashboard'ı tamamlayan 3 yeni standalone Angular bileşeni oluşturup ana ekrana bağladık:
    1. [analytics-panel.component.ts](frontend/src/app/components/analytics-panel/analytics-panel.component.ts) — Harici ağır kütüphane olmadan saf etkileşimli **SVG** ile çizilen **Canlı Kusur Skoru Zaman Çizelgesi** (son 25 şişe + sarı kesikli eşik çizgisi + noktaya tıklayıp detay açma!) ve **Kalite Dağılım Halkası (Donut Chart)**.
    2. [inspection-history.component.ts](frontend/src/app/components/inspection-history/inspection-history.component.ts) — `Tümü / Sağlam / Kusurlu` filtrelemeli canlı kayıt tablosu (küçük önizleme, skor çubuğu, YOLO güveni, GPU süresi) + tek tıkla **CSV Rapor İndirme** ve geçmiş temizleme.
    3. [inspection-detail-modal.component.ts](frontend/src/app/components/inspection-detail-modal/inspection-detail-modal.component.ts) — Herhangi bir satıra veya grafik noktasına tıklanınca açılan **3'lü Yan Yana Karşılaştırma Modalı** (**1. Orijinal Kırpılmış Şişe** | **2. PatchCore Isı Haritası** | **3. Bindirme & Kontur**) + teknik detay kartları (`ESC` ile kapatma).
  - `npm run build` sıfır hata ve sıfır uyarı ile derlendi (toplam ilk yükleme sadece `~58 kB` sıkıştırılmış)!
- **Neden Yaptık? / Ne Öğrendik?**
  - **Açıklanabilir Yapay Zekâ (*Explainable AI — XAI*):** Bir fabrikada yapay zekânın sadece *"KUSURLU"* demesi operatöre yetmez; *"Neden kusurlu dedi?"* sorusunu kanıtlaması gerekir. Orijinal fotoğraf + Isı Haritası + Konturlu Bindirme modalıyla modelin kararını şeffaf ve denetlenebilir hale getirdik.
  - **Türetilmiş Sinyaller (`computed()`):** Filtrelenmiş tablo satırları, donut yüzdeleri ve SVG koordinatlarını `computed()` sinyalleriyle hesapladık; böylece WebSocket'ten yeni bir şişe geldiği an grafikler ve tablo kendini otomatik ve verimli şekilde yeniden çiziyor.
  - **CSV Raporlama:** Endüstriyel kalite kontrol panellerinde vardiya sonu raporunu Excel'e almak temel bir ihtiyaçtır; tarayıcı tarafında `Blob` ile sunucuyu yormadan anında `.csv` çıktısı ürettik.

---

## Faz 7: Uçtan Uca Test ve Tamamlama

### - [x] Adım 7.1: Sistem Testi, Hassasiyet Kalibrasyonu ve `README.md`
- **Ne Yapılacak?**
  Backend ve Frontend'i birlikte çalıştırıp uçtan uca test edeceğiz, eşik değerini (threshold) gözden geçirip projeyi çalıştırma rehberini (`README.md`) yazacağız.
- **Ne Yaptık?**
  - Projenin tüm kurulum, eğitim, mimari, ölçülen GPU metrikleri ve API dokümantasyonunu içeren kapsamlı [README.md](README.md) dosyasını hazırladık.
  - Windows'ta tek tıkla hem FastAPI backend'i hem Angular dashboard'u başlatıp tarayıcıyı açan [start_ivai.bat](start_ivai.bat) dosyasını ve özel IVAI ikonlu `IVAI.lnk` kısayolunu oluşturduk.
  - Ayrıca Faz 6.3 üzerinde kullanıcı deneyimini (UX) zirveye taşıyan ekstra cilaları tamamladık:
    - KPI kartları, Kusur Karar Eşiği (Threshold) ve Ortalama Skor rozetine sade açıklamalı **hover tooltip**'ler,
    - Üst barda tüm arayüzü anlık değiştiren **`TR | EN`** dil seçici,
    - Figma ile sıfırdan tasarlanan (şişe simgesiz, optik AI göz temalı) özel vektör **uygulama logosu (`ivai-icon.svg`)** ve çoklu çözünürlüklü **`favicon.ico` / `favicon.png`**.
  - Son uçtan uca doğrulama testinde eşik kalibrasyonu (`0.50`: sağlam max `0.39` vs kusurlu min `0.51`), FastAPI canlı akış + WebSocket ve sıfır hatalı Angular production build doğrulandı ✅
- **Neden Yaptık? / Ne Öğrendik? (Proje Kapanış Özeti)**
  Bu ilk derin öğrenme projende endüstriyel yapay zekânın tüm temel taşlarını bizzat uygulayarak öğrendin:
  1. **Anomali Tespiti (PatchCore):** Yalnızca sağlam verilerle hafıza bankası kurup hiç görülmemiş kusurları `%100 Image AUROC` / `%98.4 Pixel AUROC` ile yakalamak.
  2. **Transfer Learning & Fine-Tuning (YOLO11n):** Hazır modeli 160 sentetik örnekle 2 dakikada tepeden şişe tespitine uyarlamak (`%100 mAP@50-95`, `76 FPS`).
  3. **Domain Shift & Veri Sızıntısı Önleme:** Eğitim ve test verilerini ayırmak, kırpma arka planını hizalamak (`24/24` canlı video başarısı!).
  4. **Üretime Alma (*MLOps / Model Serving*):** İki modeli tek bir gerçek zamanlı GPU hattında birleştirip FastAPI + MJPEG + WebSocket + SQLite + Angular paneliyle gerçek bir ürüne dönüştürmek!
