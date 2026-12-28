import { Injectable, computed, signal } from '@angular/core';

export type Lang = 'tr' | 'en';

const TRANSLATIONS = {
  tr: {
    brandSub: 'Akıllı Kalite Kontrol Paneli • Şişe Denetim Hattı #01',
    apiConnected: 'API: BAĞLI',
    apiOffline: 'API: KAPALI',
    wsLive: 'WS: CANLI',
    wsWaiting: 'WS: BEKLİYOR',
    refresh: 'Yenile',
    connectionWaiting: 'Bağlantı Bekleniyor:',
    backendUnreachable:
      'FastAPI sunucusuna (127.0.0.1:8000) ulaşılamıyor. Backend servisini başlattığınızdan emin olun.',

    // KPI Kartları
    kpiTotalLabel: 'TOPLAM DENETİM',
    kpiTotalHint: 'Kayıtlı şişe sayısı',
    kpiTotalTooltip:
      'Üretim bandından geçerek veya manuel fotoğraf yüklenerek yapay zekâ tarafından kontrol edilen toplam şişe sayısı.',
    kpiGoodLabel: 'SAĞLAM (GOOD)',
    kpiGoodHint: 'Kalite onaylı ürün',
    kpiGoodTooltip:
      'Kusur skoru belirlenen eşik değerinin altında kalan; kırık, çatlak veya leke tespit edilmeyen kalite onaylı şişeler.',
    kpiDefectLabel: 'KUSURLU (DEFECTIVE)',
    kpiDefectHint: 'Kırık / çatlak / kirlilik',
    kpiDefectTooltip:
      'PatchCore modeli tarafından kırık, çatlak veya yabancı madde/leke tespit edilen ve hattan ayrılması gereken şişeler.',
    kpiRateLabel: 'KUSUR ORANI (FİRE)',
    kpiRateHintPrefix: 'Ort. GPU süresi:',
    kpiRateTooltip:
      'Kontrol edilen şişelerin yüzde kaçının kusurlu çıktığını gösterir (Kusurlu ÷ Toplam). Yapay zekânın hata oranı değil, üretim bandının fire oranıdır.',

    // Canlı Bant Monitörü
    liveMonitorTitle: 'Canlı Üretim Bandı Kamerası',
    badgeLive: 'CANLI DENETİM',
    badgePaused: 'DURAKLATILDI',
    badgeReady: 'HAZIR',
    frameWord: 'Kare',
    offlineCamera: 'Canlı kamera akışı için FastAPI backend sunucusu bekleniyor...',
    btnStart: 'Bandı Başlat',
    btnResume: 'Devam Et',
    btnPause: 'Duraklat',
    btnRewind: 'Başa Sar',
    btnResetClear: 'Sıfırla & Temizle',
    btnResetClearTitle: 'Videoyu başa sarar ve tüm geçmiş kayıtları sıfırlar',
    speedLabel: 'HIZ',
    loopLabel: 'Döngü',
    thresholdLabel: 'KUSUR KARAR EŞİĞİ (THRESHOLD)',
    thresholdHelp: 'Düşük eşik daha hassas/titiz, yüksek eşik daha toleranslı kontrol sağlar',
    thresholdTooltipLead: 'Yapay zekâ her şişeye',
    thresholdTooltipMid1: '(kusursuz) ile',
    thresholdTooltipMid2: '(çok kusurlu) arasında bir skor verir. Skor bu eşik değerine eşit veya büyükse şişe',
    thresholdTooltipMid3: 'sayılır. Sürgüyü sola (0.20) çekersen en ufak lekeye bile alarm verir; sağa (0.85) çekersen yalnızca belirgin kırıkları yakalar. MVTec şişeleri için en dengeli değer 0.50\'dir.',
    tickSensitive: '0.20 (Çok Hassas)',
    tickRecommended: '0.50 (Önerilen)',
    tickTolerant: '0.85 (Toleranslı)',
    sourceBelt: 'BANT',
    sourceManual: 'MANUEL TEST',
    sourceManualShort: 'MANUEL',
    verdictGood: 'SAĞLAM',
    verdictDefective: 'KUSURLU',
    defectScoreLabel: 'Kusur Skoru:',

    // Manuel Fotoğraf Testi
    manualTitle: 'Manuel Fotoğraf Testi',
    thresholdShort: 'Eşik:',
    analyzingTitle: 'GPU Analiz Ediyor...',
    analyzingSub: 'PatchCore kusur haritası hesaplanıyor',
    dropTitle: 'Şişe Fotoğrafı Sürükle veya Seç',
    dropSub: 'PNG / JPG • MVTec test görselleriyle anında dene',
    offlineAnalyzeError: 'Backend bağlantısı kapalı olduğu için analiz yapılamıyor.',
    analyzeError: 'Görüntü analizi sırasında bir hata oluştu.',
    scorePrefix: 'Skor:',
    tabOverlay: 'Bindirme (Kontur)',
    tabHeatmap: 'Isı Haritası',
    tabOriginal: 'Orijinal',
    manualHintLabel: 'İpucu:',
    manualHintSuffix:
      'altındaki good, broken_large, broken_small veya contamination fotoğraflarından herhangi birini buraya sürükleyip 80 ms içinde ısı haritasını görebilirsin!',

    // Analitik Grafikler
    timelineTitle: 'Canlı Kusur Skoru Akışı (Son 25 Şişe)',
    timelineSub: 'Herhangi bir noktaya tıklayıp ısı haritasını inceleyebilirsin',
    legendGood: 'Sağlam',
    legendDefect: 'Kusurlu',
    legendThreshold: 'Eşik',
    axisOldest: '← Eski',
    axisNewest: 'En Yeni →',
    emptyChart:
      'Henüz analiz kaydı yok. Bandı başlattığında veya fotoğraf yüklediğinde canlı skor grafiği burada oluşacak.',
    donutTitle: 'Kalite Dağılım Özeti',
    avgScoreLabel: 'Ort. Skor:',
    avgScoreTooltip:
      'Kontrol edilen tüm şişelerin PatchCore anomali skorlarının ortalamasıdır (0.00 = tamamen kusursuz, 1.00 = belirgin kusur). Bu değer yükseldikçe banttaki ürünlerin genel kusur şiddetinin arttığı anlaşılır.',
    donutTotal: 'TOPLAM',
    avgGpuTime: 'Ort. GPU Süresi',

    // Geçmiş Tablosu
    historyTitle: 'Kalite Kontrol Geçmişi',
    historySub: 'Detaylı orijinal + ısı haritası karşılaştırması için herhangi bir satıra tıkla',
    filterAll: 'Tümü',
    filterGood: 'Sağlam',
    filterDefect: 'Kusurlu',
    btnCsv: 'CSV Rapor',
    btnClear: 'Temizle',
    colPreview: 'Önizleme',
    colRecord: 'Kayıt / Kaynak',
    colVerdict: 'Karar',
    colScore: 'Kusur Skoru (Eşik)',
    colYolo: 'YOLO Güven',
    colGpuTime: 'GPU Süre',
    colTime: 'Saat',
    colDetail: 'Detay',
    btnInspect: 'İncele',
    emptyHistory: 'Henüz kayıtlı kalite kontrol sonucu yok. Canlı bandı başlat veya sağdan fotoğraf yükle.',
    emptyFiltered: 'Seçili filtreye uygun kayıt bulunamadı.',
    csvPrefix: 'ivai_kalite_raporu',

    // Detay Modalı
    modalGoodBadge: '✓ SAĞLAM ÜRÜN',
    modalDefectBadge: '⚠ KUSURLU ÜRÜN',
    modalRecord: 'Kayıt',
    modalConveyorSource: 'Üretim Bandı',
    modalManualSource: 'Manuel Fotoğraf Testi',
    modalCap1: '1. Orijinal Kırpılmış Şişe',
    modalCap2: '2. PatchCore Isı Haritası (Heatmap)',
    modalCap3: '3. Kusur Bindirme & Kontur',
    modalMetaScore: 'Kusur Skoru',
    modalMetaThreshold: 'Karar Eşiği (Margin)',
    modalMetaYolo: 'YOLO Tespit Güveni',
    modalMetaGpu: 'GPU Analiz Süresi',
    modalMetaDate: 'Tarih / Saat',
    modalLegendPrefix: 'Isı Haritası Renk Skalası:',
    modalLegendBlue: 'Mavi',
    modalLegendBlueDesc: '= Normal Doku •',
    modalLegendRed: 'Sarı / Kırmızı',
    modalLegendRedDesc: '= Anomali (Kırık, Çatlak veya Leke)',
    modalClose: 'Kapat (ESC)',
    locale: 'tr-TR',
  },
  en: {
    brandSub: 'Smart Quality Control Dashboard • Bottle Inspection Line #01',
    apiConnected: 'API: ONLINE',
    apiOffline: 'API: OFFLINE',
    wsLive: 'WS: LIVE',
    wsWaiting: 'WS: WAITING',
    refresh: 'Refresh',
    connectionWaiting: 'Waiting for Connection:',
    backendUnreachable:
      'Cannot reach FastAPI server (127.0.0.1:8000). Make sure the backend service is running.',

    // KPI Cards
    kpiTotalLabel: 'TOTAL INSPECTED',
    kpiTotalHint: 'Logged bottle count',
    kpiTotalTooltip:
      'Total number of bottles inspected by the AI models, either live on the conveyor belt or via manual image upload.',
    kpiGoodLabel: 'GOOD (PASS)',
    kpiGoodHint: 'Quality approved units',
    kpiGoodTooltip:
      'Quality-approved bottles whose anomaly score stayed below the decision threshold with no cracks, chips, or contamination detected.',
    kpiDefectLabel: 'DEFECTIVE (FAIL)',
    kpiDefectHint: 'Cracks / chips / debris',
    kpiDefectTooltip:
      'Bottles flagged by PatchCore for breakage, cracks, or foreign contamination that should be rejected from the production line.',
    kpiRateLabel: 'DEFECT RATE (SCRAP)',
    kpiRateHintPrefix: 'Avg GPU time:',
    kpiRateTooltip:
      'Percentage of inspected bottles found defective (Defective ÷ Total). This measures the production line scrap rate, not AI model error.',

    // Live Monitor
    liveMonitorTitle: 'Live Conveyor Belt Camera',
    badgeLive: 'LIVE INSPECTION',
    badgePaused: 'PAUSED',
    badgeReady: 'READY',
    frameWord: 'Frame',
    offlineCamera: 'Waiting for FastAPI backend server to start live camera stream...',
    btnStart: 'Start Belt',
    btnResume: 'Resume',
    btnPause: 'Pause',
    btnRewind: 'Rewind',
    btnResetClear: 'Reset & Clear',
    btnResetClearTitle: 'Rewinds the video and clears all stored inspection history',
    speedLabel: 'SPEED',
    loopLabel: 'Loop',
    thresholdLabel: 'DEFECT DECISION THRESHOLD',
    thresholdHelp: 'Lower threshold is stricter/more sensitive; higher threshold is more tolerant',
    thresholdTooltipLead: 'The AI assigns each bottle a score from',
    thresholdTooltipMid1: '(flawless) to',
    thresholdTooltipMid2: '(severe defect). If the score meets or exceeds this threshold, the bottle is flagged',
    thresholdTooltipMid3: '. Drag left (0.20) to catch the tiniest marks; drag right (0.85) to flag only major breaks. Recommended for MVTec bottles: 0.50.',
    tickSensitive: '0.20 (Very Strict)',
    tickRecommended: '0.50 (Recommended)',
    tickTolerant: '0.85 (Tolerant)',
    sourceBelt: 'BELT',
    sourceManual: 'MANUAL TEST',
    sourceManualShort: 'MANUAL',
    verdictGood: 'GOOD',
    verdictDefective: 'DEFECTIVE',
    defectScoreLabel: 'Anomaly Score:',

    // Manual Photo Inspector
    manualTitle: 'Manual Image Inspection',
    thresholdShort: 'Threshold:',
    analyzingTitle: 'GPU Analyzing...',
    analyzingSub: 'Computing PatchCore anomaly heatmap',
    dropTitle: 'Drag & Drop or Browse Bottle Image',
    dropSub: 'PNG / JPG • Test instantly with MVTec sample images',
    offlineAnalyzeError: 'Cannot run analysis while backend connection is offline.',
    analyzeError: 'An error occurred during image inspection.',
    scorePrefix: 'Score:',
    tabOverlay: 'Overlay (Contour)',
    tabHeatmap: 'Heatmap',
    tabOriginal: 'Original',
    manualHintLabel: 'Tip:',
    manualHintSuffix:
      'Drop any good, broken_large, broken_small, or contamination image from that folder here to see its GPU heatmap in ~80 ms!',

    // Analytics Charts
    timelineTitle: 'Live Anomaly Score Stream (Last 25 Bottles)',
    timelineSub: 'Click any data point to inspect its detailed heatmap',
    legendGood: 'Good',
    legendDefect: 'Defective',
    legendThreshold: 'Threshold',
    axisOldest: '← Older',
    axisNewest: 'Newest →',
    emptyChart:
      'No inspection data yet. Start the conveyor belt or upload an image to populate the live score chart.',
    donutTitle: 'Quality Distribution Summary',
    avgScoreLabel: 'Avg Score:',
    avgScoreTooltip:
      'Average PatchCore anomaly score across all inspected bottles (0.00 = flawless, 1.00 = severe defect). A higher value indicates higher overall defect severity on the line.',
    donutTotal: 'TOTAL',
    avgGpuTime: 'Avg GPU Latency',

    // History Table
    historyTitle: 'Quality Inspection History',
    historySub: 'Click any row to open side-by-side original & heatmap comparison',
    filterAll: 'All',
    filterGood: 'Good',
    filterDefect: 'Defective',
    btnCsv: 'Export CSV',
    btnClear: 'Clear',
    colPreview: 'Preview',
    colRecord: 'Record / Source',
    colVerdict: 'Verdict',
    colScore: 'Anomaly Score (Thr.)',
    colYolo: 'YOLO Conf.',
    colGpuTime: 'GPU Time',
    colTime: 'Time',
    colDetail: 'Detail',
    btnInspect: 'Inspect',
    emptyHistory: 'No recorded inspections yet. Start the conveyor belt or upload a test photo.',
    emptyFiltered: 'No records match the selected filter.',
    csvPrefix: 'ivai_quality_report',

    // Detail Modal
    modalGoodBadge: '✓ GOOD PRODUCT',
    modalDefectBadge: '⚠ DEFECTIVE PRODUCT',
    modalRecord: 'Record',
    modalConveyorSource: 'Conveyor Belt',
    modalManualSource: 'Manual Image Test',
    modalCap1: '1. Original Cropped Bottle',
    modalCap2: '2. PatchCore Anomaly Heatmap',
    modalCap3: '3. Defect Overlay & Contour',
    modalMetaScore: 'Anomaly Score',
    modalMetaThreshold: 'Threshold (Margin)',
    modalMetaYolo: 'YOLO Confidence',
    modalMetaGpu: 'GPU Inference Time',
    modalMetaDate: 'Timestamp',
    modalLegendPrefix: 'Heatmap Color Scale:',
    modalLegendBlue: 'Blue',
    modalLegendBlueDesc: '= Normal Surface •',
    modalLegendRed: 'Yellow / Red',
    modalLegendRedDesc: '= Anomaly (Break, Crack, or Contamination)',
    modalClose: 'Close (ESC)',
    locale: 'en-US',
  },
} as const;

export type TranslationDict = (typeof TRANSLATIONS)[Lang];

@Injectable({ providedIn: 'root' })
export class I18nService {
  readonly lang = signal<Lang>(this.loadInitialLang());
  readonly t = computed<TranslationDict>(() => TRANSLATIONS[this.lang()]);

  setLang(next: Lang): void {
    this.lang.set(next);
    try {
      localStorage.setItem('ivai_lang', next);
      document.documentElement.lang = next;
    } catch {
      // Depolama kısıtlı ortamlarda yoksay
    }
  }

  toggle(): void {
    this.setLang(this.lang() === 'tr' ? 'en' : 'tr');
  }

  private loadInitialLang(): Lang {
    try {
      const saved = localStorage.getItem('ivai_lang');
      if (saved === 'tr' || saved === 'en') return saved;
    } catch {
      // Yoksay
    }
    return 'tr';
  }
}
