import { Component, computed, inject, input, output } from '@angular/core';
import { I18nService } from '../../services/i18n.service';
import { InspectionRecord, StatsResponse } from '../../models/inspection.model';

interface TimelinePoint {
  record: InspectionRecord;
  x: number;
  y: number;
  barHeight: number;
}

@Component({
  selector: 'app-analytics-panel',
  imports: [],
  templateUrl: './analytics-panel.component.html',
  styleUrl: './analytics-panel.component.scss',
})
export class AnalyticsPanelComponent {
  readonly i18n = inject(I18nService);
  readonly records = input<InspectionRecord[]>([]);
  readonly stats = input<StatsResponse>({
    total: 0,
    good: 0,
    defective: 0,
    defect_rate: 0,
    avg_anomaly_score: 0,
    avg_inference_ms: 0,
  });
  readonly threshold = input<number>(0.5);
  readonly recordSelected = output<InspectionRecord>();

  // SVG zaman çizelgesi boyutları
  readonly chartW = 620;
  readonly chartH = 190;
  readonly padLeft = 38;
  readonly padRight = 14;
  readonly padTop = 16;
  readonly padBottom = 26;

  readonly plotW = this.chartW - this.padLeft - this.padRight;
  readonly plotH = this.chartH - this.padTop - this.padBottom;

  // Son 25 kaydı kronolojik (soldan sağa) sırala
  readonly timelinePoints = computed<TimelinePoint[]>(() => {
    const recent = this.records().slice(0, 25).reverse();
    const count = recent.length;
    if (count === 0) return [];

    const stepX = count > 1 ? this.plotW / (count - 1) : 0;
    return recent.map((rec, i) => {
      const score = Math.max(0, Math.min(1, rec.anomaly_score));
      const x = count === 1 ? this.padLeft + this.plotW / 2 : this.padLeft + i * stepX;
      const y = this.padTop + (1 - score) * this.plotH;
      const barHeight = this.padTop + this.plotH - y;
      return { record: rec, x, y, barHeight };
    });
  });

  readonly polylinePoints = computed(() =>
    this.timelinePoints()
      .map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`)
      .join(' ')
  );

  readonly thresholdY = computed(() => {
    const t = Math.max(0, Math.min(1, this.threshold()));
    return this.padTop + (1 - t) * this.plotH;
  });

  // Donut grafik hesapları (r = 56, çevre = 2 * pi * 56 ≈ 351.86)
  readonly donutRadius = 56;
  readonly donutCircumference = 2 * Math.PI * this.donutRadius;

  readonly goodPercent = computed(() => {
    const s = this.stats();
    if (s.total === 0) return 0;
    return (s.good / s.total) * 100;
  });

  readonly defectPercent = computed(() => {
    const s = this.stats();
    if (s.total === 0) return 0;
    return (s.defective / s.total) * 100;
  });

  readonly goodDash = computed(() => (this.goodPercent() / 100) * this.donutCircumference);
  readonly defectDash = computed(() => (this.defectPercent() / 100) * this.donutCircumference);
}
