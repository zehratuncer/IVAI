import { Component, HostListener, inject, input, output } from '@angular/core';
import { IvaiApiService } from '../../services/ivai-api.service';
import { I18nService } from '../../services/i18n.service';
import { InspectionRecord } from '../../models/inspection.model';

@Component({
  selector: 'app-inspection-detail-modal',
  imports: [],
  templateUrl: './inspection-detail-modal.component.html',
  styleUrl: './inspection-detail-modal.component.scss',
})
export class InspectionDetailModalComponent {
  readonly api = inject(IvaiApiService);
  readonly i18n = inject(I18nService);

  readonly record = input<InspectionRecord | null>(null);
  readonly closed = output<void>();

  @HostListener('document:keydown.escape')
  onEscape(): void {
    if (this.record()) {
      this.closed.emit();
    }
  }

  formatDateTime(iso: string): string {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleString(this.i18n.t().locale);
  }

  marginText(rec: InspectionRecord): string {
    const diff = rec.anomaly_score - rec.threshold;
    const sign = diff >= 0 ? '+' : '';
    return `${sign}${diff.toFixed(3)}`;
  }
}
