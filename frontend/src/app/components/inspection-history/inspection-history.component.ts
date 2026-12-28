import { Component, computed, inject, input, output, signal } from '@angular/core';
import { IvaiApiService } from '../../services/ivai-api.service';
import { I18nService } from '../../services/i18n.service';
import { InspectionRecord } from '../../models/inspection.model';

type FilterMode = 'ALL' | 'GOOD' | 'DEFECTIVE';

@Component({
  selector: 'app-inspection-history',
  imports: [],
  templateUrl: './inspection-history.component.html',
  styleUrl: './inspection-history.component.scss',
})
export class InspectionHistoryComponent {
  readonly api = inject(IvaiApiService);
  readonly i18n = inject(I18nService);

  readonly records = input<InspectionRecord[]>([]);
  readonly recordSelected = output<InspectionRecord>();
  readonly clearRequested = output<void>();

  readonly activeFilter = signal<FilterMode>('ALL');

  readonly goodCount = computed(() => this.records().filter((r) => !r.is_defective).length);
  readonly defectCount = computed(() => this.records().filter((r) => r.is_defective).length);

  readonly filteredRecords = computed(() => {
    const mode = this.activeFilter();
    const list = this.records();
    if (mode === 'GOOD') return list.filter((r) => !r.is_defective);
    if (mode === 'DEFECTIVE') return list.filter((r) => r.is_defective);
    return list;
  });

  formatTime(iso: string): string {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleTimeString(this.i18n.t().locale, {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  }

  exportCsv(): void {
    const rows = this.filteredRecords();
    if (rows.length === 0) return;

    const header = [
      'id',
      'created_at',
      'source',
      'track_id',
      'status',
      'anomaly_score',
      'threshold',
      'yolo_confidence',
      'inference_ms',
    ].join(',');

    const lines = rows.map((r) =>
      [
        r.id,
        r.created_at,
        r.source,
        r.track_id,
        r.status,
        r.anomaly_score,
        r.threshold,
        r.yolo_confidence,
        r.inference_ms,
      ].join(',')
    );

    const blob = new Blob([header + '\n' + lines.join('\n')], {
      type: 'text/csv;charset=utf-8;',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${this.i18n.t().csvPrefix}_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }
}
