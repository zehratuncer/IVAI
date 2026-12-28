import { Component, inject, input, output, signal } from '@angular/core';
import { IvaiApiService } from '../../services/ivai-api.service';
import { I18nService } from '../../services/i18n.service';
import { InspectionRecord } from '../../models/inspection.model';

type ViewMode = 'overlay' | 'heatmap' | 'original';

@Component({
  selector: 'app-manual-inspector',
  imports: [],
  templateUrl: './manual-inspector.component.html',
  styleUrl: './manual-inspector.component.scss',
})
export class ManualInspectorComponent {
  readonly api = inject(IvaiApiService);
  readonly i18n = inject(I18nService);

  readonly threshold = input<number>(0.5);
  readonly apiOnline = input<boolean>(false);
  readonly inspected = output<InspectionRecord>();

  readonly isDragging = signal(false);
  readonly isAnalyzing = signal(false);
  readonly errorMsg = signal<string | null>(null);
  readonly result = signal<InspectionRecord | null>(null);
  readonly activeView = signal<ViewMode>('overlay');

  onDragOver(event: DragEvent): void {
    event.preventDefault();
    this.isDragging.set(true);
  }

  onDragLeave(event: DragEvent): void {
    event.preventDefault();
    this.isDragging.set(false);
  }

  onDrop(event: DragEvent): void {
    event.preventDefault();
    this.isDragging.set(false);
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      this.analyzeFile(file);
    }
  }

  onFileSelected(event: Event): void {
    const inputEl = event.target as HTMLInputElement;
    const file = inputEl.files?.[0];
    if (file) {
      this.analyzeFile(file);
      inputEl.value = '';
    }
  }

  analyzeFile(file: File): void {
    if (!this.apiOnline()) {
      this.errorMsg.set(this.i18n.t().offlineAnalyzeError);
      return;
    }

    this.errorMsg.set(null);
    this.isAnalyzing.set(true);

    this.api.inspectImage(file, this.threshold()).subscribe({
      next: (record) => {
        this.result.set(record);
        this.activeView.set('overlay');
        this.isAnalyzing.set(false);
        this.inspected.emit(record);
      },
      error: (err) => {
        this.isAnalyzing.set(false);
        this.errorMsg.set(err?.error?.detail ?? this.i18n.t().analyzeError);
      },
    });
  }

  currentImageUrl(rec: InspectionRecord): string {
    switch (this.activeView()) {
      case 'original':
        return this.api.resolveMediaUrl(rec.original_url);
      case 'heatmap':
        return this.api.resolveMediaUrl(rec.heatmap_url);
      default:
        return this.api.resolveMediaUrl(rec.overlay_url);
    }
  }
}
