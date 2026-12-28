import { Component, OnDestroy, OnInit, computed, inject, signal } from '@angular/core';
import { Subscription } from 'rxjs';
import { IvaiApiService } from './services/ivai-api.service';
import { I18nService } from './services/i18n.service';
import {
  HealthResponse,
  InspectionRecord,
  StatsResponse,
  StreamStatusResponse,
} from './models/inspection.model';
import { ConveyorMonitorComponent } from './components/conveyor-monitor/conveyor-monitor.component';
import { ManualInspectorComponent } from './components/manual-inspector/manual-inspector.component';
import { AnalyticsPanelComponent } from './components/analytics-panel/analytics-panel.component';
import { InspectionHistoryComponent } from './components/inspection-history/inspection-history.component';
import { InspectionDetailModalComponent } from './components/inspection-detail-modal/inspection-detail-modal.component';

@Component({
  selector: 'app-root',
  imports: [
    ConveyorMonitorComponent,
    ManualInspectorComponent,
    AnalyticsPanelComponent,
    InspectionHistoryComponent,
    InspectionDetailModalComponent,
  ],
  templateUrl: './app.html',
  styleUrl: './app.scss',
})
export class App implements OnInit, OnDestroy {
  private readonly api = inject(IvaiApiService);
  readonly i18n = inject(I18nService);
  private wsSub: Subscription | null = null;
  private statusTimer: ReturnType<typeof setInterval> | null = null;

  readonly apiOnline = signal(false);
  readonly wsConnected = this.api.wsConnected;
  readonly health = signal<HealthResponse | null>(null);
  readonly stats = signal<StatsResponse>({
    total: 0,
    good: 0,
    defective: 0,
    defect_rate: 0,
    avg_anomaly_score: 0,
    avg_inference_ms: 0,
  });
  readonly streamStatus = signal<StreamStatusResponse | null>(null);
  readonly inspections = signal<InspectionRecord[]>([]);
  readonly selectedRecord = signal<InspectionRecord | null>(null);
  readonly lastSyncError = signal<string | null>(null);

  readonly latestRecord = computed(() => this.inspections()[0] ?? null);
  readonly activeThreshold = computed(() => this.streamStatus()?.threshold ?? 0.5);

  ngOnInit(): void {
    this.refreshSystemState();
    this.api.connectEvents();

    this.wsSub = this.api.events$.subscribe((ev) => {
      if (ev.stats) this.stats.set(ev.stats);
      if (ev.status) this.streamStatus.set(ev.status);
      if (ev.type === 'inspection' && ev.record) {
        const rec = ev.record;
        this.inspections.update((prev) => {
          // Aynı kayıt iki kez eklenmesin (manuel + WS çakışma koruması)
          if (prev.some((item) => item.id === rec.id)) return prev;
          return [rec, ...prev].slice(0, 100);
        });
      }
      if (ev.type === 'cleared') {
        this.inspections.set([]);
        this.selectedRecord.set(null);
      }
    });

    this.statusTimer = setInterval(() => {
      const st = this.streamStatus();
      if (this.apiOnline() && st?.running && !st.paused) {
        this.api.getStreamStatus().subscribe({
          next: (fresh) => this.streamStatus.set(fresh),
          error: () => {},
        });
      }
    }, 1000);
  }

  ngOnDestroy(): void {
    this.wsSub?.unsubscribe();
    if (this.statusTimer) clearInterval(this.statusTimer);
    this.api.disconnectEvents();
  }

  refreshSystemState(): void {
    this.lastSyncError.set(null);
    this.api.getHealth().subscribe({
      next: (h) => {
        this.health.set(h);
        this.apiOnline.set(true);
      },
      error: () => {
        this.apiOnline.set(false);
        this.health.set(null);
        this.lastSyncError.set(this.i18n.t().backendUnreachable);
      },
    });

    this.api.getStats().subscribe({
      next: (s) => this.stats.set(s),
      error: () => {},
    });

    this.api.getStreamStatus().subscribe({
      next: (st) => this.streamStatus.set(st),
      error: () => {},
    });

    this.api.listInspections(100).subscribe({
      next: (items) => this.inspections.set(items),
      error: () => {},
    });
  }

  onStartStream(): void {
    this.api.startStream().subscribe({
      next: (st) => this.streamStatus.set(st),
    });
  }

  onPauseStream(): void {
    this.api.pauseStream().subscribe({
      next: (st) => this.streamStatus.set(st),
    });
  }

  onResetStream(clearHistory: boolean): void {
    this.api.resetStream(clearHistory).subscribe({
      next: (st) => {
        this.streamStatus.set(st);
        if (clearHistory) {
          this.inspections.set([]);
          this.selectedRecord.set(null);
          this.api.getStats().subscribe((s) => this.stats.set(s));
        }
      },
    });
  }

  onClearHistory(): void {
    this.api.clearInspections().subscribe({
      next: () => {
        this.inspections.set([]);
        this.selectedRecord.set(null);
        this.api.getStats().subscribe((s) => this.stats.set(s));
      },
    });
  }

  onThresholdChange(threshold: number): void {
    this.api.updateStreamConfig({ threshold }).subscribe({
      next: (st) => this.streamStatus.set(st),
    });
  }

  onSpeedChange(speed: number): void {
    this.api.updateStreamConfig({ speed }).subscribe({
      next: (st) => this.streamStatus.set(st),
    });
  }

  onLoopToggle(loop: boolean): void {
    this.api.updateStreamConfig({ loop }).subscribe({
      next: (st) => this.streamStatus.set(st),
    });
  }

  onManualInspected(record: InspectionRecord): void {
    this.inspections.update((prev) => {
      if (prev.some((item) => item.id === record.id)) return prev;
      return [record, ...prev].slice(0, 100);
    });
    this.api.getStats().subscribe((s) => this.stats.set(s));
  }
}
