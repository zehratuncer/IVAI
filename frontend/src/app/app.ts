import { Component, OnDestroy, OnInit, computed, inject, signal } from '@angular/core';
import { Subscription } from 'rxjs';
import { IvaiApiService } from './services/ivai-api.service';
import {
  HealthResponse,
  InspectionRecord,
  StatsResponse,
  StreamStatusResponse,
} from './models/inspection.model';
import { ConveyorMonitorComponent } from './components/conveyor-monitor/conveyor-monitor.component';
import { ManualInspectorComponent } from './components/manual-inspector/manual-inspector.component';

@Component({
  selector: 'app-root',
  imports: [ConveyorMonitorComponent, ManualInspectorComponent],
  templateUrl: './app.html',
  styleUrl: './app.scss',
})
export class App implements OnInit, OnDestroy {
  private readonly api = inject(IvaiApiService);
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
  readonly latestRecord = signal<InspectionRecord | null>(null);
  readonly lastSyncError = signal<string | null>(null);

  readonly activeThreshold = computed(() => this.streamStatus()?.threshold ?? 0.5);

  ngOnInit(): void {
    this.refreshSystemState();
    this.api.connectEvents();

    this.wsSub = this.api.events$.subscribe((ev) => {
      if (ev.stats) this.stats.set(ev.stats);
      if (ev.status) this.streamStatus.set(ev.status);
      if (ev.type === 'inspection' && ev.record) {
        this.latestRecord.set(ev.record);
      }
      if (ev.type === 'cleared') {
        this.latestRecord.set(null);
      }
    });

    // Canlı oynatma sırasında FPS ve ilerleme çubuğunu akıcı güncelle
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
        this.lastSyncError.set(
          'FastAPI sunucusuna (127.0.0.1:8000) ulaşılamıyor. Backend servisini başlattığınızdan emin olun.'
        );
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

    this.api.listInspections(1).subscribe({
      next: (items) => {
        if (items.length > 0) this.latestRecord.set(items[0]);
      },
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
          this.latestRecord.set(null);
          this.api.getStats().subscribe((s) => this.stats.set(s));
        }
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
    this.latestRecord.set(record);
    this.api.getStats().subscribe((s) => this.stats.set(s));
  }
}
