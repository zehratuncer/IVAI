import { Component, OnDestroy, OnInit, inject, signal } from '@angular/core';
import { Subscription } from 'rxjs';
import { IvaiApiService } from './services/ivai-api.service';
import {
  HealthResponse,
  StatsResponse,
  StreamStatusResponse,
} from './models/inspection.model';

@Component({
  selector: 'app-root',
  imports: [],
  templateUrl: './app.html',
  styleUrl: './app.scss',
})
export class App implements OnInit, OnDestroy {
  private readonly api = inject(IvaiApiService);
  private wsSub: Subscription | null = null;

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
  readonly lastSyncError = signal<string | null>(null);

  ngOnInit(): void {
    this.refreshSystemState();
    this.api.connectEvents();
    this.wsSub = this.api.events$.subscribe((ev) => {
      if (ev.stats) this.stats.set(ev.stats);
      if (ev.status) this.streamStatus.set(ev.status);
    });
  }

  ngOnDestroy(): void {
    this.wsSub?.unsubscribe();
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
  }
}
