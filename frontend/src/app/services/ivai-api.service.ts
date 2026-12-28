import { Injectable, inject, signal } from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { Observable, Subject } from 'rxjs';
import {
  HealthResponse,
  InspectionRecord,
  StatsResponse,
  StreamConfigRequest,
  StreamStatusResponse,
  WsEventMessage,
} from '../models/inspection.model';

@Injectable({ providedIn: 'root' })
export class IvaiApiService {
  private readonly http = inject(HttpClient);

  readonly apiBaseUrl = 'http://127.0.0.1:8000';
  readonly wsUrl = 'ws://127.0.0.1:8000/ws/events';
  readonly streamVideoUrl = `${this.apiBaseUrl}/api/stream/video`;

  readonly wsConnected = signal(false);

  private ws: WebSocket | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private readonly eventsSubject = new Subject<WsEventMessage>();
  readonly events$ = this.eventsSubject.asObservable();

  resolveMediaUrl(relativePath: string): string {
    if (!relativePath) return '';
    if (relativePath.startsWith('http')) return relativePath;
    return `${this.apiBaseUrl}${relativePath}`;
  }

  getHealth(): Observable<HealthResponse> {
    return this.http.get<HealthResponse>(`${this.apiBaseUrl}/api/health`);
  }

  getStats(): Observable<StatsResponse> {
    return this.http.get<StatsResponse>(`${this.apiBaseUrl}/api/stats`);
  }

  listInspections(limit = 50, status?: 'GOOD' | 'DEFECTIVE'): Observable<InspectionRecord[]> {
    let params = new HttpParams().set('limit', limit);
    if (status) {
      params = params.set('status', status);
    }
    return this.http.get<InspectionRecord[]>(`${this.apiBaseUrl}/api/inspections`, { params });
  }

  inspectImage(file: File, threshold = 0.5): Observable<InspectionRecord> {
    const formData = new FormData();
    formData.append('file', file, file.name);
    const params = new HttpParams().set('threshold', threshold.toFixed(2));
    return this.http.post<InspectionRecord>(`${this.apiBaseUrl}/api/inspect`, formData, { params });
  }

  clearInspections(): Observable<{ message: string; deleted_count: number }> {
    return this.http.delete<{ message: string; deleted_count: number }>(
      `${this.apiBaseUrl}/api/inspections`
    );
  }

  getStreamStatus(): Observable<StreamStatusResponse> {
    return this.http.get<StreamStatusResponse>(`${this.apiBaseUrl}/api/stream/status`);
  }

  startStream(): Observable<StreamStatusResponse> {
    return this.http.post<StreamStatusResponse>(`${this.apiBaseUrl}/api/stream/start`, {});
  }

  pauseStream(): Observable<StreamStatusResponse> {
    return this.http.post<StreamStatusResponse>(`${this.apiBaseUrl}/api/stream/pause`, {});
  }

  resetStream(clearHistory = false): Observable<StreamStatusResponse> {
    const params = new HttpParams().set('clear_history', String(clearHistory));
    return this.http.post<StreamStatusResponse>(
      `${this.apiBaseUrl}/api/stream/reset`,
      {},
      { params }
    );
  }

  updateStreamConfig(config: StreamConfigRequest): Observable<StreamStatusResponse> {
    return this.http.post<StreamStatusResponse>(`${this.apiBaseUrl}/api/stream/config`, config);
  }

  connectEvents(): void {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }

    try {
      this.ws = new WebSocket(this.wsUrl);
      this.ws.onopen = () => {
        this.wsConnected.set(true);
      };
      this.ws.onmessage = (event) => {
        try {
          const parsed = JSON.parse(event.data) as WsEventMessage;
          this.eventsSubject.next(parsed);
        } catch {
          // Geçersiz JSON mesajını yoksay
        }
      };
      this.ws.onclose = () => {
        this.wsConnected.set(false);
        this.scheduleReconnect();
      };
      this.ws.onerror = () => {
        this.wsConnected.set(false);
      };
    } catch {
      this.wsConnected.set(false);
      this.scheduleReconnect();
    }
  }

  disconnectEvents(): void {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      this.ws.onclose = null;
      this.ws.close();
      this.ws = null;
    }
    this.wsConnected.set(false);
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer) return;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      this.connectEvents();
    }, 3000);
  }
}
