import { Component, computed, inject, input, output } from '@angular/core';
import { IvaiApiService } from '../../services/ivai-api.service';
import { I18nService } from '../../services/i18n.service';
import { InspectionRecord, StreamStatusResponse } from '../../models/inspection.model';

@Component({
  selector: 'app-conveyor-monitor',
  imports: [],
  templateUrl: './conveyor-monitor.component.html',
  styleUrl: './conveyor-monitor.component.scss',
})
export class ConveyorMonitorComponent {
  readonly api = inject(IvaiApiService);
  readonly i18n = inject(I18nService);

  readonly status = input<StreamStatusResponse | null>(null);
  readonly apiOnline = input<boolean>(false);
  readonly latestRecord = input<InspectionRecord | null>(null);

  readonly startClicked = output<void>();
  readonly pauseClicked = output<void>();
  readonly resetClicked = output<boolean>();
  readonly thresholdChanged = output<number>();
  readonly speedChanged = output<number>();
  readonly loopToggled = output<boolean>();

  readonly speedOptions = [0.5, 1.0, 1.5, 2.0];

  readonly isActivelyRunning = computed(() => {
    const s = this.status();
    return Boolean(s?.running && !s?.paused);
  });

  readonly isPaused = computed(() => {
    const s = this.status();
    return Boolean(s?.running && s?.paused);
  });

  readonly currentThreshold = computed(() => this.status()?.threshold ?? 0.5);
  readonly currentSpeed = computed(() => this.status()?.speed ?? 1.0);
  readonly loopEnabled = computed(() => this.status()?.loop ?? true);

  onThresholdInput(event: Event): void {
    const val = parseFloat((event.target as HTMLInputElement).value);
    if (!Number.isNaN(val)) {
      this.thresholdChanged.emit(val);
    }
  }

  onLoopChange(event: Event): void {
    const checked = (event.target as HTMLInputElement).checked;
    this.loopToggled.emit(checked);
  }
}
