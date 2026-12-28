/**
 * FastAPI backend şemalarıyla birebir eşleşen TypeScript veri modelleri.
 */

export interface HealthResponse {
  status: string;
  device: string;
  yolo_loaded: boolean;
  patchcore_loaded: boolean;
  default_threshold: number;
}

export interface InspectionRecord {
  id: number;
  created_at: string;
  source: 'manual' | 'conveyor' | string;
  track_id: number;
  status: 'GOOD' | 'DEFECTIVE' | string;
  is_defective: boolean;
  anomaly_score: number;
  threshold: number;
  yolo_confidence: number;
  inference_ms: number;
  original_url: string;
  heatmap_url: string;
  overlay_url: string;
}

export interface StatsResponse {
  total: number;
  good: number;
  defective: number;
  defect_rate: number;
  avg_anomaly_score: number;
  avg_inference_ms: number;
}

export interface StreamStatusResponse {
  running: boolean;
  paused: boolean;
  frame_index: number;
  total_frames: number;
  progress_percent: number;
  fps: number;
  threshold: number;
  speed: number;
  loop: boolean;
  video_name: string;
}

export interface StreamConfigRequest {
  threshold?: number;
  speed?: number;
  loop?: boolean;
}

export interface WsEventMessage {
  type: 'init' | 'inspection' | 'status' | 'cleared';
  record?: InspectionRecord;
  stats?: StatsResponse;
  status?: StreamStatusResponse;
}
