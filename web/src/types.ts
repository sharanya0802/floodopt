export interface ZoneFrameState {
  zone_id: string;
  estimated_demand: number;
  q10: number;
  q90: number;
  interval_width: number;
  reporting_coverage_hat: number;
  connectivity: number;
  true_demand: number;
  flood_depth_m: number;
  rainfall_mm_hr: number;
  corridor_closed: boolean;
  raw_reports: number;
  dedup_reports: number;
}

export interface IncidentMarker {
  event_id: string;
  zone_id: string;
  lat: number;
  lon: number;
  urgency: number;
  units: number;
  channel: string;
}

export interface UnitState {
  unit_id: string;
  lon: number;
  lat: number;
  from_lon: number;
  from_lat: number;
  target_zone: string | null;
  active: boolean;
}

export interface DispatchExplanationItem {
  unit_id: string;
  origin_id: string;
  target_zone: string;
  travel_time_min: number;
  demand_mean: number;
  demand_q10: number;
  demand_q90: number;
  urgency: number;
  prior_served_ratio: number;
  city_avg_served_ratio: number;
  rejected_alternative: string | null;
  rejection_reason: string;
  summary_text: string;
}

export interface MethodMetrics {
  unmet_demand: number;
  unmet_fraction: number;
  total_true_demand: number;
  gini: number;
  worst_zone_served: number;
  max_min_gap: number;
  mean_response_time_min: number;
  reassignment_count: number;
  solve_time_ms: number;
  mip_gap: number;
}

export interface MethodFrame {
  method: string;
  metrics: MethodMetrics;
  per_zone_served_fraction: Record<string, number>;
  units: UnitState[];
  dispatches: DispatchExplanationItem[];
}

export interface SimulationFrame {
  epoch: number;
  time_min: number;
  watermark_min: number;
  story_caption: string | null;
  zones: Record<string, ZoneFrameState>;
  incidents: IncidentMarker[];
  left: MethodFrame;
  right: MethodFrame;
}

export interface SimulationPayload {
  is_synthetic: boolean;
  scenario: string;
  seed: number;
  config_hash: string;
  stream_metrics: Record<string, number>;
  method_left: string;
  method_right: string;
  frames: SimulationFrame[];
}

export interface GeoPayload {
  zones: GeoJSON.FeatureCollection;
  depots: GeoJSON.FeatureCollection;
  waterways: GeoJSON.FeatureCollection;
  scenarios: { id: string; label: string; overrides: Record<string, unknown> }[];
}
