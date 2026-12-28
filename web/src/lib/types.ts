export type CoreDomain = "animals" | "crops" | "fruits" | "roads";
export type DomainKey = CoreDomain | string;

export type PredictionState = "accepted" | "unsure" | "outside_domain" | "failed";
export type ScoreKind = "similarity" | "probability" | "detector_score";

export interface DomainConfig {
  key: DomainKey;
  label: string;
  description: string;
  prompts: string[];
  classes: string[];
  isCustom?: boolean;
  experimental?: boolean;
  sampleUrl?: string;
}

export interface PredictionItem {
  label: string;
  score: number;
  scoreKind: ScoreKind;
}

export interface BoundingBox {
  xmin: number;
  ymin: number;
  xmax: number;
  ymax: number;
}

export interface DetectedObject {
  label: string;
  score: number;
  box: BoundingBox;
}

export interface RoutingResult {
  category: string;
  score: number;
  scoreKind: ScoreKind;
  margin: number;
  state: PredictionState;
  rejectionReason?: string;
  scores: Record<string, number>;
  matchedPrompt?: string;
  modelId: string;
  backend: "webgpu" | "wasm";
  latencyMs: number;
}

export interface InferenceEngineResult {
  engine: "hf-siglip" | "hf-vit" | "hf-detr" | "colab-tfjs";
  modelId: string;
  label: string;
  score: number;
  scoreKind: ScoreKind;
  topK: PredictionItem[];
  boxes?: DetectedObject[];
  latencyMs: number;
  device: "webgpu" | "wasm" | "cpu";
  note?: string;
}

export interface DomainFact {
  title: string;
  body: string;
  sourceLabel: string;
  sourceUrl?: string;
  disclaimer?: string;
}

export interface ScanRecord {
  id: string;
  createdAt: string;
  fileName: string;
  thumbnailDataUrl: string;
  state: PredictionState;
  routing: RoutingResult;
  primaryResult: InferenceEngineResult | null;
  secondaryResult?: InferenceEngineResult | null;
  detections?: DetectedObject[];
  errorMessage?: string;
  userFeedback?: {
    isCorrect: boolean;
    correctedDomain?: string;
    correctedLabel?: string;
    notes?: string;
    updatedAt: string;
  };
}

export interface AppSettings {
  theme: "system" | "dark" | "light";
  minSimilarity: number;
  minMargin: number;
  preferWebGPU: boolean;
  autoRunDetr: boolean;
}

export interface CategoryMetrics {
  category: string;
  evaluated_at: string;
  num_samples: number;
  class_names: string[];
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  weighted_f1: number;
  mean_confidence: number;
  mean_confidence_correct: number;
  mean_confidence_incorrect: number;
  ece: number;
  temperature_scaling?: {
    optimal_temperature: number;
    raw_ece: number;
    calibrated_ece: number;
    best_nll: number;
  };
  reliability_bins: Array<{
    bin_start: number;
    bin_end: number;
    count: number;
    avg_confidence: number;
    accuracy: number;
  }>;
  per_class: Array<{
    class_name: string;
    precision: number;
    recall: number;
    f1: number;
    support: number;
  }>;
  confusion_matrix: number[][];
}

export interface WebMetricsBundle {
  schema_version: string;
  generated_at: string;
  source: string;
  categories: Record<
    string,
    {
      metrics: CategoryMetrics;
      training_history?: {
        epochs: number[];
        fine_tune_start_epoch: number | null;
        metrics: Record<string, number[]>;
      } | null;
      training_summary?: {
        backbone: string;
        training_seconds: number;
        unfrozen_layers_stage2: number;
      } | null;
    }
  >;
}
