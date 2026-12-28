export type CoreDomain = "roads" | "crops" | "fruits" | "animals";
export type PredictionState = "accepted" | "unsure" | "outside_domain" | "failed";
export type ScoreKind = "similarity" | "probability" | "detector_score";
export type GroupByMode = "domain" | "label" | "state" | "score";
export type WorkbenchMode = "inspect" | "lineup" | "eval" | "review";
export type ComputeBackend = "webgpu" | "wasm";

export interface DomainConfig {
  key: string;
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

export interface RoutingOutput {
  category: string;
  score: number;
  scoreKind: "similarity";
  margin: number;
  state: PredictionState;
  rejectionReason?: string;
  scores: Record<string, number>;
  outsideScore: number;
  modelId: string;
  backend: ComputeBackend;
  latencyMs: number;
  coldRun: boolean;
}

export interface ModelOutput {
  engine: "hf-siglip" | "hf-vit" | "hf-detr";
  modelId: string;
  label: string;
  score: number;
  scoreKind: ScoreKind;
  topK: PredictionItem[];
  boxes?: DetectedObject[];
  backend: ComputeBackend;
  latencyMs: number;
  coldRun: boolean;
  note: string;
}

export interface UserAnnotation {
  id: string;
  x: number; // normalized [0, 1]
  y: number;
  w: number;
  h: number;
  note: string;
}

export interface UserCorrection {
  decision: "accept" | "correct" | "reject";
  correctedDomain?: string;
  correctedLabel?: string;
  notes?: string;
  updatedAt: string;
}

export interface PrintRecord {
  id: string;
  fileName: string;
  createdAt: string;
  width: number;
  height: number;
  state: PredictionState | "idle" | "queued" | "running";
  routing: RoutingOutput | null;
  domainOutput: ModelOutput | null;
  vitOutput: ModelOutput | null;
  detrOutput: ModelOutput | null;
  errorMessage?: string;
  annotations: UserAnnotation[];
  correction?: UserCorrection;
  sampleUrl?: string;
  isSample?: boolean;
}

export interface AppSettings {
  theme: "dark" | "light" | "system";
  minSimilarity: number;
  minMargin: number;
  preferWebGPU: boolean;
  autoRunDetr: boolean;
}

export interface ShortcutDomainStats {
  num_classes: number;
  chance_accuracy: number;
  metadata_only: { accuracy: number; ci95: [number, number]; n_train: number; n_test: number };
  image_size_only: { accuracy: number; ci95: [number, number]; n_train: number; n_test: number };
  mean_rgb_only: { accuracy: number; ci95: [number, number]; n_train: number; n_test: number };
  leave_one_country_out_majority?: Record<
    string,
    { majority_pred: string; accuracy: number; n_test: number }
  >;
}

export interface ShortcutBaselinesBundle {
  schema_version: string;
  generated_at: string;
  manifest_sha256: string;
  seed: number;
  source: string;
  domains: Record<string, ShortcutDomainStats>;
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
  ece: number;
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

export interface EvaluationBundle {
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
    }
  >;
}
