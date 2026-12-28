export type CoreDomain = "animals" | "crops" | "fruits" | "roads";
export type DomainKey = CoreDomain | string;

export interface DomainConfig {
  key: DomainKey;
  label: string;
  description: string;
  prompts: string[];
  classes: string[];
  color: string;
  isCustom?: boolean;
  sampleUrl?: string;
}

export interface PredictionItem {
  label: string;
  score: number;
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
  confidence: number;
  margin: number;
  isSupported: boolean;
  rejectionReason?: string;
  scores: Record<string, number>;
  oodScore: number;
  matchedPrompt?: string;
  modelId: string;
  latencyMs: number;
}

export interface InferenceEngineResult {
  engine: "hf-clip" | "hf-vit" | "hf-detr" | "colab-tfjs";
  modelId: string;
  label: string;
  confidence: number;
  topK: PredictionItem[];
  boxes?: DetectedObject[];
  latencyMs: number;
  device: "webgpu" | "wasm" | "cpu";
  note?: string;
}

export interface AgentTraceStep {
  id: string;
  tool: string;
  status: "running" | "done" | "skipped" | "error";
  detail: string;
  durationMs?: number;
}

export interface AgentReport {
  agentName: string;
  domain: string;
  severity?: "Low" | "Moderate" | "High" | "Critical" | "Healthy" | "Info";
  summary: string;
  findings: string[];
  recommendations: string[];
  structuredFields: Record<string, string>;
  followUpSuggestions: string[];
  generatedBy: "local-specialist" | "live-llm";
  llmModel?: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string;
}

export interface ScanRecord {
  id: string;
  createdAt: string;
  fileName: string;
  thumbnailDataUrl: string;
  routing: RoutingResult;
  primaryResult: InferenceEngineResult;
  detections?: DetectedObject[];
  heatmapDataUrl?: string;
  agentReport?: AgentReport;
  agentTrace?: AgentTraceStep[];
  userFeedback?: {
    isCorrect: boolean;
    correctedDomain?: string;
    correctedLabel?: string;
    notes?: string;
    updatedAt: string;
  };
}

export type LLMProvider = "local" | "huggingface" | "gemini" | "openai" | "groq";

export interface AppSettings {
  theme: "system" | "dark" | "light";
  minConfidence: number;
  minMargin: number;
  preferWebGPU: boolean;
  llmProvider: LLMProvider;
  llmApiKey: string;
  llmModel: string;
  autoRunDetr: boolean;
  autoComputeHeatmap: boolean;
  autoOpenAgent: boolean;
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
