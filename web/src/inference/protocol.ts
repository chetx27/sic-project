import type { ComputeBackend, DomainConfig, ModelOutput, RoutingOutput } from "@/domain/types";

export type WorkerRequest =
  | {
      type: "analyze";
      jobId: string;
      imageBitmap: ImageBitmap;
      domains: DomainConfig[];
      minSimilarity: number;
      minMargin: number;
      preferWebGPU: boolean;
      runDetr: boolean;
    }
  | {
      type: "classify_vit_only";
      jobId: string;
      imageBitmap: ImageBitmap;
      preferWebGPU: boolean;
    }
  | {
      type: "occlusion";
      jobId: string;
      imageBitmap: ImageBitmap;
      targetClass: string;
      mode: "siglip" | "vit";
      domain?: DomainConfig;
      gridSize: number;
      preferWebGPU: boolean;
    }
  | { type: "cancel"; jobId: string };

export type WorkerResponse =
  | {
      type: "progress";
      jobId: string;
      stage: string;
      modelId?: string;
      file?: string;
      percent?: number;
      backend?: ComputeBackend;
    }
  | {
      type: "analyze_result";
      jobId: string;
      routing: RoutingOutput;
      domainOutput: ModelOutput | null;
      vitOutput: ModelOutput;
      detrOutput: ModelOutput | null;
    }
  | {
      type: "vit_result";
      jobId: string;
      vitOutput: ModelOutput;
    }
  | {
      type: "occlusion_grid";
      jobId: string;
      gridSize: number;
      targetClass: string;
      scores: number[]; // row-major normalized [0, 1] sensitivity drop per cell
      baseScore: number;
      done: boolean;
      backend: ComputeBackend;
    }
  | { type: "cancelled"; jobId: string }
  | { type: "error"; jobId: string; message: string };
