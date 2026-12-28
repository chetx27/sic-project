"use client";

import { HF_MODEL_REGISTRY, OUTSIDE_DOMAIN_PROMPTS } from "./constants";
import type {
  DetectedObject,
  DomainConfig,
  InferenceEngineResult,
  PredictionItem,
  PredictionState,
  RoutingResult,
} from "./types";

export interface ModelLoadProgress {
  modelId: string;
  status: string;
  progress?: number;
  file?: string;
}

type ProgressCallback = (p: ModelLoadProgress) => void;

const pipelineCache = new Map<string, Promise<unknown>>();
let cachedDevice: "webgpu" | "wasm" | null = null;

export async function detectComputeDevice(preferWebGPU = true): Promise<"webgpu" | "wasm"> {
  if (!preferWebGPU) return "wasm";
  if (cachedDevice) return cachedDevice;
  const nav = navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } };
  if (nav.gpu) {
    const adapter = await nav.gpu.requestAdapter();
    if (adapter) {
      cachedDevice = "webgpu";
      return "webgpu";
    }
  }
  cachedDevice = "wasm";
  return "wasm";
}

async function getPipeline(
  task: "zero-shot-image-classification" | "image-classification" | "object-detection",
  modelId: string,
  preferWebGPU: boolean,
  onProgress?: ProgressCallback
): Promise<{
  pipe: (input: string, arg2?: unknown, arg3?: unknown) => Promise<unknown>;
  device: "webgpu" | "wasm";
  modelId: string;
}> {
  const device = await detectComputeDevice(preferWebGPU);
  const key = `${task}::${modelId}::${device}`;

  if (!pipelineCache.has(key)) {
    const loader = (async () => {
      const transformers = await import("@huggingface/transformers");
      transformers.env.allowLocalModels = false;
      return transformers.pipeline(task, modelId, {
        device,
        progress_callback: (info: { status?: string; progress?: number; file?: string }) => {
          onProgress?.({
            modelId,
            status: info.status ?? "loading",
            progress: typeof info.progress === "number" ? info.progress : undefined,
            file: info.file,
          });
        },
      });
    })();
    pipelineCache.set(key, loader);
    loader.catch((err) => {
      pipelineCache.delete(key);
      throw err;
    });
  }

  const pipe = (await pipelineCache.get(key)) as (
    input: string,
    arg2?: unknown,
    arg3?: unknown
  ) => Promise<unknown>;
  return { pipe, device, modelId };
}

/**
 * Pure routing decision using ONLY the router's own sigmoid similarity scale.
 * Enforces minSimilarity, minMargin, and outside-domain distractor checks.
 */
export function decideDomainRouting(opts: {
  domainScores: Record<string, number>;
  outsideScore: number;
  minSimilarity: number;
  minMargin: number;
}): {
  category: string;
  score: number;
  margin: number;
  state: PredictionState;
  rejectionReason?: string;
} {
  const ranked = Object.entries(opts.domainScores).sort((a, b) => b[1] - a[1]);
  if (ranked.length === 0) {
    return {
      category: "outside_domain",
      score: 0,
      margin: 0,
      state: "outside_domain",
      rejectionReason: "No domains are configured.",
    };
  }

  const [bestCat, bestScore] = ranked[0];
  const secondScore = ranked[1]?.[1] ?? 0;
  const margin = Number((bestScore - secondScore).toFixed(4));

  if (opts.outsideScore >= bestScore) {
    return {
      category: "outside_domain",
      score: Number(bestScore.toFixed(4)),
      margin,
      state: "outside_domain",
      rejectionReason:
        "This does not look like a road, crop, fruit, or animal (outside-domain similarity was higher than the best registered domain).",
    };
  }

  if (bestScore < opts.minSimilarity) {
    return {
      category: "outside_domain",
      score: Number(bestScore.toFixed(4)),
      margin,
      state: "outside_domain",
      rejectionReason: `Best domain similarity (${bestCat}: ${bestScore.toFixed(3)}) is below threshold (${opts.minSimilarity.toFixed(2)}).`,
    };
  }

  if (ranked.length > 1 && margin < opts.minMargin) {
    const secondCat = ranked[1][0];
    return {
      category: bestCat,
      score: Number(bestScore.toFixed(4)),
      margin,
      state: "unsure",
      rejectionReason: `Unsure between ${bestCat} (${bestScore.toFixed(3)}) and ${secondCat} (${secondScore.toFixed(3)}); margin ${margin.toFixed(3)} is below ${opts.minMargin.toFixed(2)}.`,
    };
  }

  return {
    category: bestCat,
    score: Number(bestScore.toFixed(4)),
    margin,
    state: "accepted",
  };
}

/**
 * Zero-shot domain router using SigLIP-B/16 ONLY (no silent fallback to CLIP,
 * which uses softmax instead of sigmoid).
 * Passes `{ hypothesis_template: "{}" }` so full prompts are not double-wrapped
 * by Transformers.js's default `"This is a photo of {}"`.
 */
export async function runSiglipDomainRouter(
  imageSrc: string,
  domains: DomainConfig[],
  opts: { minSimilarity: number; minMargin: number; preferWebGPU: boolean },
  onProgress?: ProgressCallback
): Promise<RoutingResult> {
  const t0 = performance.now();
  const { pipe, device, modelId } = await getPipeline(
    "zero-shot-image-classification",
    HF_MODEL_REGISTRY.siglipRouter,
    opts.preferWebGPU,
    onProgress
  );

  const labels: string[] = [];
  const owner = new Map<string, string>();
  for (const domain of domains) {
    for (const p of domain.prompts) {
      labels.push(p);
      owner.set(p, domain.key);
    }
  }
  for (const p of OUTSIDE_DOMAIN_PROMPTS) {
    labels.push(p);
    owner.set(p, "__outside__");
  }

  const raw = (await pipe(imageSrc, labels, {
    hypothesis_template: "{}",
  })) as Array<{ label: string; score: number }>;

  const domainScores: Record<string, number> = {};
  const bestPrompt: Record<string, string> = {};
  let outsideScore = 0;

  for (const d of domains) domainScores[d.key] = 0;
  for (const item of raw) {
    const key = owner.get(item.label) ?? "__outside__";
    if (key === "__outside__") {
      outsideScore = Math.max(outsideScore, item.score);
    } else if (item.score >= (domainScores[key] ?? 0)) {
      domainScores[key] = item.score;
      bestPrompt[key] = item.label;
    }
  }

  const roundedScores: Record<string, number> = {};
  for (const [k, v] of Object.entries(domainScores).sort((a, b) => b[1] - a[1])) {
    roundedScores[k] = Number(v.toFixed(4));
  }

  const decision = decideDomainRouting({
    domainScores,
    outsideScore,
    minSimilarity: opts.minSimilarity,
    minMargin: opts.minMargin,
  });

  return {
    category: decision.category,
    score: decision.score,
    scoreKind: "similarity",
    margin: decision.margin,
    state: decision.state,
    rejectionReason: decision.rejectionReason,
    scores: roundedScores,
    matchedPrompt: bestPrompt[decision.category],
    modelId,
    backend: device,
    latencyMs: Math.round(performance.now() - t0),
  };
}

/**
 * Zero-shot class ranking within a single domain using SigLIP-B/16 sigmoid
 * similarities. Prompts are bare descriptive noun phrases wrapped cleanly once
 * via `hypothesis_template: "This is a photo of {}"`.
 */
export async function runSiglipClassClassifier(
  imageSrc: string,
  domain: DomainConfig,
  preferWebGPU: boolean,
  onProgress?: ProgressCallback
): Promise<InferenceEngineResult> {
  const t0 = performance.now();
  const { pipe, device, modelId } = await getPipeline(
    "zero-shot-image-classification",
    HF_MODEL_REGISTRY.siglipRouter,
    preferWebGPU,
    onProgress
  );

  const labelByPrompt = new Map<string, string>();
  const prompts = domain.classes.map((cls) => {
    const phrase = cls.replaceAll("_", " ").toLowerCase();
    const prompt =
      domain.key === "roads"
        ? `a road surface with ${phrase}`
        : domain.key === "crops"
        ? `a ${phrase} plant leaf`
        : phrase;
    labelByPrompt.set(prompt, cls);
    return prompt;
  });

  const raw = (await pipe(imageSrc, prompts, {
    hypothesis_template: "This is a photo of {}",
  })) as Array<{ label: string; score: number }>;

  const topK: PredictionItem[] = raw
    .map((item) => ({
      label: labelByPrompt.get(item.label) ?? item.label,
      score: Number(item.score.toFixed(4)),
      scoreKind: "similarity" as const,
    }))
    .sort((a, b) => b.score - a.score);

  return {
    engine: "hf-siglip",
    modelId,
    label: topK[0]?.label ?? "Unknown",
    score: topK[0]?.score ?? 0,
    scoreKind: "similarity",
    topK: topK.slice(0, 6),
    latencyMs: Math.round(performance.now() - t0),
    device,
    note: domain.experimental
      ? "Experimental zero-shot similarity scores (not evaluated)."
      : "Independent SigLIP sigmoid similarity scores (not calibrated probabilities).",
  };
}

function titleCaseLabel(raw: string): string {
  const head = raw.split(",")[0].trim();
  return head.replace(/\b\w/g, (c) => c.toUpperCase());
}

/**
 * ImageNet-1K softmax classifier (ViT-B/16). Kept separate from SigLIP;
 * its softmax probabilities are never compared numerically against SigLIP sigmoids.
 */
export async function runVitClassifier(
  imageSrc: string,
  preferWebGPU: boolean,
  onProgress?: ProgressCallback
): Promise<InferenceEngineResult> {
  const t0 = performance.now();
  const { pipe, device, modelId } = await getPipeline(
    "image-classification",
    HF_MODEL_REGISTRY.vitClassifier,
    preferWebGPU,
    onProgress
  );

  const raw = (await pipe(imageSrc, { top_k: 6 })) as Array<{ label: string; score: number }>;
  const topK: PredictionItem[] = raw.map((item) => ({
    label: titleCaseLabel(item.label),
    score: Number(item.score.toFixed(4)),
    scoreKind: "probability" as const,
  }));

  return {
    engine: "hf-vit",
    modelId,
    label: topK[0]?.label ?? "Unknown",
    score: topK[0]?.score ?? 0,
    scoreKind: "probability",
    topK,
    latencyMs: Math.round(performance.now() - t0),
    device,
    note: "ImageNet-1K uncalibrated softmax scores (1,000 classes).",
  };
}

export async function runDetrDetector(
  imageSrc: string,
  preferWebGPU: boolean,
  onProgress?: ProgressCallback,
  threshold = 0.5
): Promise<InferenceEngineResult> {
  const t0 = performance.now();
  const { pipe, device, modelId } = await getPipeline(
    "object-detection",
    HF_MODEL_REGISTRY.detrDetector,
    preferWebGPU,
    onProgress
  );

  const raw = (await pipe(imageSrc, { threshold })) as Array<{
    label: string;
    score: number;
    box: { xmin: number; ymin: number; xmax: number; ymax: number };
  }>;

  const boxes: DetectedObject[] = raw
    .map((d) => ({
      label: d.label,
      score: Number(d.score.toFixed(4)),
      box: d.box,
    }))
    .sort((a, b) => b.score - a.score);

  const topK: PredictionItem[] = boxes.slice(0, 6).map((b) => ({
    label: titleCaseLabel(b.label),
    score: b.score,
    scoreKind: "detector_score" as const,
  }));

  return {
    engine: "hf-detr",
    modelId,
    label: boxes[0] ? titleCaseLabel(boxes[0].label) : "None above threshold",
    score: boxes[0]?.score ?? 0,
    scoreKind: "detector_score",
    topK,
    boxes,
    latencyMs: Math.round(performance.now() - t0),
    device,
    note: `${boxes.length} region(s) at threshold ${threshold.toFixed(2)}.`,
  };
}
