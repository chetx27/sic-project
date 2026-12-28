"use client";

import { HF_MODEL_REGISTRY, OPEN_WORLD_PROMPTS } from "./constants";
import type {
  DetectedObject,
  DomainConfig,
  InferenceEngineResult,
  PredictionItem,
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
  try {
    const nav = navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } };
    if (nav.gpu) {
      const adapter = await nav.gpu.requestAdapter();
      if (adapter) {
        cachedDevice = "webgpu";
        return "webgpu";
      }
    }
  } catch {
    // Fall through cleanly to WASM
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
    loader.catch(() => pipelineCache.delete(key));
  }

  try {
    const pipe = (await pipelineCache.get(key)) as (
      input: string,
      arg2?: unknown,
      arg3?: unknown
    ) => Promise<unknown>;
    return { pipe, device, modelId };
  } catch (err) {
    if (device === "webgpu") {
      pipelineCache.delete(key);
      return getPipeline(task, modelId, false, onProgress);
    }
    throw err;
  }
}

async function getZeroShotPipeline(
  preferWebGPU: boolean,
  onProgress?: ProgressCallback
) {
  try {
    return await getPipeline(
      "zero-shot-image-classification",
      HF_MODEL_REGISTRY.clipRouter, // SigLIP-base-patch16-224
      preferWebGPU,
      onProgress
    );
  } catch {
    return getPipeline(
      "zero-shot-image-classification",
      HF_MODEL_REGISTRY.clipFallback,
      preferWebGPU,
      onProgress
    );
  }
}

export async function runClipDomainRouter(
  imageSrc: string,
  domains: DomainConfig[],
  opts: { minConfidence: number; minMargin: number; preferWebGPU: boolean },
  onProgress?: ProgressCallback
): Promise<RoutingResult> {
  const t0 = performance.now();
  const { pipe, modelId } = await getZeroShotPipeline(opts.preferWebGPU, onProgress);

  const labels: string[] = [];
  const owner = new Map<string, string>();
  for (const domain of domains) {
    for (const p of domain.prompts) {
      labels.push(p);
      owner.set(p, domain.key);
    }
  }
  for (const ow of OPEN_WORLD_PROMPTS) {
    labels.push(ow.prompt);
    owner.set(ow.prompt, ow.key);
  }

  const raw = (await pipe(imageSrc, labels)) as Array<{ label: string; score: number }>;
  const scores: Record<string, number> = {};
  const bestPrompt: Record<string, string> = {};

  for (const item of raw) {
    const key = owner.get(item.label) ?? "objects";
    if (item.score >= (scores[key] ?? 0)) {
      scores[key] = item.score;
      bestPrompt[key] = item.label;
    }
  }

  const ranked = Object.entries(scores).sort((a, b) => b[1] - a[1]);
  const [bestCat, bestScore] = ranked[0] ?? ["objects", 0];
  const secondScore = ranked[1]?.[1] ?? 0;
  const margin = Number((bestScore - secondScore).toFixed(4));
  const roundedScores: Record<string, number> = {};
  for (const [k, v] of ranked) roundedScores[k] = Number(v.toFixed(4));

  const isPrimaryDomain = domains.some((d) => d.key === bestCat);

  return {
    category: bestCat,
    confidence: Number(bestScore.toFixed(4)),
    margin,
    isSupported: isPrimaryDomain || bestScore >= opts.minConfidence * 0.5,
    scores: roundedScores,
    oodScore: isPrimaryDomain ? Number((1 - bestScore).toFixed(4)) : 0,
    matchedPrompt: bestPrompt[bestCat],
    modelId,
    latencyMs: Math.round(performance.now() - t0),
  };
}

// Texture & morphology-aware prompts sharply separate visually similar items
// (e.g. Strawberry vs Apple vs Orange vs Cherry vs Tomato).
const FRUIT_PROMPTS: Record<string, string> = {
  strawberry: "a close-up photo of a red heart-shaped strawberry with tiny yellow seeds on the outside and green leafy cap",
  raspberry: "a photo of a bumpy clustered red raspberry berry",
  blueberry: "a photo of small round dark blue-purple blueberries",
  blackberry: "a photo of a glossy dark black clustered blackberry",
  cherry: "a photo of smooth shiny red cherries with long green stems",
  apple: "a photo of a smooth round red or green apple fruit with a crisp skin",
  banana: "a photo of a curved yellow banana fruit in its peel",
  mango: "a photo of an oval golden-orange or red-blushed tropical mango fruit",
  orange: "a photo of a round bright orange citrus fruit with dimpled porous peel",
  mandarin: "a photo of a small slightly flattened orange mandarin tangerine citrus",
  lemon: "a photo of an oval bright yellow sour lemon citrus fruit",
  lime: "a photo of a small round green lime citrus fruit",
  grapefruit: "a photo of a large round pink-orange grapefruit citrus",
  watermelon: "a photo of a green striped watermelon or red juicy watermelon slice with black seeds",
  cantaloupe: "a photo of a netted tan-skinned cantaloupe melon with orange flesh",
  pineapple: "a photo of a spiky brown-gold pineapple with a crown of stiff green leaves",
  grape: "a photo of a bunch of smooth round green or purple grapes",
  peach: "a photo of a fuzzy soft pink-orange peach fruit",
  plum: "a photo of a smooth round deep purple plum fruit",
  pear: "a photo of a teardrop bell-shaped green or yellow pear fruit",
  pomegranate: "a photo of a round leathery red pomegranate fruit with crown and jewel seeds",
  kiwi: "a photo of a fuzzy brown kiwi fruit or green sliced kiwi with black seeds",
  papaya: "a photo of an oblong tropical papaya fruit with orange flesh and black seeds",
  guava: "a photo of a green-skinned tropical guava fruit with pink or white flesh",
  coconut: "a photo of a hairy brown coconut shell or white coconut flesh",
  avocado: "a photo of a dark bumpy pear-shaped green avocado with a large brown pit",
  "dragon fruit": "a photo of a bright pink dragon fruit with green scales and speckled white flesh",
  lychee: "a photo of a rough pink-red lychee fruit with translucent white flesh",
  fig: "a photo of a teardrop purple-green fig fruit with seeded pink interior",
  apricot: "a photo of a small velvety orange-yellow apricot fruit",
};

function classPromptFor(domain: DomainConfig, cls: string): string {
  const clean = cls.replaceAll("_", " ");
  const lower = clean.toLowerCase();
  if (domain.key === "fruits" && FRUIT_PROMPTS[lower]) {
    return FRUIT_PROMPTS[lower];
  }
  if (domain.key === "roads") {
    if (lower === "potholes") return "an asphalt road with a deep sunken pothole cavity and broken edges";
    if (lower === "alligator cracking") return "asphalt pavement with dense web-like alligator fatigue cracking";
    if (lower === "cracks") return "an asphalt road surface with long linear cracks and fissures";
    if (lower === "flooded road") return "a flooded wet street covered with standing puddle water";
    if (lower === "construction zone") return "road construction cones, barriers, or asphalt paving work";
    if (lower === "road debris") return "rocks, fallen branches, trash, or obstacles lying on a road";
    if (lower === "edge damage") return "crumbling broken edge or curb of an asphalt road";
    if (lower === "faded lane markings") return "worn faded painted lane stripes on an asphalt road";
    return "a smooth normal undamaged asphalt road surface with no potholes or cracks";
  }
  if (domain.key === "crops") {
    if (lower.includes("healthy")) {
      return "a healthy vibrant uniform green plant leaf with no spots, blight, or mildew";
    }
    if (lower.includes("early blight")) return "a plant leaf with dark concentric target-ring brown spots (early blight)";
    if (lower.includes("late blight")) return "a plant leaf with large dark water-soaked black-brown blight patches";
    if (lower.includes("powdery mildew")) return "a plant leaf covered in dusty white powdery mildew coating";
    if (lower.includes("rust")) return "a plant leaf covered with raised orange-brown fungal rust pustules";
    return `a plant leaf visibly affected by ${lower}`;
  }
  if (domain.key === "animals") {
    return `a sharp wildlife or pet photograph of a ${lower}`;
  }
  return `a clear photo of ${lower}`;
}

export async function runClipClassClassifier(
  imageSrc: string,
  domain: DomainConfig,
  preferWebGPU: boolean,
  onProgress?: ProgressCallback
): Promise<InferenceEngineResult> {
  const t0 = performance.now();
  const { pipe, device, modelId } = await getZeroShotPipeline(preferWebGPU, onProgress);

  const promptMap = new Map<string, string>();
  const candidates = domain.classes.map((cls) => {
    const prompt = classPromptFor(domain, cls);
    promptMap.set(prompt, cls);
    return prompt;
  });

  const raw = (await pipe(imageSrc, candidates)) as Array<{ label: string; score: number }>;
  const topK: PredictionItem[] = raw
    .map((item) => ({
      label: promptMap.get(item.label) ?? item.label,
      score: Number(item.score.toFixed(4)),
    }))
    .sort((a, b) => b.score - a.score);

  return {
    engine: "hf-clip",
    modelId,
    label: topK[0]?.label ?? "Unknown",
    confidence: topK[0]?.score ?? 0,
    topK: topK.slice(0, 6),
    latencyMs: Math.round(performance.now() - t0),
    device,
    note: `SigLIP open-vocabulary match across ${domain.classes.length} ${domain.label.toLowerCase()} labels.`,
  };
}

function titleCaseLabel(raw: string): string {
  const head = raw.split(",")[0].trim();
  return head.replace(/\b\w/g, (c) => c.toUpperCase());
}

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
  const topK = raw.map((item) => ({
    label: titleCaseLabel(item.label),
    score: Number(item.score.toFixed(4)),
  }));

  return {
    engine: "hf-vit",
    modelId,
    label: topK[0]?.label ?? "Unknown",
    confidence: topK[0]?.score ?? 0,
    topK,
    latencyMs: Math.round(performance.now() - t0),
    device,
    note: "Fine-grained Vision Transformer across 1,000 ImageNet classes.",
  };
}

export async function runDetrDetector(
  imageSrc: string,
  preferWebGPU: boolean,
  onProgress?: ProgressCallback,
  threshold = 0.42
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
  }));

  return {
    engine: "hf-detr",
    modelId,
    label: boxes[0] ? titleCaseLabel(boxes[0].label) : "No objects detected",
    confidence: boxes[0]?.score ?? 0,
    topK,
    boxes,
    latencyMs: Math.round(performance.now() - t0),
    device,
    note: `${boxes.length} region(s) localized.`,
  };
}

/**
 * Grounded, zero-hallucination scene summary synthesized strictly from
 * verified model outputs (replaces unreliable vit-gpt2 captioning).
 */
export function buildGroundedSummary(
  primary: InferenceEngineResult,
  routing: RoutingResult,
  detections: DetectedObject[]
): string {
  const subject = primary.label.replaceAll("_", " ");
  const conf = `${(primary.confidence * 100).toFixed(1)}%`;
  if (detections.length === 0) {
    return `${subject} identified in ${routing.category} at ${conf} confidence.`;
  }
  const counts: Record<string, number> = {};
  for (const d of detections) counts[d.label] = (counts[d.label] ?? 0) + 1;
  const items = Object.entries(counts)
    .slice(0, 3)
    .map(([k, v]) => (v > 1 ? `${v} ${k}s` : `1 ${k}`))
    .join(", ");
  return `${subject} (${conf}) — localized ${items} in frame.`;
}

/**
 * Smart ensemble arbiter:
 *  - Custom Colab MobileNetV2 TF.js wins when explicitly loaded.
 *  - Roads & Crops use SigLIP specialized defect/disease labels (absent in ImageNet-1K).
 *  - Fruits, Animals, & Open-World compare ViT-1K and SigLIP-B/16 and boost consensus.
 */
export function arbitratePrimaryPrediction(opts: {
  routing: RoutingResult;
  vit: InferenceEngineResult | null;
  clip: InferenceEngineResult | null;
  customTfjs: InferenceEngineResult | null;
}): InferenceEngineResult {
  const { routing, vit, clip, customTfjs } = opts;
  const cat = routing.category;

  if (customTfjs) return customTfjs;

  if ((cat === "roads" || cat === "crops") && clip) {
    return clip;
  }

  if (vit && clip) {
    const vNorm = vit.label.toLowerCase();
    const cNorm = clip.label.toLowerCase();
    if (vNorm.includes(cNorm) || cNorm.includes(vNorm)) {
      const avgConf = Math.min(0.999, Math.max(vit.confidence, clip.confidence) * 0.65 + Math.min(vit.confidence, clip.confidence) * 0.35);
      return {
        ...vit,
        confidence: Number(avgConf.toFixed(4)),
        note: `Confirmed by both ViT-1K and SigLIP (${clip.label}).`,
      };
    }
    // Trust whichever model is strongly more confident on fine-grained textures
    if (clip.confidence >= vit.confidence + 0.18 && clip.confidence >= 0.45) {
      return {
        ...clip,
        note: `SigLIP selected over ViT-1K (${vit.label}, ${Math.round(vit.confidence * 100)}%).`,
      };
    }
    return {
      ...vit,
      note: `ViT-1K selected (${Math.round(vit.confidence * 100)}%); SigLIP suggested ${clip.label} (${Math.round(clip.confidence * 100)}%).`,
    };
  }

  if (vit) return vit;
  if (clip) return clip;
  throw new Error("No classification model produced a result.");
}
