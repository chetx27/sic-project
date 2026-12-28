/// <reference lib="webworker" />

import { decideRoutingState } from "@/domain/calibration";
import type {
  ComputeBackend,
  DetectedObject,
  DomainConfig,
  ModelOutput,
  PredictionItem,
  RoutingOutput,
} from "@/domain/types";
import { MODEL_SPECS, OUTSIDE_DOMAIN_PROMPTS } from "./registry";
import type { WorkerRequest, WorkerResponse } from "./protocol";

const pipelineCache = new Map<string, Promise<unknown>>();
const warmModels = new Set<string>();
const cancelledJobs = new Set<string>();
let detectedBackend: ComputeBackend | null = null;

function post(msg: WorkerResponse): void {
  self.postMessage(msg);
}

async function resolveBackend(preferWebGPU: boolean): Promise<ComputeBackend> {
  if (!preferWebGPU) return "wasm";
  if (detectedBackend) return detectedBackend;
  const nav = self.navigator as WorkerNavigator & {
    gpu?: { requestAdapter: () => Promise<unknown> };
  };
  if (nav.gpu) {
    const adapter = await nav.gpu.requestAdapter();
    if (adapter) {
      detectedBackend = "webgpu";
      return "webgpu";
    }
  }
  detectedBackend = "wasm";
  return "wasm";
}

async function loadPipe(
  task: "zero-shot-image-classification" | "image-classification" | "object-detection",
  modelId: string,
  preferWebGPU: boolean,
  jobId: string
): Promise<{
  pipe: (...args: unknown[]) => Promise<unknown>;
  backend: ComputeBackend;
  coldRun: boolean;
}> {
  const backend = await resolveBackend(preferWebGPU);
  const key = `${task}::${modelId}::${backend}`;
  const coldRun = !warmModels.has(key);

  if (!pipelineCache.has(key)) {
    const loader = (async () => {
      const transformers = await import("@huggingface/transformers");
      transformers.env.allowLocalModels = false;
      // Prevent blob: dynamic import of the ORT WASM factory inside Next.js workers.
      transformers.env.useWasmCache = false;
      const onnxEnv = (
        transformers.env.backends as {
          onnx?: { wasm?: { numThreads?: number; proxy?: boolean } };
        }
      )?.onnx;
      if (onnxEnv?.wasm) {
        if (!self.crossOriginIsolated) onnxEnv.wasm.numThreads = 1;
        onnxEnv.wasm.proxy = false;
      }
      return transformers.pipeline(task, modelId, {
        device: backend,
        progress_callback: (info: { status?: string; progress?: number; file?: string }) => {
          post({
            type: "progress",
            jobId,
            stage: info.status ?? "loading",
            modelId,
            file: info.file,
            percent: typeof info.progress === "number" ? info.progress : undefined,
            backend,
          });
        },
      });
    })();
    pipelineCache.set(key, loader);
    loader.catch(() => {
      pipelineCache.delete(key);
    });
  }

  try {
    const pipe = (await pipelineCache.get(key)) as (
      ...args: unknown[]
    ) => Promise<unknown>;
    warmModels.add(key);
    return { pipe, backend, coldRun };
  } catch (err) {
    if (backend === "webgpu") {
      pipelineCache.delete(key);
      detectedBackend = "wasm";
      return loadPipe(task, modelId, false, jobId);
    }
    throw err;
  }
}

function bitmapToRawCanvas(bitmap: ImageBitmap): OffscreenCanvas {
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("OffscreenCanvas 2D context unavailable.");
  ctx.drawImage(bitmap, 0, 0);
  return canvas;
}

async function canvasToBlobUrl(canvas: OffscreenCanvas): Promise<Blob> {
  return canvas.convertToBlob({ type: "image/jpeg", quality: 0.92 });
}

function titleCase(raw: string): string {
  const head = raw.split(",")[0].trim();
  return head.replace(/\b\w/g, (c) => c.toUpperCase());
}

async function blobToRawImage(blob: Blob): Promise<unknown> {
  const { RawImage } = await import("@huggingface/transformers");
  return RawImage.fromBlob(blob);
}

async function runSiglipRoute(
  rawImage: unknown,
  domains: DomainConfig[],
  minSimilarity: number,
  minMargin: number,
  preferWebGPU: boolean,
  jobId: string
): Promise<RoutingOutput> {
  const t0 = performance.now();
  const { pipe, backend, coldRun } = await loadPipe(
    "zero-shot-image-classification",
    MODEL_SPECS.siglip.id,
    preferWebGPU,
    jobId
  );

  const labels: string[] = [];
  const owner = new Map<string, string>();
  for (const d of domains) {
    for (const p of d.prompts) {
      labels.push(p);
      owner.set(p, d.key);
    }
  }
  for (const p of OUTSIDE_DOMAIN_PROMPTS) {
    labels.push(p);
    owner.set(p, "__outside__");
  }

  // Pass bare hypothesis template "{}" to avoid double-wrapping full sentences.
  const raw = (await pipe(rawImage, labels, {
    hypothesis_template: "{}",
  })) as Array<{ label: string; score: number }>;

  const domainScores: Record<string, number> = {};
  let outsideScore = 0;
  for (const d of domains) domainScores[d.key] = 0;
  for (const item of raw) {
    const key = owner.get(item.label) ?? "__outside__";
    if (key === "__outside__") outsideScore = Math.max(outsideScore, item.score);
    else domainScores[key] = Math.max(domainScores[key] ?? 0, item.score);
  }

  const decision = decideRoutingState({
    domainScores,
    outsideScore,
    minSimilarity,
    minMargin,
  });

  const sortedScores: Record<string, number> = {};
  for (const [k, v] of Object.entries(domainScores).sort((a, b) => b[1] - a[1])) {
    sortedScores[k] = Number(v.toFixed(4));
  }

  return {
    category: decision.category,
    score: decision.score,
    scoreKind: "similarity",
    margin: decision.margin,
    state: decision.state,
    rejectionReason: decision.rejectionReason,
    scores: sortedScores,
    outsideScore: Number(outsideScore.toFixed(4)),
    modelId: MODEL_SPECS.siglip.id,
    backend,
    latencyMs: Math.round(performance.now() - t0),
    coldRun,
  };
}

function classPromptFor(domain: DomainConfig, cls: string): string {
  const phrase = cls.replaceAll("_", " ").toLowerCase();
  if (domain.key === "roads") {
    if (cls === "Cracks") return "a photo of cracks in an asphalt road";
    if (cls === "Normal_Roads") return "a photo of a clean normal paved road with no damage";
    if (cls === "Potholes") return "a photo of a pothole in an asphalt road";
    return `a photo of a road with ${phrase}`;
  }
  if (domain.key === "crops") {
    if (cls === "Diseased") return "a photo of a diseased plant leaf with spots, rust, or blight";
    if (cls === "Healthy") return "a photo of a healthy green plant leaf";
    return `a photo of a ${phrase} plant leaf`;
  }
  const article = /^[aeiou]/i.test(phrase) ? "an" : "a";
  return `a photo of ${article} ${phrase}`;
}

async function runSiglipDomain(
  rawImage: unknown,
  domain: DomainConfig,
  preferWebGPU: boolean,
  jobId: string
): Promise<ModelOutput> {
  const t0 = performance.now();
  const { pipe, backend, coldRun } = await loadPipe(
    "zero-shot-image-classification",
    MODEL_SPECS.siglip.id,
    preferWebGPU,
    jobId
  );

  const labelByPrompt = new Map<string, string>();
  const prompts = domain.classes.map((cls) => {
    const prompt = classPromptFor(domain, cls);
    labelByPrompt.set(prompt, cls);
    return prompt;
  });

  // Use bare template "{}" because each prompt is already a complete literal sentence.
  const raw = (await pipe(rawImage, prompts, {
    hypothesis_template: "{}",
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
    modelId: MODEL_SPECS.siglip.id,
    label: topK[0]?.label ?? "Unknown",
    score: topK[0]?.score ?? 0,
    scoreKind: "similarity",
    topK: topK.slice(0, 6),
    backend,
    latencyMs: Math.round(performance.now() - t0),
    coldRun,
    note: domain.experimental
      ? "Experimental zero-shot similarity (not evaluated)."
      : "Independent SigLIP sigmoid similarity (not calibrated probability).",
  };
}

async function runVit(
  rawImage: unknown,
  preferWebGPU: boolean,
  jobId: string
): Promise<ModelOutput> {
  const t0 = performance.now();
  const { pipe, backend, coldRun } = await loadPipe(
    "image-classification",
    MODEL_SPECS.vit.id,
    preferWebGPU,
    jobId
  );
  const raw = (await pipe(rawImage, { top_k: 6 })) as Array<{ label: string; score: number }>;
  const topK: PredictionItem[] = raw.map((item) => ({
    label: titleCase(item.label),
    score: Number(item.score.toFixed(4)),
    scoreKind: "probability" as const,
  }));
  return {
    engine: "hf-vit",
    modelId: MODEL_SPECS.vit.id,
    label: topK[0]?.label ?? "Unknown",
    score: topK[0]?.score ?? 0,
    scoreKind: "probability",
    topK,
    backend,
    latencyMs: Math.round(performance.now() - t0),
    coldRun,
    note: "Uncalibrated ImageNet-1K softmax probability.",
  };
}

async function runDetr(
  rawImage: unknown,
  preferWebGPU: boolean,
  jobId: string
): Promise<ModelOutput> {
  const t0 = performance.now();
  const { pipe, backend, coldRun } = await loadPipe(
    "object-detection",
    MODEL_SPECS.detr.id,
    preferWebGPU,
    jobId
  );
  const raw = (await pipe(rawImage, { threshold: 0.5 })) as Array<{
    label: string;
    score: number;
    box: { xmin: number; ymin: number; xmax: number; ymax: number };
  }>;
  const boxes: DetectedObject[] = raw
    .map((d) => ({ label: d.label, score: Number(d.score.toFixed(4)), box: d.box }))
    .sort((a, b) => b.score - a.score);
  return {
    engine: "hf-detr",
    modelId: MODEL_SPECS.detr.id,
    label: boxes[0] ? titleCase(boxes[0].label) : "None above threshold",
    score: boxes[0]?.score ?? 0,
    scoreKind: "detector_score",
    topK: boxes.slice(0, 6).map((b) => ({
      label: titleCase(b.label),
      score: b.score,
      scoreKind: "detector_score" as const,
    })),
    boxes,
    backend,
    latencyMs: Math.round(performance.now() - t0),
    coldRun,
    note: `${boxes.length} region(s) detected at threshold 0.50.`,
  };
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  if (req.type === "cancel") {
    cancelledJobs.add(req.jobId);
    return;
  }

  const { jobId } = req;
  const isCancelled = () => cancelledJobs.has(jobId);

  try {
    if (req.type === "analyze") {
      const canvas = bitmapToRawCanvas(req.imageBitmap);
      req.imageBitmap.close();
      const blob = await canvasToBlobUrl(canvas);
      const rawImage = await blobToRawImage(blob);

      post({ type: "progress", jobId, stage: "Routing domain (SigLIP-B/16)" });
      const routing = await runSiglipRoute(
        rawImage,
        req.domains,
        req.minSimilarity,
        req.minMargin,
        req.preferWebGPU,
        jobId
      );
      if (isCancelled()) return post({ type: "cancelled", jobId });

      // Always score the highest-ranked domain so the user sees its closest match
      // even when routing flags the image as unsure or outside trained domains.
      const topDomainKey = Object.keys(routing.scores)[0];
      const domain = req.domains.find(
        (d) => d.key === (routing.category !== "outside_domain" ? routing.category : topDomainKey)
      );
      let domainOutput: ModelOutput | null = null;
      if (domain) {
        post({ type: "progress", jobId, stage: `Scoring ${domain.label} labels (SigLIP-B/16)` });
        domainOutput = await runSiglipDomain(rawImage, domain, req.preferWebGPU, jobId);
        if (routing.state === "outside_domain" && domainOutput) {
          domainOutput.note = `Closest ${domain.label} ranking (routing flagged outside trained domains).`;
        }
      }
      if (isCancelled()) return post({ type: "cancelled", jobId });

      post({ type: "progress", jobId, stage: "Running ViT-B/16 (ImageNet-1K)" });
      const vitOutput = await runVit(rawImage, req.preferWebGPU, jobId);
      if (isCancelled()) return post({ type: "cancelled", jobId });

      let detrOutput: ModelOutput | null = null;
      if (req.runDetr) {
        post({ type: "progress", jobId, stage: "Detecting objects (DETR)" });
        detrOutput = await runDetr(rawImage, req.preferWebGPU, jobId);
      }
      if (isCancelled()) return post({ type: "cancelled", jobId });

      post({ type: "analyze_result", jobId, routing, domainOutput, vitOutput, detrOutput });
      return;
    }

    if (req.type === "classify_vit_only") {
      const canvas = bitmapToRawCanvas(req.imageBitmap);
      req.imageBitmap.close();
      const rawImage = await blobToRawImage(await canvasToBlobUrl(canvas));
      const vitOutput = await runVit(rawImage, req.preferWebGPU, jobId);
      if (isCancelled()) return post({ type: "cancelled", jobId });
      post({ type: "vit_result", jobId, vitOutput });
      return;
    }

    if (req.type === "occlusion") {
      const { gridSize, targetClass, mode, domain, preferWebGPU } = req;
      const baseCanvas = bitmapToRawCanvas(req.imageBitmap);
      req.imageBitmap.close();
      const workW = 224;
      const workH = 224;
      const scaled = new OffscreenCanvas(workW, workH);
      const sctx = scaled.getContext("2d");
      if (!sctx) throw new Error("OffscreenCanvas unavailable.");
      sctx.drawImage(baseCanvas, 0, 0, workW, workH);

      const getScore = async (c: OffscreenCanvas): Promise<{ score: number; backend: ComputeBackend }> => {
        const raw = await blobToRawImage(await canvasToBlobUrl(c));
        if (mode === "siglip" && domain) {
          const out = await runSiglipDomain(raw, domain, preferWebGPU, jobId);
          const match = out.topK.find((k) => k.label.toLowerCase() === targetClass.toLowerCase());
          return { score: match?.score ?? 0, backend: out.backend };
        }
        const out = await runVit(raw, preferWebGPU, jobId);
        const match = out.topK.find((k) => k.label.toLowerCase() === targetClass.toLowerCase());
        return { score: match?.score ?? 0, backend: out.backend };
      };

      const base = await getScore(scaled);
      const total = gridSize * gridSize;
      const rawDrops = new Array<number>(total).fill(0);
      const cellW = workW / gridSize;
      const cellH = workH / gridSize;
      const patch = new OffscreenCanvas(workW, workH);
      const pctx = patch.getContext("2d");
      if (!pctx) throw new Error("OffscreenCanvas unavailable.");

      for (let i = 0; i < total; i++) {
        if (isCancelled()) return post({ type: "cancelled", jobId });
        const gx = i % gridSize;
        const gy = Math.floor(i / gridSize);
        pctx.clearRect(0, 0, workW, workH);
        pctx.drawImage(scaled, 0, 0);
        pctx.fillStyle = "#303030";
        pctx.fillRect(gx * cellW, gy * cellH, cellW, cellH);
        const res = await getScore(patch);
        rawDrops[i] = Math.max(0, base.score - res.score);

        const maxD = Math.max(1e-6, ...rawDrops);
        const norm = rawDrops.map((d) => Number((d / maxD).toFixed(3)));
        post({
          type: "occlusion_grid",
          jobId,
          gridSize,
          targetClass,
          scores: norm,
          baseScore: base.score,
          done: i === total - 1,
          backend: base.backend,
        });
      }
    }
  } catch (err) {
    post({ type: "error", jobId, message: (err as Error).message || "Worker inference error." });
  } finally {
    cancelledJobs.delete(jobId);
  }
};
