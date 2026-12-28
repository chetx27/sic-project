"use client";

import type { InferenceEngineResult } from "./types";

interface LoadedTfjsModel {
  model: import("@tensorflow/tfjs").LayersModel;
  classNames: string[];
  imageSize: [number, number];
  source: string;
}

const modelMemoryCache = new Map<string, LoadedTfjsModel>();

export async function probeHostedTfjsModels(
  categories: string[] = ["animals", "crops", "fruits", "roads"]
): Promise<Record<string, boolean>> {
  const status: Record<string, boolean> = {};
  await Promise.all(
    categories.map(async (cat) => {
      if (modelMemoryCache.has(cat)) {
        status[cat] = true;
        return;
      }
      try {
        const res = await fetch(`/models/${cat}/model.json`, { method: "HEAD" });
        status[cat] = res.ok;
      } catch {
        status[cat] = false;
      }
    })
  );
  return status;
}

/**
 * Loads a Colab-exported TensorFlow.js model directly from user-selected files
 * (`model.json`, `.bin` weight shards, and `labels.json`) into browser memory.
 */
export async function loadTfjsFromUploadedFiles(
  category: string,
  files: FileList | File[]
): Promise<{ classNames: string[]; source: string }> {
  const tf = await import("@tensorflow/tfjs");
  const fileArr = Array.from(files);
  const modelFile = fileArr.find((f) => f.name.endsWith("model.json"));
  const labelsFile = fileArr.find((f) => f.name.endsWith("labels.json"));
  const weightFiles = fileArr.filter((f) => f.name.endsWith(".bin"));

  if (!modelFile) {
    throw new Error("Please include `model.json` exported from Google Colab (`tensorflowjs`).");
  }
  if (!labelsFile) {
    throw new Error("Please include `labels.json` (`<category>_labels.json`) alongside `model.json`.");
  }

  const labelsJson = JSON.parse(await labelsFile.text()) as {
    class_names?: string[];
    image_size?: [number, number];
  };
  if (!labelsJson.class_names || labelsJson.class_names.length < 2) {
    throw new Error("Invalid `labels.json`: missing `class_names` array.");
  }

  const model = await tf.loadLayersModel(tf.io.browserFiles([modelFile, ...weightFiles]));
  const imageSize: [number, number] = labelsJson.image_size ?? [224, 224];
  const source = `browser-upload:${modelFile.name}`;
  modelMemoryCache.set(category, {
    model,
    classNames: labelsJson.class_names,
    imageSize,
    source,
  });
  return { classNames: labelsJson.class_names, source };
}

export async function loadHostedTfjsModel(category: string): Promise<LoadedTfjsModel | null> {
  if (modelMemoryCache.has(category)) return modelMemoryCache.get(category) ?? null;
  try {
    const [mRes, lRes] = await Promise.all([
      fetch(`/models/${category}/model.json`, { method: "HEAD" }),
      fetch(`/models/${category}/labels.json`),
    ]);
    if (!mRes.ok || !lRes.ok) return null;
    const labelsJson = (await lRes.json()) as {
      class_names: string[];
      image_size?: [number, number];
    };
    const tf = await import("@tensorflow/tfjs");
    const model = await tf.loadLayersModel(`/models/${category}/model.json`);
    const entry: LoadedTfjsModel = {
      model,
      classNames: labelsJson.class_names,
      imageSize: labelsJson.image_size ?? [224, 224],
      source: `/models/${category}/model.json`,
    };
    modelMemoryCache.set(category, entry);
    return entry;
  } catch {
    return null;
  }
}

export function listLoadedTfjsCategories(): string[] {
  return Array.from(modelMemoryCache.keys());
}

/**
 * Runs a Colab-trained MobileNetV2 TF.js model with EXACT preprocessing match
 * to `src/preprocessing.py::preprocess_for_mobilenetv2` (`[0, 255] -> [-1, 1]`).
 */
export async function runColabTfjsClassifier(
  category: string,
  imageSrc: string
): Promise<InferenceEngineResult | null> {
  const loaded = await loadHostedTfjsModel(category);
  if (!loaded) return null;

  const t0 = performance.now();
  const tf = await import("@tensorflow/tfjs");
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = "anonymous";
    el.onload = () => resolve(el);
    el.onerror = reject;
    el.src = imageSrc;
  });

  const [targetH, targetW] = loaded.imageSize;
  const probs = tf.tidy(() => {
    const raw = tf.browser.fromPixels(img);
    const resized = tf.image.resizeBilinear(raw, [targetH, targetW]);
    const normalized = resized.toFloat().div(127.5).sub(1.0).expandDims(0);
    const out = loaded.model.predict(normalized) as import("@tensorflow/tfjs").Tensor;
    return out.dataSync();
  });

  const ranked = loaded.classNames
    .map((label, idx) => ({
      label,
      score: Number((probs[idx] ?? 0).toFixed(4)),
      scoreKind: "probability" as const,
    }))
    .sort((a, b) => b.score - a.score);

  return {
    engine: "colab-tfjs",
    modelId: `mobilenetv2-${category} (${loaded.source})`,
    label: ranked[0]?.label ?? "Unknown",
    score: ranked[0]?.score ?? 0,
    scoreKind: "probability",
    topK: ranked.slice(0, 6),
    latencyMs: Math.round(performance.now() - t0),
    device: tf.getBackend() === "webgl" ? "webgpu" : "wasm",
    note: "Experimental TF.js loader (Keras 3 export compatibility is unverified; ONNX migration scheduled in Phase 3).",
  };
}
