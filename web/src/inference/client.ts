"use client";

import type { WorkerRequest, WorkerResponse } from "./protocol";

type MessageListener = (msg: WorkerResponse) => void;

class InferenceClient {
  private worker: Worker | null = null;
  private listeners = new Map<string, MessageListener>();

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL("./worker.ts", import.meta.url), {
        type: "module",
      });
      this.worker.onmessage = (e: MessageEvent<WorkerResponse>) => {
        const msg = e.data;
        const cb = this.listeners.get(msg.jobId);
        if (cb) cb(msg);
        if (
          msg.type === "analyze_result" ||
          msg.type === "vit_result" ||
          msg.type === "cancelled" ||
          msg.type === "error" ||
          (msg.type === "occlusion_grid" && msg.done)
        ) {
          this.listeners.delete(msg.jobId);
        }
      };
      this.worker.onerror = (err) => {
        for (const [jobId, cb] of this.listeners.entries()) {
          cb({ type: "error", jobId, message: err.message || "Worker crashed." });
        }
        this.listeners.clear();
      };
    }
    return this.worker;
  }

  run(req: WorkerRequest, onMessage: MessageListener): () => void {
    const worker = this.ensureWorker();
    if (req.type !== "cancel") {
      this.listeners.set(req.jobId, onMessage);
    }
    const transfer: Transferable[] =
      "imageBitmap" in req && req.imageBitmap ? [req.imageBitmap] : [];
    worker.postMessage(req, transfer);
    return () => {
      if (req.type !== "cancel") {
        this.listeners.delete(req.jobId);
        worker.postMessage({ type: "cancel", jobId: req.jobId });
      }
    };
  }

  cancel(jobId: string): void {
    if (!this.worker) return;
    this.listeners.delete(jobId);
    this.worker.postMessage({ type: "cancel", jobId });
  }
}

export const inferenceClient = new InferenceClient();

export async function srcToBitmap(src: string): Promise<{ bitmap: ImageBitmap; width: number; height: number }> {
  const res = await fetch(src);
  if (!res.ok) {
    throw new Error(`Could not fetch image (HTTP ${res.status}; check CORS or URL).`);
  }
  const blob = await res.blob();
  const bitmap = await createImageBitmap(blob);
  return { bitmap, width: bitmap.width, height: bitmap.height };
}
