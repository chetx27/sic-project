"use client";

import { Suspense, useCallback, useEffect, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import { Camera, Link2, Loader2, Plus, Trash2, Upload, X } from "lucide-react";
import { ImageInspector } from "@/components/ImageInspector";
import { DEFAULT_DOMAINS, DEFAULT_SETTINGS } from "@/lib/constants";
import { getDomainDisclaimer, getDomainFact } from "@/lib/domainFacts";
import { createThumbnail } from "@/lib/imageUtils";
import {
  loadDomains,
  loadSettings,
  removeCustomDomain,
  saveCustomDomain,
  saveScanRecord,
  updateScanFeedback,
} from "@/lib/storage";
import type {
  AppSettings,
  DetectedObject,
  DomainConfig,
  InferenceEngineResult,
  PredictionState,
  RoutingResult,
} from "@/lib/types";
import {
  runDetrDetector,
  runSiglipClassClassifier,
  runSiglipDomainRouter,
  runVitClassifier,
  type ModelLoadProgress,
} from "@/lib/visionEngine";

interface ActiveScan {
  id: string;
  fileName: string;
  imageSrc: string;
  isObjectUrl: boolean;
  state: PredictionState;
  routing: RoutingResult | null;
  domainResult: InferenceEngineResult | null;
  vitResult: InferenceEngineResult | null;
  detections: DetectedObject[];
  errorMessage?: string;
}

interface BatchRow {
  name: string;
  state: PredictionState;
  domain: string;
  label: string;
  score: string;
  scoreKind: string;
  error?: string;
}

type PipelineOutcome =
  | { ok: true; scan: ActiveScan }
  | { ok: false; fileName: string; error: string };

function stateLabel(state: PredictionState): string {
  if (state === "accepted") return "Accepted";
  if (state === "unsure") return "Unsure";
  if (state === "outside_domain") return "Outside trained domains";
  return "Failed";
}

function StudioInner() {
  const searchParams = useSearchParams();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const domainDialogRef = useRef<HTMLDialogElement>(null);
  const urlDialogRef = useRef<HTMLDialogElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const activeObjectUrlsRef = useRef<string[]>([]);
  const bootedRef = useRef(false);

  const [domains, setDomains] = useState<DomainConfig[]>(DEFAULT_DOMAINS);
  const [running, setRunning] = useState(false);
  const [stageLabel, setStageLabel] = useState("");
  const [progress, setProgress] = useState<ModelLoadProgress | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [storageWarning, setStorageWarning] = useState<string | null>(null);
  const [urlDraft, setUrlDraft] = useState("");
  const [cameraOpen, setCameraOpen] = useState(false);
  const [batchResults, setBatchResults] = useState<BatchRow[]>([]);
  const [activeScan, setActiveScan] = useState<ActiveScan | null>(null);
  const [feedbackSent, setFeedbackSent] = useState<"yes" | "no" | null>(null);
  const [customLabelDraft, setCustomLabelDraft] = useState("");
  const [newDomainName, setNewDomainName] = useState("");
  const [newDomainPrompts, setNewDomainPrompts] = useState("");
  const [newDomainClasses, setNewDomainClasses] = useState("");

  useEffect(() => {
    setDomains(loadDomains());
    return () => {
      for (const u of activeObjectUrlsRef.current) {
        URL.revokeObjectURL(u);
      }
      activeObjectUrlsRef.current = [];
    };
  }, []);

  const stopCamera = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    setCameraOpen(false);
  }, []);

  useEffect(() => () => stopCamera(), [stopCamera]);

  const runPipeline = useCallback(
    async (imageSrc: string, fileName: string, isObjectUrl = false): Promise<PipelineOutcome> => {
      let currentSettings: AppSettings = DEFAULT_SETTINGS;
      let activeDomains: DomainConfig[] = DEFAULT_DOMAINS;
      try {
        currentSettings = loadSettings();
        activeDomains = loadDomains();
      } catch (err) {
        const msg = `Could not read saved settings: ${(err as Error).message}`;
        setErrorMsg(msg);
        return { ok: false, fileName, error: msg };
      }

      setRunning(true);
      setErrorMsg(null);
      setStorageWarning(null);
      setFeedbackSent(null);
      setCustomLabelDraft("");
      setProgress(null);

      try {
        setStageLabel("Routing with SigLIP-B/16");
        const routing = await runSiglipDomainRouter(
          imageSrc,
          activeDomains,
          {
            minSimilarity: currentSettings.minSimilarity,
            minMargin: currentSettings.minMargin,
            preferWebGPU: currentSettings.preferWebGPU,
          },
          (p) => setProgress(p)
        );

        let domainResult: InferenceEngineResult | null = null;
        if (routing.state === "accepted" || routing.state === "unsure") {
          const domainObj = activeDomains.find((d) => d.key === routing.category);
          if (domainObj) {
            setStageLabel(`Scoring ${domainObj.classes.length} ${domainObj.label} labels with SigLIP`);
            domainResult = await runSiglipClassClassifier(
              imageSrc,
              domainObj,
              currentSettings.preferWebGPU,
              (p) => setProgress(p)
            );
          }
        }

        // Run ViT-1K independently (never compared numerically against SigLIP sigmoids).
        setStageLabel("Running ImageNet-1K ViT-B/16");
        const vitResult = await runVitClassifier(
          imageSrc,
          currentSettings.preferWebGPU,
          (p) => setProgress(p)
        );

        let detections: DetectedObject[] = [];
        if (currentSettings.autoRunDetr) {
          setStageLabel("Running DETR object detection");
          const detRes = await runDetrDetector(
            imageSrc,
            currentSettings.preferWebGPU,
            (p) => setProgress(p)
          );
          detections = detRes.boxes ?? [];
        }

        const id = `scan-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
        const scan: ActiveScan = {
          id,
          fileName,
          imageSrc,
          isObjectUrl,
          state: routing.state,
          routing,
          domainResult,
          vitResult,
          detections,
        };
        setActiveScan(scan);

        try {
          const thumbnailDataUrl = await createThumbnail(imageSrc);
          saveScanRecord({
            id,
            createdAt: new Date().toISOString(),
            fileName,
            thumbnailDataUrl,
            state: routing.state,
            routing,
            primaryResult: domainResult,
            secondaryResult: vitResult,
            detections,
          });
        } catch (storageErr) {
          setStorageWarning(`Could not save scan to history: ${(storageErr as Error).message}`);
        }

        return { ok: true, scan };
      } catch (err) {
        const message = (err as Error).message || "Inference failed.";
        setErrorMsg(message);
        setActiveScan({
          id: `failed-${Date.now()}`,
          fileName,
          imageSrc,
          isObjectUrl,
          state: "failed",
          routing: null,
          domainResult: null,
          vitResult: null,
          detections: [],
          errorMessage: message,
        });
        return { ok: false, fileName, error: message };
      } finally {
        setRunning(false);
        setStageLabel("");
        setProgress(null);
      }
    },
    []
  );

  const trackAndRunFile = useCallback(
    async (file: File): Promise<PipelineOutcome> => {
      const objectUrl = URL.createObjectURL(file);
      activeObjectUrlsRef.current.push(objectUrl);
      return runPipeline(objectUrl, file.name, true);
    },
    [runPipeline]
  );

  const openCamera = useCallback(async () => {
    setErrorMsg(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
      });
      streamRef.current = stream;
      setCameraOpen(true);
      requestAnimationFrame(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.play();
        }
      });
    } catch (err) {
      setErrorMsg(`Camera unavailable: ${(err as Error).message}`);
    }
  }, []);

  useEffect(() => {
    if (bootedRef.current) return;
    if (searchParams.get("camera") === "1") {
      bootedRef.current = true;
      openCamera();
      return;
    }
    if (searchParams.get("pending") === "1") {
      bootedRef.current = true;
      const raw = sessionStorage.getItem("aperture_pending_image");
      sessionStorage.removeItem("aperture_pending_image");
      if (raw) {
        const parsed = JSON.parse(raw) as { src: string; name: string };
        runPipeline(parsed.src, parsed.name, false);
      }
      return;
    }
    const sampleKey = searchParams.get("sample");
    if (sampleKey) {
      const match = DEFAULT_DOMAINS.find((d) => d.key === sampleKey);
      if (match?.sampleUrl) {
        bootedRef.current = true;
        runPipeline(match.sampleUrl, `${match.key}.jpg`, false);
      }
    }
  }, [searchParams, runPipeline, openCamera]);

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT") return;
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const f = item.getAsFile();
          if (f) trackAndRunFile(f);
          break;
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [trackAndRunFile]);

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    if (files.length === 1) {
      await trackAndRunFile(files[0]);
      return;
    }
    // Fixed batch loop: records each run's actual returned outcome (never reads localStorage[0]).
    const rows: BatchRow[] = [];
    setBatchResults([]);
    for (const f of Array.from(files)) {
      const outcome = await trackAndRunFile(f);
      if (outcome.ok) {
        const { scan } = outcome;
        rows.push({
          name: f.name,
          state: scan.state,
          domain: scan.routing?.category ?? "-",
          label: scan.domainResult?.label ?? "-",
          score: scan.domainResult ? scan.domainResult.score.toFixed(3) : "-",
          scoreKind: scan.domainResult?.scoreKind ?? "-",
        });
      } else {
        rows.push({
          name: f.name,
          state: "failed",
          domain: "-",
          label: "-",
          score: "-",
          scoreKind: "-",
          error: outcome.error,
        });
      }
      setBatchResults([...rows]);
    }
  };

  const captureFrame = () => {
    if (!videoRef.current) return;
    const v = videoRef.current;
    const canvas = document.createElement("canvas");
    canvas.width = v.videoWidth || 640;
    canvas.height = v.videoHeight || 480;
    canvas.getContext("2d")?.drawImage(v, 0, 0);
    stopCamera();
    runPipeline(canvas.toDataURL("image/jpeg", 0.92), `capture_${Date.now()}.jpg`, false);
  };

  const handleAddCustomDomain = (e: React.FormEvent) => {
    e.preventDefault();
    const key = newDomainName.trim().toLowerCase().replaceAll(/[^a-z0-9_]+/g, "_");
    const prompts = newDomainPrompts.split(",").map((s) => s.trim()).filter(Boolean);
    const classes = newDomainClasses.split(",").map((s) => s.trim()).filter(Boolean);
    if (!key || prompts.length === 0 || classes.length < 2) return;
    setDomains(
      saveCustomDomain({
        key,
        label: newDomainName.trim(),
        description: "Experimental custom domain (not evaluated).",
        prompts,
        classes,
        isCustom: true,
        experimental: true,
      })
    );
    setNewDomainName("");
    setNewDomainPrompts("");
    setNewDomainClasses("");
    domainDialogRef.current?.close();
  };

  const submitFeedback = (isCorrect: boolean) => {
    if (!activeScan) return;
    try {
      updateScanFeedback(activeScan.id, {
        isCorrect,
        correctedDomain: activeScan.routing?.category,
        correctedLabel: isCorrect
          ? activeScan.domainResult?.label
          : customLabelDraft.trim() || undefined,
        updatedAt: new Date().toISOString(),
      });
      setFeedbackSent(isCorrect ? "yes" : "no");
    } catch (err) {
      setStorageWarning(`Could not save feedback: ${(err as Error).message}`);
    }
  };

  const activeFact =
    activeScan?.state === "accepted" && activeScan.routing
      ? getDomainFact(activeScan.routing.category)
      : null;
  const activeDisclaimer =
    activeScan?.routing ? getDomainDisclaimer(activeScan.routing.category) : null;

  return (
    <div
      className="mx-auto max-w-6xl px-4 py-8 sm:px-6 space-y-6"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        handleFiles(e.dataTransfer.files);
      }}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        multiple
        onChange={(e) => handleFiles(e.target.files)}
        className="hidden"
      />

      <div className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="text-xl font-semibold tracking-tight">Inspect</h1>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <button
            type="button"
            onClick={openCamera}
            className="inline-flex items-center gap-1.5 rounded-[2px] border border-[var(--line)] px-3 py-1.5 hover:border-[var(--ink)]"
          >
            <Camera className="h-3.5 w-3.5" aria-hidden="true" />
            Camera
          </button>
          <button
            type="button"
            onClick={() => urlDialogRef.current?.showModal()}
            className="inline-flex items-center gap-1.5 rounded-[2px] border border-[var(--line)] px-3 py-1.5 hover:border-[var(--ink)]"
          >
            <Link2 className="h-3.5 w-3.5" aria-hidden="true" />
            URL
          </button>
          <button
            type="button"
            onClick={() => domainDialogRef.current?.showModal()}
            className="inline-flex items-center gap-1.5 rounded-[2px] border border-[var(--line)] px-3 py-1.5 hover:border-[var(--ink)]"
          >
            <Plus className="h-3.5 w-3.5" aria-hidden="true" />
            Custom domain (experimental)
          </button>
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-[2px] bg-[var(--ink)] px-3 py-1.5 font-medium text-[var(--bg)]"
          >
            <Upload className="h-3.5 w-3.5" aria-hidden="true" />
            Open image(s)
          </button>
        </div>
      </div>

      {cameraOpen && (
        <div className="rounded-[2px] border border-[var(--line)] bg-[var(--surface)] p-4 space-y-3">
          <div className="flex items-center justify-between text-xs">
            <span>Camera</span>
            <button type="button" onClick={stopCamera} aria-label="Close camera">
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
          <video ref={videoRef} playsInline muted className="w-full max-h-80 bg-[var(--well)] object-contain" />
          <div className="flex justify-end">
            <button
              type="button"
              onClick={captureFrame}
              className="rounded-[2px] bg-[var(--ink)] px-4 py-1.5 text-xs font-medium text-[var(--bg)]"
            >
              Capture
            </button>
          </div>
        </div>
      )}

      {running && (
        <div
          role="status"
          aria-live="polite"
          className="flex items-center gap-3 rounded-[2px] border border-[var(--line)] bg-[var(--surface)] px-4 py-3 text-xs"
        >
          <Loader2 className="h-4 w-4 animate-spin shrink-0" aria-hidden="true" />
          <div className="flex-1 min-w-0">
            <div>{progress?.file ? `Downloading ${progress.file}` : stageLabel}</div>
            {typeof progress?.progress === "number" && (
              <progress max={100} value={Math.round(progress.progress)} className="mt-1.5 w-full" />
            )}
          </div>
        </div>
      )}

      {errorMsg && (
        <div role="alert" className="rounded-[2px] border border-[var(--pencil)] bg-[var(--surface)] px-4 py-3 text-xs">
          Failed: {errorMsg}
        </div>
      )}

      {storageWarning && (
        <div role="alert" className="rounded-[2px] border border-[var(--safelight)] bg-[var(--surface)] px-4 py-3 text-xs">
          {storageWarning}
        </div>
      )}

      {!activeScan && !running && (
        <div className="space-y-6">
          <div
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                fileRefClick(fileInputRef.current);
              }
            }}
            className="flex min-h-[260px] cursor-pointer flex-col items-center justify-center rounded-[2px] border border-dashed border-[var(--line)] bg-[var(--surface)] p-8 text-center"
          >
            <Upload className="h-5 w-5 text-[var(--muted)]" aria-hidden="true" />
            <p className="mt-3 text-sm font-medium">Drop one or more images, or paste</p>
            <p className="mt-1 text-xs text-[var(--muted)]">
              First run downloads model weights into browser cache.
            </p>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {DEFAULT_DOMAINS.map((d) => (
              <button
                key={d.key}
                type="button"
                onClick={() => d.sampleUrl && runPipeline(d.sampleUrl, `${d.key}.jpg`, false)}
                className="text-left rounded-[2px] border border-[var(--line)] bg-[var(--surface)] overflow-hidden hover:border-[var(--ink)]"
              >
                {d.sampleUrl && (
                  <img src={d.sampleUrl} alt={`${d.label} sample`} className="aspect-[4/3] w-full object-cover bg-[var(--well)]" />
                )}
                <span className="block px-2.5 py-2 text-xs">{d.label}</span>
              </button>
            ))}
          </div>
        </div>
      )}

      {activeScan && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-7 space-y-2">
            <ImageInspector
              imageSrc={activeScan.imageSrc}
              detections={activeScan.detections}
              altText={activeScan.fileName}
            />
            <p className="text-xs text-[var(--muted)] truncate">{activeScan.fileName}</p>
          </div>

          <aside className="lg:col-span-5 space-y-5">
            {/* Explicit 4-state verdict */}
            <section className="rounded-[2px] border border-[var(--line)] bg-[var(--surface)] p-4 space-y-3">
              <div className="flex items-center justify-between text-xs">
                <span
                  className={
                    activeScan.state === "accepted"
                      ? "font-semibold text-[var(--ink)]"
                      : activeScan.state === "failed"
                      ? "font-semibold text-[var(--pencil)]"
                      : "font-semibold text-[var(--safelight)]"
                  }
                >
                  {stateLabel(activeScan.state)}
                </span>
                {activeScan.routing && (
                  <span className="text-[var(--muted)] tabular-nums">
                    {activeScan.routing.backend} · {activeScan.routing.latencyMs} ms
                  </span>
                )}
              </div>

              {activeScan.state === "accepted" && activeScan.domainResult && (
                <div>
                  <div className="text-xs text-[var(--muted)]">
                    Domain: {activeScan.routing?.category}
                  </div>
                  <div className="mt-1 flex items-baseline justify-between gap-2">
                    <h2 className="text-xl font-semibold">
                      {activeScan.domainResult.label.replaceAll("_", " ")}
                    </h2>
                    <span className="text-sm tabular-nums text-[var(--muted)]">
                      similarity {activeScan.domainResult.score.toFixed(3)}
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-[var(--muted)]">
                    {activeScan.domainResult.note}
                  </p>
                </div>
              )}

              {(activeScan.state === "unsure" || activeScan.state === "outside_domain") && (
                <div className="space-y-1 text-xs">
                  <p>{activeScan.routing?.rejectionReason}</p>
                  <p className="text-[var(--muted)]">
                    No single accepted answer is shown. Raw model scores appear separately below for inspection.
                  </p>
                </div>
              )}

              {activeScan.state === "failed" && (
                <p className="text-xs text-[var(--pencil)]">{activeScan.errorMessage}</p>
              )}

              {activeDisclaimer && (
                <p className="border-t border-[var(--line)] pt-2 text-[11px] text-[var(--muted)]">
                  {activeDisclaimer}
                </p>
              )}
            </section>

            {/* SigLIP Similarity Scores (kept separate from ViT softmax) */}
            {activeScan.routing && (
              <section className="rounded-[2px] border border-[var(--line)] bg-[var(--surface)] p-4 space-y-2.5 text-xs">
                <div className="flex items-center justify-between">
                  <h3 className="font-medium">Domain routing (SigLIP sigmoid similarity)</h3>
                  <span className="text-[var(--muted)] tabular-nums">
                    margin {activeScan.routing.margin.toFixed(3)}
                  </span>
                </div>
                <ul className="space-y-1.5">
                  {Object.entries(activeScan.routing.scores).map(([k, v]) => (
                    <li key={k} className="space-y-0.5">
                      <div className="flex justify-between">
                        <span>{k}</span>
                        <span className="tabular-nums text-[var(--muted)]">{v.toFixed(3)}</span>
                      </div>
                      <div className="h-1 bg-[var(--well)]">
                        <div className="h-full bg-[var(--ink)]" style={{ width: `${Math.max(1, v * 100)}%` }} />
                      </div>
                    </li>
                  ))}
                </ul>
              </section>
            )}

            {/* Separate ViT-1K Softmax Scores */}
            {activeScan.vitResult && (
              <section className="rounded-[2px] border border-[var(--line)] bg-[var(--surface)] p-4 space-y-2.5 text-xs">
                <div className="flex items-center justify-between">
                  <h3 className="font-medium">ImageNet-1K ViT-B/16 (softmax probability)</h3>
                  <span className="text-[var(--muted)] tabular-nums">
                    {activeScan.vitResult.latencyMs} ms
                  </span>
                </div>
                <ul className="space-y-1.5">
                  {activeScan.vitResult.topK.slice(0, 5).map((item, idx) => (
                    <li key={`${item.label}-${idx}`} className="flex justify-between">
                      <span className={idx === 0 ? "text-[var(--ink)]" : "text-[var(--muted)]"}>
                        {item.label}
                      </span>
                      <span className="tabular-nums text-[var(--muted)]">
                        {(item.score * 100).toFixed(1)}%
                      </span>
                    </li>
                  ))}
                </ul>
                <p className="text-[11px] text-[var(--muted)]">{activeScan.vitResult.note}</p>
              </section>
            )}

            {/* Cited static fact (only for Accepted predictions) */}
            {activeFact && (
              <section className="rounded-[2px] border border-[var(--line)] bg-[var(--surface)] p-4 space-y-1.5 text-xs">
                <h3 className="font-medium">About this class</h3>
                <p className="text-[var(--muted)] leading-relaxed">{activeFact.body}</p>
                <p className="text-[11px] text-[var(--muted)]">Source: {activeFact.sourceLabel}</p>
              </section>
            )}

            {/* Feedback */}
            <section className="rounded-[2px] border border-[var(--line)] bg-[var(--surface)] p-4 text-xs space-y-2">
              {feedbackSent ? (
                <p className="text-[var(--muted)]">
                  Recorded as {feedbackSent === "yes" ? "accepted" : "corrected"} in Review.
                </p>
              ) : (
                <>
                  <div className="flex items-center justify-between">
                    <span className="text-[var(--muted)]">Record label feedback</span>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() => submitFeedback(true)}
                        className="rounded-[2px] border border-[var(--line)] px-2.5 py-1 hover:border-[var(--ink)]"
                      >
                        Accept
                      </button>
                      <button
                        type="button"
                        onClick={() => submitFeedback(false)}
                        className="rounded-[2px] border border-[var(--pencil)] px-2.5 py-1 text-[var(--pencil)]"
                      >
                        Correct
                      </button>
                    </div>
                  </div>
                  <input
                    type="text"
                    value={customLabelDraft}
                    onChange={(e) => setCustomLabelDraft(e.target.value)}
                    placeholder="Correct label (optional)"
                    aria-label="Correct label"
                    className="w-full rounded-[2px] border border-[var(--line)] bg-[var(--well)] px-2.5 py-1.5 text-xs"
                  />
                </>
              )}
            </section>
          </aside>
        </div>
      )}

      {batchResults.length > 0 && (
        <section className="border-t border-[var(--line)] pt-5">
          <h2 className="mb-3 text-sm font-medium">Batch results ({batchResults.length})</h2>
          <div className="table-wrapper" tabIndex={0} role="region" aria-label="Batch results">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[var(--line)] text-[var(--muted)]">
                <tr>
                  <th scope="col" className="py-2 pr-4 font-medium">File</th>
                  <th scope="col" className="py-2 pr-4 font-medium">State</th>
                  <th scope="col" className="py-2 pr-4 font-medium">Domain</th>
                  <th scope="col" className="py-2 pr-4 font-medium">Label</th>
                  <th scope="col" className="py-2 pr-4 font-medium">Score</th>
                  <th scope="col" className="py-2 font-medium">Scale / Error</th>
                </tr>
              </thead>
              <tbody>
                {batchResults.map((b, i) => (
                  <tr key={`${b.name}-${i}`} className="border-b border-[var(--line)]/60">
                    <td className="py-2 pr-4">{b.name}</td>
                    <td className="py-2 pr-4">{stateLabel(b.state)}</td>
                    <td className="py-2 pr-4">{b.domain}</td>
                    <td className="py-2 pr-4">{b.label}</td>
                    <td className="py-2 pr-4 tabular-nums">{b.score}</td>
                    <td className="py-2 text-[var(--muted)]">{b.error ?? b.scoreKind}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <dialog ref={urlDialogRef} aria-labelledby="url-dialog-title" className="m-auto w-full max-w-md rounded-[6px] border border-[var(--line)] bg-[var(--surface)] p-5 text-[var(--ink)]">
        <h2 id="url-dialog-title" className="text-sm font-semibold mb-2">Open image URL</h2>
        <p className="text-xs text-[var(--muted)] mb-3">
          Remote images must permit cross-origin reads (CORS) for browser canvas and model inspection.
        </p>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (urlDraft.trim()) {
              urlDialogRef.current?.close();
              runPipeline(urlDraft.trim(), urlDraft.trim(), false);
              setUrlDraft("");
            }
          }}
          className="space-y-3"
        >
          <label htmlFor="modal-url-input" className="visually-hidden">Image URL</label>
          <input id="modal-url-input" type="url" required autoFocus value={urlDraft} onChange={(e) => setUrlDraft(e.target.value)} placeholder="https://example.com/photo.jpg" className="w-full rounded-[2px] border border-[var(--line)] bg-[var(--well)] px-3 py-2 text-xs" />
          <div className="flex justify-end gap-2">
            <button type="button" onClick={() => urlDialogRef.current?.close()} className="rounded-[2px] border border-[var(--line)] px-3 py-1.5 text-xs">Cancel</button>
            <button type="submit" className="rounded-[2px] bg-[var(--ink)] px-3 py-1.5 text-xs font-medium text-[var(--bg)]">Open</button>
          </div>
        </form>
      </dialog>

      <dialog ref={domainDialogRef} aria-labelledby="custom-domain-title" className="m-auto w-full max-w-md rounded-[6px] border border-[var(--line)] bg-[var(--surface)] p-5 text-[var(--ink)]">
        <div className="flex items-center justify-between mb-2">
          <h2 id="custom-domain-title" className="text-sm font-semibold">Custom domain (experimental, not evaluated)</h2>
          <button type="button" onClick={() => domainDialogRef.current?.close()} aria-label="Close">
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
        <form onSubmit={handleAddCustomDomain} className="space-y-3 mt-3">
          <input required autoFocus value={newDomainName} onChange={(e) => setNewDomainName(e.target.value)} placeholder="Domain name" aria-label="Domain name" className="w-full rounded-[2px] border border-[var(--line)] bg-[var(--well)] px-3 py-2 text-xs" />
          <input required value={newDomainPrompts} onChange={(e) => setNewDomainPrompts(e.target.value)} placeholder="Routing prompts, comma-separated" aria-label="Routing prompts" className="w-full rounded-[2px] border border-[var(--line)] bg-[var(--well)] px-3 py-2 text-xs" />
          <input required value={newDomainClasses} onChange={(e) => setNewDomainClasses(e.target.value)} placeholder="Classes (at least 2), comma-separated" aria-label="Classes" className="w-full rounded-[2px] border border-[var(--line)] bg-[var(--well)] px-3 py-2 text-xs" />
          <div className="flex justify-end gap-2">
            <button type="button" onClick={() => domainDialogRef.current?.close()} className="rounded-[2px] border border-[var(--line)] px-3 py-1.5 text-xs">Cancel</button>
            <button type="submit" className="rounded-[2px] bg-[var(--ink)] px-3 py-1.5 text-xs font-medium text-[var(--bg)]">Add</button>
          </div>
        </form>
        {domains.some((d) => d.isCustom) && (
          <ul className="mt-4 border-t border-[var(--line)] pt-3 space-y-1.5 text-xs">
            {domains.filter((d) => d.isCustom).map((d) => (
              <li key={d.key} className="flex items-center justify-between">
                <span>{d.label}: {d.classes.join(", ")}</span>
                <button type="button" onClick={() => setDomains(removeCustomDomain(d.key))} aria-label={`Remove ${d.label}`} className="text-[var(--pencil)]">
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </li>
            ))}
          </ul>
        )}
      </dialog>
    </div>
  );
}

function fileRefClick(el: HTMLInputElement | null) {
  el?.click();
}

export default function StudioPage() {
  return (
    <Suspense fallback={<div className="mx-auto max-w-6xl px-4 py-12 text-xs text-[var(--muted)]">Loading...</div>}>
      <StudioInner />
    </Suspense>
  );
}
