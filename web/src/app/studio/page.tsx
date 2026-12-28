"use client";

import { Suspense, useCallback, useEffect, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import { motion } from "framer-motion";
import {
  Camera,
  Check,
  Link2,
  Loader2,
  Plus,
  RotateCcw,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { AgentCopilotDrawer } from "@/components/AgentCopilotDrawer";
import { ImageInspector } from "@/components/ImageInspector";
import { buildLocalSpecialistReport } from "@/lib/agentEngine";
import { DEFAULT_DOMAINS, DEFAULT_SETTINGS } from "@/lib/constants";
import { computeSaliencyHeatmap, createThumbnail } from "@/lib/saliency";
import {
  loadDomains,
  loadSettings,
  removeCustomDomain,
  saveCustomDomain,
  saveScanRecord,
  updateScanFeedback,
} from "@/lib/storage";
import { runColabTfjsClassifier } from "@/lib/tfjsBridge";
import type {
  AgentReport,
  AgentTraceStep,
  AppSettings,
  DetectedObject,
  DomainConfig,
  InferenceEngineResult,
  RoutingResult,
} from "@/lib/types";
import {
  arbitratePrimaryPrediction,
  buildGroundedSummary,
  runClipClassClassifier,
  runClipDomainRouter,
  runDetrDetector,
  runVitClassifier,
  type ModelLoadProgress,
} from "@/lib/visionEngine";

interface ActiveScan {
  id: string;
  fileName: string;
  imageSrc: string;
  routing: RoutingResult;
  primary: InferenceEngineResult;
  vitResult: InferenceEngineResult | null;
  clipResult: InferenceEngineResult | null;
  caption?: string;
  detections?: DetectedObject[];
  heatmapDataUrl?: string;
  report: AgentReport;
  trace: AgentTraceStep[];
}

function StudioInner() {
  const searchParams = useSearchParams();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const domainDialogRef = useRef<HTMLDialogElement>(null);
  const urlDialogRef = useRef<HTMLDialogElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const bootedRef = useRef(false);

  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [domains, setDomains] = useState<DomainConfig[]>(DEFAULT_DOMAINS);
  const [pendingSrc, setPendingSrc] = useState<string | null>(null);
  const [pendingName, setPendingName] = useState<string>("image");
  const [running, setRunning] = useState(false);
  const [stageLabel, setStageLabel] = useState("Initializing...");
  const [liveSteps, setLiveSteps] = useState<AgentTraceStep[]>([]);
  const [progress, setProgress] = useState<ModelLoadProgress | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [urlDraft, setUrlDraft] = useState("");
  const [cameraOpen, setCameraOpen] = useState(false);
  const [batchResults, setBatchResults] = useState<
    Array<{ name: string; label: string; domain: string; conf: number }>
  >([]);
  const [activeScan, setActiveScan] = useState<ActiveScan | null>(null);
  const [feedbackSent, setFeedbackSent] = useState<"yes" | "no" | null>(null);
  const [customLabelDraft, setCustomLabelDraft] = useState("");
  const [newDomainName, setNewDomainName] = useState("");
  const [newDomainPrompts, setNewDomainPrompts] = useState("");
  const [newDomainClasses, setNewDomainClasses] = useState("");
  const [dragOver, setDragOver] = useState(false);

  useEffect(() => {
    setSettings(loadSettings());
    setDomains(loadDomains());
  }, []);

  const stopCamera = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    setCameraOpen(false);
  }, []);

  useEffect(() => () => stopCamera(), [stopCamera]);

  const runPipeline = useCallback(async (imageSrc: string, fileName: string) => {
    const currentSettings = loadSettings();
    const activeDomains = loadDomains();

    // IMMEDIATELY show the image under the live emerald scanning beam!
    setPendingSrc(imageSrc);
    setPendingName(fileName);
    setActiveScan(null);
    setRunning(true);
    setErrorMsg(null);
    setFeedbackSent(null);
    setCustomLabelDraft("");
    setProgress(null);

    const trace: AgentTraceStep[] = [];
    const syncStep = (step: AgentTraceStep) => {
      const idx = trace.findIndex((s) => s.id === step.id);
      if (idx >= 0) trace[idx] = step;
      else trace.push(step);
      setLiveSteps([...trace]);
    };

    try {
      setStageLabel("Routing category...");
      syncStep({ id: "route", tool: "router (siglip)", status: "running", detail: "Matching visual domain" });
      const tRoute = performance.now();
      const routing = await runClipDomainRouter(
        imageSrc,
        activeDomains,
        {
          minConfidence: currentSettings.minConfidence,
          minMargin: currentSettings.minMargin,
          preferWebGPU: currentSettings.preferWebGPU,
        },
        (p) => setProgress(p)
      );
      syncStep({
        id: "route",
        tool: "router (siglip)",
        status: "done",
        detail: `${routing.category} (${Math.round(routing.confidence * 100)}%)`,
        durationMs: Math.round(performance.now() - tRoute),
      });

      setStageLabel("Running ViT-1K classifier...");
      syncStep({ id: "vit", tool: "vit-base-1k", status: "running", detail: "Checking 1,000 ImageNet classes" });
      const tVit = performance.now();
      let vitResult: InferenceEngineResult | null = null;
      try {
        vitResult = await runVitClassifier(imageSrc, currentSettings.preferWebGPU, (p) => setProgress(p));
        syncStep({
          id: "vit",
          tool: "vit-base-1k",
          status: "done",
          detail: `${vitResult.label} (${Math.round(vitResult.confidence * 100)}%)`,
          durationMs: Math.round(performance.now() - tVit),
        });
      } catch {
        syncStep({
          id: "vit",
          tool: "vit-base-1k",
          status: "skipped",
          detail: "Unavailable",
          durationMs: Math.round(performance.now() - tVit),
        });
      }

      const domainObj = activeDomains.find((d) => d.key === routing.category);
      let clipResult: InferenceEngineResult | null = null;
      let customTfjs: InferenceEngineResult | null = null;

      if (domainObj) {
        const tCls = performance.now();
        setStageLabel(`Cross-checking ${domainObj.classes.length} labels...`);
        syncStep({
          id: "clip-cls",
          tool: "siglip-b16",
          status: "running",
          detail: `Scoring ${domainObj.classes.length} ${domainObj.label.toLowerCase()} labels`,
        });
        customTfjs = await runColabTfjsClassifier(domainObj.key, imageSrc).catch(() => null);
        if (customTfjs) {
          syncStep({
            id: "tfjs",
            tool: `custom-${domainObj.key}`,
            status: "done",
            detail: `${customTfjs.label} (${Math.round(customTfjs.confidence * 100)}%)`,
            durationMs: Math.round(performance.now() - tCls),
          });
        }
        clipResult = await runClipClassClassifier(imageSrc, domainObj, currentSettings.preferWebGPU, (p) =>
          setProgress(p)
        );
        syncStep({
          id: "clip-cls",
          tool: "siglip-b16",
          status: "done",
          detail: `${clipResult.label.replaceAll("_", " ")} (${Math.round(clipResult.confidence * 100)}%)`,
          durationMs: Math.round(performance.now() - tCls),
        });
      }

      const primary = arbitratePrimaryPrediction({ routing, vit: vitResult, clip: clipResult, customTfjs });

      let detections: DetectedObject[] = [];
      if (currentSettings.autoRunDetr) {
        setStageLabel("Locating objects...");
        syncStep({ id: "detect", tool: "detr-resnet-50", status: "running", detail: "Finding object bounds" });
        const tDet = performance.now();
        try {
          const detRes = await runDetrDetector(imageSrc, currentSettings.preferWebGPU, (p) => setProgress(p));
          detections = detRes.boxes ?? [];
          syncStep({
            id: "detect",
            tool: "detr-resnet-50",
            status: "done",
            detail: `${detections.length} region(s)`,
            durationMs: Math.round(performance.now() - tDet),
          });
        } catch {
          syncStep({
            id: "detect",
            tool: "detr-resnet-50",
            status: "skipped",
            detail: "Unavailable",
            durationMs: Math.round(performance.now() - tDet),
          });
        }
      }

      let heatmapDataUrl: string | undefined;
      if (currentSettings.autoComputeHeatmap) {
        setStageLabel("Rendering attention map...");
        const tSal = performance.now();
        heatmapDataUrl = await computeSaliencyHeatmap(imageSrc, detections);
        syncStep({
          id: "attention",
          tool: "attention",
          status: "done",
          detail: "Overlay ready",
          durationMs: Math.round(performance.now() - tSal),
        });
      }

      const id = `scan-${Date.now()}`;
      const groundedCaption = buildGroundedSummary(primary, routing, detections);
      const initialReport = buildLocalSpecialistReport({
        routing,
        primary,
        detections,
        caption: groundedCaption,
      });

      setActiveScan({
        id,
        fileName,
        imageSrc,
        routing,
        primary,
        vitResult,
        clipResult,
        caption: groundedCaption,
        detections,
        heatmapDataUrl,
        report: initialReport,
        trace: [...trace],
      });
      setRunning(false);
      setProgress(null);

      const thumbnailDataUrl = await createThumbnail(imageSrc).catch(() => imageSrc);
      saveScanRecord({
        id,
        createdAt: new Date().toISOString(),
        fileName,
        thumbnailDataUrl,
        routing,
        primaryResult: primary,
        detections,
        heatmapDataUrl,
        agentReport: initialReport,
        agentTrace: [...trace],
      });
    } catch (err) {
      setErrorMsg((err as Error).message || "Analysis failed.");
      setRunning(false);
      setProgress(null);
    }
  }, []);

  const openCamera = useCallback(async () => {
    setErrorMsg(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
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
        try {
          const parsed = JSON.parse(raw) as { src: string; name: string };
          runPipeline(parsed.src, parsed.name);
        } catch {
          // ignore
        }
      }
      return;
    }
    const sampleKey = searchParams.get("sample");
    if (sampleKey) {
      const match = DEFAULT_DOMAINS.find((d) => d.key === sampleKey);
      if (match?.sampleUrl) {
        bootedRef.current = true;
        runPipeline(match.sampleUrl, `${match.key}.jpg`);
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
          if (f) runPipeline(URL.createObjectURL(f), f.name || "pasted.png");
          break;
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [runPipeline]);

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    if (files.length === 1) {
      await runPipeline(URL.createObjectURL(files[0]), files[0].name);
      return;
    }
    setBatchResults([]);
    for (const f of Array.from(files)) {
      await runPipeline(URL.createObjectURL(f), f.name);
      const latest = JSON.parse(window.localStorage.getItem("aperture_history_v1") || "[]")[0];
      if (latest) {
        setBatchResults((prev) => [
          ...prev,
          {
            name: f.name,
            domain: latest.routing?.category ?? "?",
            label: latest.primaryResult?.label ?? "?",
            conf: latest.primaryResult?.confidence ?? 0,
          },
        ]);
      }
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
    runPipeline(canvas.toDataURL("image/jpeg", 0.92), `capture_${Date.now()}.jpg`);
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
        description: `${classes.length} custom classes`,
        prompts,
        classes,
        color: "#10b981",
        isCustom: true,
      })
    );
    setNewDomainName("");
    setNewDomainPrompts("");
    setNewDomainClasses("");
    domainDialogRef.current?.close();
  };

  const submitFeedback = (isCorrect: boolean) => {
    if (!activeScan) return;
    updateScanFeedback(activeScan.id, {
      isCorrect,
      correctedDomain: activeScan.routing.category,
      correctedLabel: isCorrect ? activeScan.primary.label : customLabelDraft.trim() || undefined,
      updatedAt: new Date().toISOString(),
    });
    setFeedbackSent(isCorrect ? "yes" : "no");
  };

  const showWorkspace = Boolean(activeScan || (running && pendingSrc));

  return (
    <div
      className="mx-auto max-w-6xl px-4 py-8 sm:px-6"
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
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

      {/* Top Action Bar */}
      <div className="mb-6 flex flex-wrap items-center justify-between gap-3 no-print">
        <div className="flex items-center gap-3">
          <h1 className="text-xl font-semibold tracking-tight">Analyze</h1>
          {running && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-medium text-[var(--signal)]">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" aria-hidden="true" />
              Scanning
            </span>
          )}
        </div>
        <div className="flex items-center gap-2 text-xs">
          <button
            type="button"
            onClick={openCamera}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--line)] px-3 py-1.5 text-[var(--muted)] hover:text-[var(--ink)] hover:border-emerald-500/40 transition-colors"
          >
            <Camera className="h-3.5 w-3.5" aria-hidden="true" />
            Camera
          </button>
          <button
            type="button"
            onClick={() => urlDialogRef.current?.showModal()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--line)] px-3 py-1.5 text-[var(--muted)] hover:text-[var(--ink)] hover:border-emerald-500/40 transition-colors"
          >
            <Link2 className="h-3.5 w-3.5" aria-hidden="true" />
            URL
          </button>
          <button
            type="button"
            onClick={() => domainDialogRef.current?.showModal()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--line)] px-3 py-1.5 text-[var(--muted)] hover:text-[var(--ink)] hover:border-emerald-500/40 transition-colors"
          >
            <Plus className="h-3.5 w-3.5" aria-hidden="true" />
            Custom domain
          </button>
          {showWorkspace && (
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--primary)] px-3 py-1.5 font-semibold text-[var(--primary-ink)] hover:brightness-110 transition"
            >
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
              New image
            </button>
          )}
        </div>
      </div>

      {cameraOpen && (
        <div className="mb-6 rounded-xl border border-emerald-500/35 bg-[var(--surface)] p-4">
          <div className="mb-3 flex items-center justify-between text-xs font-medium">
            <span>Camera</span>
            <button type="button" onClick={stopCamera} aria-label="Close camera" className="text-[var(--muted)] hover:text-[var(--ink)]">
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
          <video ref={videoRef} playsInline muted className="w-full max-h-80 rounded-lg bg-black object-contain" />
          <div className="mt-3 flex justify-end">
            <button type="button" onClick={captureFrame} className="rounded-lg bg-[var(--primary)] px-4 py-1.5 text-xs font-semibold text-[var(--primary-ink)]">
              Capture &amp; scan
            </button>
          </div>
        </div>
      )}

      {errorMsg && (
        <div role="alert" className="mb-6 rounded-xl border border-rose-500/30 bg-rose-500/5 px-4 py-3 text-xs text-rose-400">
          {errorMsg}
        </div>
      )}

      {/* Empty Drop Canvas */}
      {!showWorkspace && (
        <div className="space-y-8">
          <div
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            className={`relative flex min-h-[340px] cursor-pointer flex-col items-center justify-center overflow-hidden rounded-2xl border border-dashed px-6 py-16 text-center transition-all ${
              dragOver
                ? "border-emerald-400 bg-emerald-500/10 shadow-[0_0_40px_rgba(16,185,129,0.16)]"
                : "border-[var(--line)] bg-[var(--surface)] hover:border-emerald-500/45"
            }`}
          >
            {dragOver && <div className="scan-beam" />}
            <span className="flex h-11 w-11 items-center justify-center rounded-xl border border-emerald-500/30 bg-emerald-500/10 text-[var(--signal)]">
              <Upload className="h-5 w-5" aria-hidden="true" />
            </span>
            <p className="mt-4 text-sm font-medium text-[var(--ink)]">
              Drop an image, paste with Cmd/Ctrl+V, or select multiple files
            </p>
            <p className="mt-1 text-xs text-[var(--muted)]">
              1,000+ everyday subjects · Live scan beam · Interactive Agent Q&amp;A
            </p>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {DEFAULT_DOMAINS.map((d) => (
              <button
                key={d.key}
                type="button"
                onClick={() => d.sampleUrl && runPipeline(d.sampleUrl, `${d.key}.jpg`)}
                className="group text-left"
              >
                <div className="relative aspect-[4/3] overflow-hidden rounded-xl border border-[var(--line)] bg-[var(--subtle)] group-hover:border-emerald-500/50 transition-colors">
                  {d.sampleUrl && (
                    <img
                      src={d.sampleUrl}
                      alt={`${d.label} sample`}
                      className="h-full w-full object-cover transition-transform duration-500 group-hover:scale-[1.04]"
                    />
                  )}
                  <span className="pointer-events-none absolute inset-x-0 bottom-0 h-[2px] bg-emerald-400 scale-x-0 group-hover:scale-x-100 origin-left transition-transform duration-300" />
                </div>
                <span className="mt-1.5 block text-xs font-medium text-[var(--muted)] group-hover:text-[var(--signal)] transition-colors">
                  {d.label}
                </span>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* LIVE WORKSPACE: Shows Image IMMEDIATELY with Green Scan Beam During Loading! */}
      {showWorkspace && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-7 items-start">
          {/* Left Column: Scanning / Interactive Wipe Canvas */}
          <div className="lg:col-span-7 space-y-4">
            <ImageInspector
              imageSrc={activeScan?.imageSrc ?? pendingSrc!}
              heatmapDataUrl={activeScan?.heatmapDataUrl}
              detections={activeScan?.detections}
              altText={activeScan?.fileName ?? pendingName}
              scanning={running}
              scanStatus={progress?.file ? `Loading ${progress.file}` : stageLabel}
              scanProgress={typeof progress?.progress === "number" ? progress.progress : null}
            />

            {/* Scene caption + object chips */}
            {activeScan && (
              <div className="space-y-2.5 pt-1">
                {activeScan.caption && (
                  <p className="text-sm text-[var(--ink)]/90 leading-relaxed">
                    &ldquo;{activeScan.caption}&rdquo;
                  </p>
                )}
                {activeScan.detections && activeScan.detections.length > 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    {activeScan.detections.map((d, i) => (
                      <span
                        key={`${d.label}-${i}`}
                        className="rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[11px] text-[var(--signal)]"
                      >
                        {d.label} {Math.round(d.score * 100)}%
                      </span>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Quick Sample Switcher */}
            <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-[var(--line)] text-xs no-print">
              <span className="text-[var(--muted)]">Quick switch:</span>
              {DEFAULT_DOMAINS.map((d) => (
                <button
                  key={d.key}
                  type="button"
                  disabled={running}
                  onClick={() => d.sampleUrl && runPipeline(d.sampleUrl, `${d.key}.jpg`)}
                  className="rounded-md border border-[var(--line)] px-2.5 py-1 text-[11px] text-[var(--muted)] hover:border-emerald-500/45 hover:text-[var(--signal)] transition-colors disabled:opacity-40"
                >
                  {d.label}
                </button>
              ))}
            </div>
          </div>

          {/* Right Column: Live Progress Rail OR Full Result + Always-Open Agent */}
          <aside className="lg:col-span-5 space-y-5">
            {running && !activeScan ? (
              <div className="rounded-2xl border border-emerald-500/30 bg-[var(--surface)] p-5 space-y-4">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 text-sm font-semibold">
                    <Loader2 className="h-4 w-4 animate-spin text-[var(--signal)]" aria-hidden="true" />
                    <span>{stageLabel}</span>
                  </div>
                  {typeof progress?.progress === "number" && (
                    <span className="font-mono text-xs tabular-nums text-[var(--signal)]">
                      {Math.round(progress.progress)}%
                    </span>
                  )}
                </div>

                <div className="h-1.5 w-full rounded-full overflow-hidden loading-line-indeterminate">
                  {typeof progress?.progress === "number" && (
                    <div
                      className="relative z-10 h-full bg-emerald-400 shadow-[0_0_10px_#34d399] transition-all duration-200"
                      style={{ width: `${Math.max(5, Math.round(progress.progress))}%` }}
                    />
                  )}
                </div>

                <ol className="space-y-2.5 pt-2 text-xs">
                  {liveSteps.map((step) => (
                    <li key={step.id} className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2.5 min-w-0">
                        {step.status === "running" ? (
                          <span className="h-2 w-2 rounded-full bg-emerald-400 animate-pulse shrink-0" />
                        ) : (
                          <Check className="h-3.5 w-3.5 text-[var(--signal)] shrink-0" aria-hidden="true" />
                        )}
                        <div className="min-w-0">
                          <span className="font-mono text-[var(--ink)]">{step.tool}</span>
                          <span className="ml-2 text-[var(--muted)] truncate">{step.detail}</span>
                        </div>
                      </div>
                      {typeof step.durationMs === "number" && (
                        <span className="font-mono text-[11px] tabular-nums text-[var(--muted)]">
                          {step.durationMs}ms
                        </span>
                      )}
                    </li>
                  ))}
                </ol>
              </div>
            ) : (
              activeScan && (
                <>
                  {/* Result Summary Card */}
                  <div className="rounded-2xl border border-[var(--line)] bg-[var(--surface)] p-5 space-y-4">
                    <div className="flex items-start justify-between gap-3">
                      <div>
                        <span className="inline-block rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--signal)]">
                          {activeScan.routing.category}
                        </span>
                        <h2 className="mt-2 text-2xl font-semibold tracking-tight leading-tight">
                          {activeScan.primary.label.replaceAll("_", " ")}
                        </h2>
                        {activeScan.primary.note && (
                          <p className="mt-1 text-xs text-[var(--muted)]">{activeScan.primary.note}</p>
                        )}
                      </div>
                      <div className="text-right shrink-0">
                        <div className="font-mono text-2xl font-semibold tabular-nums text-[var(--signal)]">
                          {(activeScan.primary.confidence * 100).toFixed(1)}%
                        </div>
                        <div className="font-mono text-[10px] tabular-nums text-[var(--muted)]">
                          {activeScan.primary.latencyMs}ms
                        </div>
                      </div>
                    </div>

                    {/* Dual-Model Cross-Check */}
                    {(activeScan.vitResult || activeScan.clipResult) && (
                      <div className="grid grid-cols-2 gap-2 border-t border-[var(--line)] pt-3 text-xs">
                        {activeScan.vitResult && (
                          <div className="rounded-lg bg-[var(--bg)]/60 border border-[var(--line)] px-3 py-2">
                            <div className="text-[10px] text-[var(--muted)]">ViT-1K</div>
                            <div className="font-medium truncate">{activeScan.vitResult.label}</div>
                            <div className="font-mono text-[11px] tabular-nums text-[var(--signal)]">
                              {(activeScan.vitResult.confidence * 100).toFixed(1)}%
                            </div>
                          </div>
                        )}
                        {activeScan.clipResult && (
                          <div className="rounded-lg bg-[var(--bg)]/60 border border-[var(--line)] px-3 py-2">
                            <div className="text-[10px] text-[var(--muted)]">SigLIP-B/16</div>
                            <div className="font-medium truncate">
                              {activeScan.clipResult.label.replaceAll("_", " ")}
                            </div>
                            <div className="font-mono text-[11px] tabular-nums text-[var(--signal)]">
                              {(activeScan.clipResult.confidence * 100).toFixed(1)}%
                            </div>
                          </div>
                        )}
                      </div>
                    )}

                    {/* Animated Emerald Confidence Bars */}
                    <div className="space-y-2 border-t border-[var(--line)] pt-3">
                      {activeScan.primary.topK.slice(0, 5).map((item, idx) => (
                        <div key={`${item.label}-${idx}`} className="space-y-1">
                          <div className="flex justify-between text-xs">
                            <span className={idx === 0 ? "text-[var(--ink)] font-medium" : "text-[var(--muted)]"}>
                              {item.label.replaceAll("_", " ")}
                            </span>
                            <span className="font-mono tabular-nums text-[var(--muted)]">
                              {(item.score * 100).toFixed(1)}%
                            </span>
                          </div>
                          <div className="h-[4px] w-full rounded-full bg-[var(--subtle)] overflow-hidden">
                            <motion.div
                              initial={{ width: 0 }}
                              animate={{ width: `${Math.max(2, item.score * 100)}%` }}
                              transition={{ duration: 0.45, delay: idx * 0.04 }}
                              className="h-full rounded-full bg-[var(--bar)]"
                              style={{ opacity: idx === 0 ? 1 : 0.42 }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Always-Open Interactive Agent Panel */}
                  <AgentCopilotDrawer
                    fileName={activeScan.fileName}
                    routing={activeScan.routing}
                    primary={activeScan.primary}
                    detections={activeScan.detections}
                    caption={activeScan.caption}
                    trace={activeScan.trace}
                    report={activeScan.report}
                    settings={settings}
                  />

                  {/* Feedback */}
                  <div className="rounded-xl border border-[var(--line)] bg-[var(--surface)] px-4 py-3 text-xs no-print">
                    {feedbackSent ? (
                      <div className="flex items-center justify-between text-[var(--muted)]">
                        <span>{feedbackSent === "yes" ? "Marked accurate." : "Correction saved to Archive."}</span>
                        <button type="button" onClick={() => setFeedbackSent(null)} className="inline-flex items-center gap-1 hover:text-[var(--ink)]">
                          <RotateCcw className="h-3 w-3" aria-hidden="true" /> Undo
                        </button>
                      </div>
                    ) : (
                      <div className="space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="text-[var(--muted)]">Was this accurate?</span>
                          <div className="flex items-center gap-3">
                            <button type="button" onClick={() => submitFeedback(true)} className="font-medium text-[var(--signal)] hover:underline">
                              Yes
                            </button>
                            <button type="button" onClick={() => submitFeedback(false)} className="text-[var(--muted)] hover:text-[var(--ink)]">
                              No
                            </button>
                          </div>
                        </div>
                        <input
                          type="text"
                          value={customLabelDraft}
                          onChange={(e) => setCustomLabelDraft(e.target.value)}
                          placeholder="Optional corrected label"
                          aria-label="Optional corrected label"
                          className="w-full rounded-lg border border-[var(--line)] bg-[var(--bg)] px-2.5 py-1.5 text-[11px] placeholder:text-[var(--muted)]"
                        />
                      </div>
                    )}
                  </div>
                </>
              )
            )}
          </aside>
        </div>
      )}

      {batchResults.length > 0 && (
        <div className="mt-10 border-t border-[var(--line)] pt-6">
          <h2 className="mb-3 text-xs font-medium text-[var(--muted)]">Batch results ({batchResults.length})</h2>
          <div className="table-wrapper" tabIndex={0} role="region" aria-label="Batch results">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[var(--line)] text-[var(--muted)]">
                <tr>
                  <th scope="col" className="py-2 pr-4 font-medium">File</th>
                  <th scope="col" className="py-2 pr-4 font-medium">Domain</th>
                  <th scope="col" className="py-2 pr-4 font-medium">Label</th>
                  <th scope="col" className="py-2 font-medium text-right">Confidence</th>
                </tr>
              </thead>
              <tbody>
                {batchResults.map((b, i) => (
                  <tr key={`${b.name}-${i}`} className="border-b border-[var(--line)]/50">
                    <td className="py-2.5 pr-4 font-mono">{b.name}</td>
                    <td className="py-2.5 pr-4 capitalize text-[var(--muted)]">{b.domain}</td>
                    <td className="py-2.5 pr-4">{b.label.replaceAll("_", " ")}</td>
                    <td className="py-2.5 font-mono tabular-nums text-right text-[var(--signal)]">
                      {(b.conf * 100).toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* URL Dialog */}
      <dialog ref={urlDialogRef} aria-labelledby="url-dialog-title" className="m-auto w-full max-w-md rounded-2xl border border-[var(--line)] bg-[var(--surface)] p-5 text-[var(--ink)]">
        <h2 id="url-dialog-title" className="text-sm font-semibold mb-3">Analyze from URL</h2>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (urlDraft.trim()) {
              urlDialogRef.current?.close();
              runPipeline(urlDraft.trim(), urlDraft.trim());
              setUrlDraft("");
            }
          }}
          className="space-y-3"
        >
          <label htmlFor="modal-url-input" className="visually-hidden">Image URL</label>
          <input id="modal-url-input" type="url" required autoFocus value={urlDraft} onChange={(e) => setUrlDraft(e.target.value)} placeholder="https://example.com/photo.jpg" className="w-full rounded-lg border border-[var(--line)] bg-[var(--bg)] px-3 py-2 text-xs" />
          <div className="flex justify-end gap-2">
            <button type="button" onClick={() => urlDialogRef.current?.close()} className="rounded-lg border border-[var(--line)] px-3 py-1.5 text-xs">Cancel</button>
            <button type="submit" className="rounded-lg bg-[var(--primary)] px-3 py-1.5 text-xs font-semibold text-[var(--primary-ink)]">Analyze</button>
          </div>
        </form>
      </dialog>

      {/* Custom Domain Dialog */}
      <dialog ref={domainDialogRef} aria-labelledby="custom-domain-title" className="m-auto w-full max-w-md rounded-2xl border border-[var(--line)] bg-[var(--surface)] p-5 text-[var(--ink)]">
        <div className="flex items-center justify-between mb-3">
          <h2 id="custom-domain-title" className="text-sm font-semibold">Custom domain</h2>
          <button type="button" onClick={() => domainDialogRef.current?.close()} aria-label="Close" className="text-[var(--muted)] hover:text-[var(--ink)]">
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
        <p className="text-xs text-[var(--muted)] mb-4">Define a custom category and labels for zero-shot recognition.</p>
        <form onSubmit={handleAddCustomDomain} className="space-y-3">
          <input required autoFocus value={newDomainName} onChange={(e) => setNewDomainName(e.target.value)} placeholder="Name (e.g. Minerals)" aria-label="Domain name" className="w-full rounded-lg border border-[var(--line)] bg-[var(--bg)] px-3 py-2 text-xs" />
          <input required value={newDomainPrompts} onChange={(e) => setNewDomainPrompts(e.target.value)} placeholder="Routing prompts, comma-separated" aria-label="Routing prompts" className="w-full rounded-lg border border-[var(--line)] bg-[var(--bg)] px-3 py-2 text-xs" />
          <input required value={newDomainClasses} onChange={(e) => setNewDomainClasses(e.target.value)} placeholder="Classes (at least 2), comma-separated" aria-label="Classes" className="w-full rounded-lg border border-[var(--line)] bg-[var(--bg)] px-3 py-2 text-xs" />
          <div className="flex justify-end gap-2 pt-1">
            <button type="button" onClick={() => domainDialogRef.current?.close()} className="rounded-lg border border-[var(--line)] px-3 py-1.5 text-xs">Cancel</button>
            <button type="submit" className="rounded-lg bg-[var(--primary)] px-3 py-1.5 text-xs font-semibold text-[var(--primary-ink)]">Add</button>
          </div>
        </form>
        {domains.some((d) => d.isCustom) && (
          <ul className="mt-4 border-t border-[var(--line)] pt-3 space-y-1.5 text-xs">
            {domains.filter((d) => d.isCustom).map((d) => (
              <li key={d.key} className="flex items-center justify-between">
                <span className="truncate"><span className="font-medium">{d.label}</span> <span className="text-[var(--muted)]">· {d.classes.join(", ")}</span></span>
                <button type="button" onClick={() => setDomains(removeCustomDomain(d.key))} aria-label={`Remove ${d.label}`} className="text-[var(--muted)] hover:text-rose-400">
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

export default function StudioPage() {
  return (
    <Suspense fallback={<div className="mx-auto max-w-6xl px-4 py-12 text-xs text-[var(--muted)]">Loading...</div>}>
      <StudioInner />
    </Suspense>
  );
}
