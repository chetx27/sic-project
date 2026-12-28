"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { computePixelStats, type PixelStats } from "@/domain/pixelStats";
import { getDomainDisclaimer, getDomainFact } from "@/domain/domainFacts";
import type { PrintRecord } from "@/domain/types";
import { inferenceClient } from "@/inference/client";
import { CORE_DOMAINS, MODEL_SPECS } from "@/inference/registry";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";
import { Button, StateMark } from "@/ui/Primitives";
import { SiteShell, type SiteContext } from "@/features/shell/SiteShell";

const LoupeView = dynamic(() => import("@/features/loupe/LoupeView").then((m) => m.LoupeView), {
  ssr: false,
});

function ClassifyView({ ctx }: { ctx: SiteContext }) {
  const prints = useWorkbenchStore((s) => s.prints);
  const objectUrls = useWorkbenchStore((s) => s.objectUrls);
  const selectedIds = useWorkbenchStore((s) => s.selectedIds);
  const setSelectedIds = useWorkbenchStore((s) => s.setSelectedIds);
  const loupePrintId = useWorkbenchStore((s) => s.loupePrintId);
  const setLoupePrintId = useWorkbenchStore((s) => s.setLoupePrintId);
  const settings = useWorkbenchStore((s) => s.settings);
  const getAllDomains = useWorkbenchStore((s) => s.getAllDomains);

  const activePrint = prints.find((p) => p.id === selectedIds[0]) ?? prints[0] ?? null;
  const activeUrl = activePrint ? (objectUrls[activePrint.id] ?? activePrint.sampleUrl ?? null) : null;
  const loupePrint = prints.find((p) => p.id === loupePrintId) ?? null;

  const [pixels, setPixels] = useState<PixelStats | null>(null);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showOcc, setShowOcc] = useState(true);
  const [compareSplit, setCompareSplit] = useState(100); // % revealing overlay side
  const [brightness, setBrightness] = useState(100);
  const [contrast, setContrast] = useState(100);
  const [blur, setBlur] = useState(0);
  const [occRunning, setOccRunning] = useState(false);
  const [occGrid, setOccGrid] = useState<{
    gridSize: number;
    targetClass: string;
    scores: number[];
    done: boolean;
  } | null>(null);
  const [occError, setOccError] = useState<string | null>(null);
  const cancelOccRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    cancelOccRef.current?.();
    cancelOccRef.current = null;
    setOccGrid(null);
    setOccRunning(false);
    setOccError(null);
    setBrightness(100);
    setContrast(100);
    setBlur(0);
    if (!activeUrl) {
      setPixels(null);
      return;
    }
    let alive = true;
    computePixelStats(activeUrl)
      .then((st) => {
        if (alive) setPixels(st);
      })
      .catch(() => {
        if (alive) setPixels(null);
      });
    return () => {
      alive = false;
    };
  }, [activeUrl]);

  const runOcclusion = async (targetClass: string, mode: "siglip" | "vit") => {
    if (!activeUrl || !activePrint) return;
    cancelOccRef.current?.();
    setOccRunning(true);
    setOccError(null);
    setOccGrid(null);
    setCompareSplit(100);
    try {
      const blob = await (await fetch(activeUrl)).blob();
      const bitmap = await createImageBitmap(blob);
      const domain =
        mode === "siglip" && activePrint.routing
          ? getAllDomains().find((d) => d.key === activePrint.routing!.category)
          : undefined;
      cancelOccRef.current = inferenceClient.run(
        {
          type: "occlusion",
          jobId: `occ-${Date.now()}`,
          imageBitmap: bitmap,
          gridSize: 4,
          targetClass,
          mode,
          domain,
          preferWebGPU: settings.preferWebGPU,
        },
        (msg) => {
          if (msg.type === "occlusion_grid") {
            setOccGrid({
              gridSize: msg.gridSize,
              targetClass: msg.targetClass,
              scores: msg.scores,
              done: msg.done,
            });
            if (msg.done) setOccRunning(false);
          } else if (msg.type === "cancelled") {
            setOccRunning(false);
          } else if (msg.type === "error") {
            setOccError(msg.message);
            setOccRunning(false);
          }
        }
      );
    } catch (err) {
      setOccError((err as Error).message);
      setOccRunning(false);
    }
  };

  const selectSample = (domainKey: string) => {
    const match = prints.find((p) => p.id === `sample-${domainKey}`);
    if (!match) return;
    setSelectedIds([match.id]);
    document.getElementById("stage")?.scrollIntoView({ behavior: "smooth" });
    if (match.state === "idle") ctx.runPrint(match);
  };

  const boxes = activePrint?.detrOutput?.boxes ?? [];
  const natW = activePrint?.width || pixels?.width || 1;
  const natH = activePrint?.height || pixels?.height || 1;
  const hasOverlay = (showBoxes && boxes.length > 0) || Boolean(showOcc && occGrid);
  const imgFilter = `brightness(${brightness}%) contrast(${contrast}%) blur(${blur}px)`;
  const fact =
    activePrint?.state === "accepted" && activePrint.routing
      ? getDomainFact(activePrint.routing.category)
      : null;
  const disclaimer = activePrint?.routing
    ? getDomainDisclaimer(activePrint.routing.category)
    : null;
  const isRunning = activePrint?.state === "running" || Boolean(ctx.jobProgress) || occRunning;

  return (
    <>
      {/* Hero */}
      <section className="border-b border-[var(--line)]">
        <div className="mx-auto max-w-[1440px] px-5 pt-14 pb-12 md:px-10 md:pt-20 md:pb-16 space-y-12">
          <div className="grid grid-cols-1 gap-8 lg:grid-cols-12 items-end">
            <div className="lg:col-span-8 space-y-6">
              <p className="text-[0.9375rem] text-[var(--graphite)]">
                Browser-side computer vision inspection
              </p>
              <h1
                className="display-heading font-semibold text-[var(--paper)]"
                style={{ fontSize: "clamp(2.85rem, 1.5rem + 4.4vw, 5.75rem)" }}
              >
                See what the model sees.
              </h1>
              <p className="editorial-prose text-[1.125rem] md:text-[1.25rem] leading-[1.45] text-[var(--graphite)]">
                Inspect photographs across roads, crops, fruits, and animals right in your browser. Real model inference, separate score scales, interactive masking, and honest uncertainty — zero server uploads.
              </p>
            </div>
            <div className="lg:col-span-4 flex flex-wrap lg:justify-end gap-3">
              <Button variant="paper" className="h-12 px-6 text-[0.9375rem]" onClick={ctx.openFiles}>
                Upload photo
              </Button>
              <Link
                href="/workbench"
                className="inline-flex h-12 items-center justify-center rounded-[2px] border border-[var(--line-strong)] px-6 text-[0.9375rem] text-[var(--paper)] hover:bg-[var(--elevated)] transition-colors"
              >
                Open workbench →
              </Link>
            </div>
          </div>

          {/* 4 Large Interactive Photographic Domain Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {CORE_DOMAINS.map((d, i) => {
              const match = prints.find((p) => p.id === `sample-${d.key}`);
              const isSelected = Boolean(match && activePrint?.id === match.id);
              const thumb = match ? (objectUrls[match.id] ?? d.sampleUrl) : d.sampleUrl;
              return (
                <button
                  key={d.key}
                  type="button"
                  onClick={() => selectSample(d.key)}
                  aria-pressed={isSelected}
                  className={`group card-lift text-left rounded-[2px] border overflow-hidden bg-[var(--panel)] ${
                    isSelected ? "border-[var(--pencil)]" : "border-[var(--line)] hover:border-[var(--line-strong)]"
                  }`}
                >
                  <div className="relative aspect-[4/3] w-full overflow-hidden bg-[var(--well)]">
                    <img
                      src={thumb}
                      alt={`${d.label} example photograph`}
                      className="card-photo h-full w-full object-cover"
                    />
                    <span className="absolute top-3 left-3 bg-[var(--well)]/85 border border-[var(--line)] px-2 py-0.5 text-[0.75rem] text-[var(--paper)] tabular-nums">
                      0{i + 1}
                    </span>
                    {isSelected && (
                      <span
                        aria-hidden="true"
                        className="absolute top-3 right-3 h-2.5 w-2.5 rounded-full bg-[var(--pencil)]"
                      />
                    )}
                  </div>
                  <div className="p-4 space-y-1">
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="text-[1.125rem] font-semibold text-[var(--paper)]">{d.label}</span>
                      <span className="text-[0.8125rem] text-[var(--graphite)] tabular-nums">
                        {d.classes.length} classes
                      </span>
                    </div>
                    <p className="text-[0.875rem] text-[var(--graphite)] line-clamp-1">
                      {d.classes.map((c) => c.replaceAll("_", " ")).join(", ")}
                    </p>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </section>

      {/* Interactive Live Inspection Stage */}
      <section id="stage" className="border-b border-[var(--line)] bg-[var(--panel)]">
        <div className="mx-auto max-w-[1440px] px-5 py-14 md:px-10 md:py-20 space-y-8">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div className="space-y-1">
              <p className="text-[0.875rem] text-[var(--graphite)]">Live browser classifier</p>
              <h2 className="text-[1.75rem] md:text-[2.25rem] font-semibold tracking-tight text-[var(--paper)]">
                {activePrint?.fileName ?? "Select a photo"}
              </h2>
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              {activePrint && (
                <Button variant="paper" className="h-10 px-5 text-[0.875rem]" onClick={() => ctx.runPrint(activePrint)}>
                  {activePrint.state === "idle" ? "Run inspection" : "Re-run inspection"}
                </Button>
              )}
              {activePrint && (
                <Button className="h-10 px-4 text-[0.875rem]" onClick={() => setLoupePrintId(activePrint.id)}>
                  Full-screen loupe
                </Button>
              )}
            </div>
          </div>

          {/* Real Worker Download / Progress Bar */}
          {isRunning && (
            <div role="status" className="border border-[var(--line-strong)] bg-[var(--well)] p-4 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-3 text-[0.9375rem]">
                <span className="text-[var(--paper)]">
                  {occRunning
                    ? `Computing 4×4 occlusion map (${occGrid ? occGrid.scores.filter((s) => s > 0).length : 0}/16)`
                    : ctx.jobProgress?.text ?? "Running local Web Worker inference…"}
                  {typeof ctx.jobProgress?.percent === "number" && !occRunning
                    ? ` · ${Math.round(ctx.jobProgress.percent)}%`
                    : ""}
                </span>
                <Button
                  variant="pencil"
                  size="sm"
                  onClick={() => {
                    if (occRunning) {
                      cancelOccRef.current?.();
                      setOccRunning(false);
                    } else if (ctx.jobProgress) {
                      ctx.cancelJob(ctx.jobProgress.jobId);
                    }
                  }}
                >
                  Cancel
                </Button>
              </div>
              {typeof ctx.jobProgress?.percent === "number" && !occRunning && (
                <div className="h-1 w-full bg-[var(--line)] overflow-hidden">
                  <div
                    className="h-full bg-[var(--paper)] transition-[width] duration-150"
                    style={{ width: `${Math.min(100, Math.max(0, ctx.jobProgress.percent))}%` }}
                  />
                </div>
              )}
            </div>
          )}

          <div className="grid grid-cols-1 gap-10 lg:grid-cols-12 items-start">
            {/* Left Photographic Stage */}
            <div className="lg:col-span-7 space-y-5">
              <div className="relative aspect-[4/3] w-full overflow-hidden rounded-[2px] border border-[var(--line-strong)] bg-[var(--well)] flex items-center justify-center">
                {activeUrl ? (
                  <>
                    <img
                      src={activeUrl}
                      alt={activePrint?.fileName ?? "Inspection photo"}
                      className="max-h-full max-w-full object-contain select-none"
                      style={{ filter: imgFilter }}
                    />

                    {/* Overlay layer clipped by interactive compare slider */}
                    {hasOverlay && (
                      <div
                        className="pointer-events-none absolute inset-0"
                        style={{ clipPath: `inset(0 ${100 - compareSplit}% 0 0)` }}
                      >
                        {showOcc && occGrid && (
                          <div
                            className="absolute inset-0 grid"
                            style={{
                              gridTemplateColumns: `repeat(${occGrid.gridSize}, 1fr)`,
                              gridTemplateRows: `repeat(${occGrid.gridSize}, 1fr)`,
                              opacity: 0.62,
                            }}
                          >
                            {occGrid.scores.map((val, idx) => (
                              <div
                                key={idx}
                                style={{ backgroundColor: `rgba(245, 198, 128, ${val * 0.9})` }}
                              />
                            ))}
                          </div>
                        )}
                        {showBoxes &&
                          boxes.map((b, i) => (
                            <div
                              key={i}
                              className="absolute border-2 border-[var(--paper)]"
                              style={{
                                left: `${(b.box.xmin / natW) * 100}%`,
                                top: `${(b.box.ymin / natH) * 100}%`,
                                width: `${((b.box.xmax - b.box.xmin) / natW) * 100}%`,
                                height: `${((b.box.ymax - b.box.ymin) / natH) * 100}%`,
                              }}
                            >
                              <span className="absolute -top-6 left-0 whitespace-nowrap bg-[var(--well)] border border-[var(--paper)] px-1.5 py-0.5 text-[0.75rem] font-medium text-[var(--paper)] tabular-nums">
                                {b.label} {b.score.toFixed(2)}
                              </span>
                            </div>
                          ))}
                      </div>
                    )}

                    {/* Compare divider hairline */}
                    {hasOverlay && compareSplit > 0 && compareSplit < 100 && (
                      <div
                        aria-hidden="true"
                        className="pointer-events-none absolute inset-y-0 w-[2px] bg-[var(--pencil)]"
                        style={{ left: `${compareSplit}%` }}
                      />
                    )}

                    {/* Honest live scan rule — ONLY visible during real worker execution */}
                    {isRunning && (
                      <div
                        aria-hidden="true"
                        className="aperture-scan pointer-events-none absolute inset-x-0 top-0 h-[2px] bg-[var(--pencil)]"
                      />
                    )}
                  </>
                ) : (
                  <p className="text-[1rem] text-[var(--graphite)]">Upload or click a domain card above.</p>
                )}
              </div>

              {/* Interactive Controls: Overlay toggles, Wipe Compare, Image Preview Dials */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 rounded-[2px] border border-[var(--line)] bg-[var(--surround)] p-4">
                <div className="space-y-3">
                  <div className="text-[0.875rem] font-medium text-[var(--paper)]">Overlays &amp; compare</div>
                  <div className="flex flex-wrap gap-2">
                    {activePrint?.domainOutput && (
                      <Button
                        size="sm"
                        disabled={occRunning}
                        onClick={() => runOcclusion(activePrint.domainOutput!.label, "siglip")}
                      >
                        {occRunning ? "Scanning…" : "Occlusion map"}
                      </Button>
                    )}
                    {boxes.length > 0 && (
                      <Button size="sm" aria-pressed={showBoxes} onClick={() => setShowBoxes((v) => !v)}>
                        {showBoxes ? "Hide boxes" : "Show boxes"} ({boxes.length})
                      </Button>
                    )}
                    {occGrid && (
                      <Button size="sm" aria-pressed={showOcc} onClick={() => setShowOcc((v) => !v)}>
                        {showOcc ? "Hide map" : "Show map"}
                      </Button>
                    )}
                  </div>
                  {hasOverlay && (
                    <label className="block space-y-1 text-[0.8125rem] text-[var(--graphite)]">
                      <span>Before / after wipe ({compareSplit}%)</span>
                      <input
                        type="range"
                        min={0}
                        max={100}
                        value={compareSplit}
                        onChange={(e) => setCompareSplit(Number(e.target.value))}
                        className="lt-range w-full"
                      />
                    </label>
                  )}
                  {occError && <p className="text-[0.8125rem] text-[var(--pencil)]">{occError}</p>}
                  {occGrid && (
                    <p className="text-[0.8125rem] text-[var(--graphite)]">
                      4×4 grey-mask drop explaining <strong className="text-[var(--paper)]">{occGrid.targetClass.replaceAll("_", " ")}</strong>.
                    </p>
                  )}
                </div>

                <div className="space-y-2.5 text-[0.8125rem]">
                  <div className="flex items-center justify-between">
                    <span className="text-[0.875rem] font-medium text-[var(--paper)]">Preview adjustments</span>
                    {(brightness !== 100 || contrast !== 100 || blur !== 0) && (
                      <button
                        type="button"
                        onClick={() => { setBrightness(100); setContrast(100); setBlur(0); }}
                        className="text-[0.75rem] text-[var(--pencil)] hover:underline"
                      >
                        Reset
                      </button>
                    )}
                  </div>
                  <label className="flex items-center gap-3 text-[var(--graphite)]">
                    <span className="w-20">Brightness</span>
                    <input type="range" min={50} max={160} value={brightness} onChange={(e) => setBrightness(Number(e.target.value))} className="lt-range flex-1" />
                    <span className="w-10 text-right tabular-nums">{brightness}%</span>
                  </label>
                  <label className="flex items-center gap-3 text-[var(--graphite)]">
                    <span className="w-20">Contrast</span>
                    <input type="range" min={50} max={160} value={contrast} onChange={(e) => setContrast(Number(e.target.value))} className="lt-range flex-1" />
                    <span className="w-10 text-right tabular-nums">{contrast}%</span>
                  </label>
                  <label className="flex items-center gap-3 text-[var(--graphite)]">
                    <span className="w-20">Blur</span>
                    <input type="range" min={0} max={8} step={0.5} value={blur} onChange={(e) => setBlur(Number(e.target.value))} className="lt-range flex-1" />
                    <span className="w-10 text-right tabular-nums">{blur}px</span>
                  </label>
                </div>
              </div>
            </div>

            {/* Right Bold Evidence Panel */}
            <div className="lg:col-span-5 space-y-6">
              {/* Verdict Block */}
              <div className="border-b border-[var(--line)] pb-6 space-y-3">
                <div className="text-[0.8125rem] text-[var(--graphite)]">Routing verdict</div>
                {activePrint && <StateMark state={activePrint.state} />}
                {activePrint?.routing ? (
                  <>
                    <div className="text-[2rem] font-semibold tracking-tight text-[var(--paper)] capitalize">
                      {activePrint.routing.category.replaceAll("_", " ")}
                    </div>
                    <p className="text-[0.9375rem] text-[var(--graphite)] tabular-nums">
                      Similarity {activePrint.routing.score.toFixed(3)} · Margin {activePrint.routing.margin.toFixed(3)} · {activePrint.routing.backend.toUpperCase()} · {activePrint.routing.latencyMs} ms ({activePrint.routing.coldRun ? "cold" : "warm"})
                    </p>
                    {activePrint.routing.rejectionReason && (
                      <p className="text-[0.9375rem] text-[var(--safelight)]">{activePrint.routing.rejectionReason}</p>
                    )}
                  </>
                ) : activePrint?.state === "failed" ? (
                  <div className="space-y-2">
                    <p className="text-[1rem] text-[var(--pencil)]">{activePrint.errorMessage}</p>
                    <Button variant="paper" size="sm" onClick={() => ctx.runPrint(activePrint)}>Retry inspection</Button>
                  </div>
                ) : (
                  <p className="text-[1rem] text-[var(--graphite)]">
                    Click <strong className="text-[var(--paper)]">Run inspection</strong> to classify this photo with SigLIP-B/16, ViT-B/16, and DETR locally. First run downloads ~{MODEL_SPECS.siglip.approxDownloadMB} MB from Hugging Face CDN.
                  </p>
                )}
              </div>

              {/* SigLIP Scores */}
              <div className="space-y-3">
                <div>
                  <h3 className="text-[1rem] font-semibold text-[var(--paper)]">SigLIP-B/16</h3>
                  <p className="text-[0.8125rem] text-[var(--graphite)]">Independent sigmoid similarity — click a row for its occlusion map</p>
                </div>
                {activePrint?.domainOutput ? (
                  <ul className="space-y-2.5 text-[0.9375rem] tabular-nums">
                    {activePrint.domainOutput.topK.slice(0, 5).map((item) => (
                      <li key={item.label}>
                        <button
                          type="button"
                          onClick={() => runOcclusion(item.label, "siglip")}
                          className="w-full text-left hover:opacity-85"
                        >
                          <div className="flex justify-between gap-2 mb-1">
                            <span className="text-[var(--paper)]">{item.label.replaceAll("_", " ")}</span>
                            <span className="text-[var(--graphite)]">{item.score.toFixed(3)}</span>
                          </div>
                          <div className="h-1.5 w-full bg-[var(--well)] overflow-hidden">
                            <div className="h-full bg-[var(--paper)]" style={{ width: `${Math.min(100, item.score * 100)}%` }} />
                          </div>
                        </button>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-[0.875rem] text-[var(--graphite)]">Waiting for inspection.</p>
                )}
              </div>

              {/* ViT-1K Scores */}
              <div className="border-t border-[var(--line)] pt-5 space-y-3">
                <div>
                  <h3 className="text-[1rem] font-semibold text-[var(--paper)]">ViT-B/16 (ImageNet-1K)</h3>
                  <p className="text-[0.8125rem] text-[var(--graphite)]">Uncalibrated softmax probability — separate scale from SigLIP</p>
                </div>
                {activePrint?.vitOutput ? (
                  <ul className="space-y-2 text-[0.9375rem] tabular-nums">
                    {activePrint.vitOutput.topK.slice(0, 4).map((item) => (
                      <li key={item.label}>
                        <button
                          type="button"
                          onClick={() => runOcclusion(item.label, "vit")}
                          className="w-full text-left hover:opacity-85"
                        >
                          <div className="flex justify-between gap-2 mb-1">
                            <span className="text-[var(--paper)] truncate">{item.label}</span>
                            <span className="text-[var(--graphite)]">{(item.score * 100).toFixed(1)}%</span>
                          </div>
                          <div className="h-1.5 w-full bg-[var(--well)] overflow-hidden">
                            <div className="h-full bg-[var(--graphite)]" style={{ width: `${Math.min(100, item.score * 100)}%` }} />
                          </div>
                        </button>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-[0.875rem] text-[var(--graphite)]">Waiting for inspection.</p>
                )}
              </div>

              {/* Pixel Histogram & Facts */}
              {pixels && (
                <div className="border-t border-[var(--line)] pt-5 space-y-2.5 text-[0.875rem] tabular-nums">
                  <div className="flex justify-between text-[var(--graphite)]">
                    <span>{pixels.width}×{pixels.height} · {pixels.megapixels} MP · {pixels.aspectRatio}</span>
                    <span>Lum {pixels.meanLuminance} · Contrast {pixels.rmsContrast}</span>
                  </div>
                  <svg viewBox="0 0 240 48" className="h-12 w-full bg-[var(--well)] border border-[var(--line)]" role="img" aria-label="24-bin image luminance histogram">
                    {pixels.histogram.map((v, i) => {
                      const h = Math.max(1, v * 42);
                      return <rect key={i} x={i * 10 + 1} y={46 - h} width={8} height={h} fill="var(--paper)" fillOpacity={0.82} />;
                    })}
                  </svg>
                </div>
              )}

              {fact && (
                <p className="border-t border-[var(--line)] pt-4 text-[0.875rem] text-[var(--graphite)]">
                  {fact.body}
                </p>
              )}
              {disclaimer && (
                <p className="text-[0.875rem] text-[var(--safelight)]">{disclaimer}</p>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* Multi-Page Navigation Strip */}
      <section className="mx-auto max-w-[1440px] px-5 py-16 md:px-10">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {[
            {
              href: "/workbench",
              idx: "01",
              title: "Batch workbench & review",
              desc: "Drop dozens of images onto the zoomable Light Table, scrub thresholds, mask in Loupe, and export CSV/JSON corrections.",
            },
            {
              href: "/compare",
              idx: "02",
              title: "3-model lineup & guide",
              desc: "Compare SigLIP-B/16, ViT-B/16, and DETR with synchronized pan/zoom plus the deterministic Evidence Guide.",
            },
            {
              href: "/audit",
              idx: "03",
              title: "Dataset audit & hosting",
              desc: "Inspect 10,499-image shortcut baselines, Roads leave-one-country-out results, licences, and free hosting steps.",
            },
          ].map((card) => (
            <Link
              key={card.href}
              href={card.href}
              className="card-lift rounded-[2px] border border-[var(--line)] bg-[var(--panel)] p-6 space-y-3 hover:border-[var(--line-strong)]"
            >
              <span className="block text-[0.8125rem] text-[var(--graphite)] tabular-nums">{card.idx}</span>
              <h3 className="text-[1.25rem] font-semibold text-[var(--paper)]">{card.title} →</h3>
              <p className="text-[0.9375rem] text-[var(--graphite)]">{card.desc}</p>
            </Link>
          ))}
        </div>
      </section>

      {loupePrint && (objectUrls[loupePrint.id] ?? loupePrint.sampleUrl) && (
        <LoupeView
          print={loupePrint}
          imageUrl={objectUrls[loupePrint.id] ?? loupePrint.sampleUrl!}
          onClose={() => setLoupePrintId(null)}
        />
      )}
    </>
  );
}

export function ClassifyHome() {
  return <SiteShell>{(ctx) => <ClassifyView ctx={ctx} />}</SiteShell>;
}
