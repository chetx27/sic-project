"use client";

import { useEffect, useRef, useState } from "react";
import { computePixelStats, type PixelStats } from "@/domain/pixelStats";
import { getDomainDisclaimer, getDomainFact } from "@/domain/domainFacts";
import type { PrintRecord } from "@/domain/types";
import { inferenceClient } from "@/inference/client";
import { CORE_DOMAINS, MODEL_SPECS } from "@/inference/registry";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";
import { Button, KeyHint, StateMark } from "@/ui/Primitives";

interface Props {
  activePrint: PrintRecord | null;
  activeUrl: string | null;
  jobProgress: { jobId: string; text: string; percent?: number } | null;
  onCancelJob: (jobId: string) => void;
  onOpenFiles: () => void;
  onRunPrint: (record: PrintRecord) => void;
  onSelectPrint: (id: string) => void;
  onOpenLoupe: (id: string) => void;
  onPixelStatsChange: (stats: PixelStats | null) => void;
}

export function HeroClassifier({
  activePrint,
  activeUrl,
  jobProgress,
  onCancelJob,
  onOpenFiles,
  onRunPrint,
  onSelectPrint,
  onOpenLoupe,
  onPixelStatsChange,
}: Props) {
  const prints = useWorkbenchStore((s) => s.prints);
  const objectUrls = useWorkbenchStore((s) => s.objectUrls);
  const settings = useWorkbenchStore((s) => s.settings);
  const getAllDomains = useWorkbenchStore((s) => s.getAllDomains);

  const [pixels, setPixels] = useState<PixelStats | null>(null);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showOcc, setShowOcc] = useState(true);
  const [occOpacity, setOccOpacity] = useState(0.55);
  const [occRunning, setOccRunning] = useState(false);
  const [occGrid, setOccGrid] = useState<{
    gridSize: number;
    targetClass: string;
    scores: number[];
    done: boolean;
  } | null>(null);
  const [occError, setOccError] = useState<string | null>(null);
  const [holdOriginal, setHoldOriginal] = useState(false);
  const cancelOccRef = useRef<(() => void) | null>(null);

  // Reset occlusion state when active image changes & compute real canvas pixel stats
  useEffect(() => {
    cancelOccRef.current?.();
    cancelOccRef.current = null;
    setOccGrid(null);
    setOccRunning(false);
    setOccError(null);
    if (!activeUrl) {
      setPixels(null);
      onPixelStatsChange(null);
      return;
    }
    let alive = true;
    computePixelStats(activeUrl)
      .then((stats) => {
        if (!alive) return;
        setPixels(stats);
        onPixelStatsChange(stats);
      })
      .catch(() => {
        if (!alive) return;
        setPixels(null);
        onPixelStatsChange(null);
      });
    return () => {
      alive = false;
    };
  }, [activeUrl, onPixelStatsChange]);

  // Hold Space for bare original comparison when overlays are present
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (e.code === "Space" && tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "BUTTON") {
        e.preventDefault();
        setHoldOriginal(true);
      }
    };
    const up = (e: KeyboardEvent) => {
      if (e.code === "Space") setHoldOriginal(false);
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, []);

  const runOcclusion = async (targetClass: string, mode: "siglip" | "vit") => {
    if (!activeUrl || !activePrint) return;
    cancelOccRef.current?.();
    setOccRunning(true);
    setOccError(null);
    setOccGrid(null);
    try {
      const res = await fetch(activeUrl);
      const blob = await res.blob();
      const bitmap = await createImageBitmap(blob);
      const domain =
        mode === "siglip" && activePrint.routing
          ? getAllDomains().find((d) => d.key === activePrint.routing!.category)
          : undefined;

      cancelOccRef.current = inferenceClient.run(
        {
          type: "occlusion",
          jobId: `hero-occ-${Date.now()}`,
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

  const samplePrints = CORE_DOMAINS.map((d, idx) => {
    const match = prints.find((p) => p.id === `sample-${d.key}`) ?? null;
    return { domain: d, idx, print: match, url: match ? (objectUrls[match.id] ?? d.sampleUrl) : d.sampleUrl };
  });

  const boxes = activePrint?.detrOutput?.boxes ?? [];
  const natW = activePrint?.width || pixels?.width || 1;
  const natH = activePrint?.height || pixels?.height || 1;
  const fact = activePrint?.state === "accepted" && activePrint.routing
    ? getDomainFact(activePrint.routing.category)
    : null;
  const disclaimer = activePrint?.routing
    ? getDomainDisclaimer(activePrint.routing.category)
    : null;

  return (
    <section id="inspect" className="border-b border-[var(--line)]">
      <div className="mx-auto max-w-[1440px] px-5 py-10 md:px-8 md:py-14 space-y-10">
        {/* Asymmetric Hero + Live Photographic Stage */}
        <div className="grid grid-cols-1 gap-8 lg:grid-cols-12 lg:gap-10 items-start">
          {/* Left Editorial Column */}
          <div className="lg:col-span-5 space-y-6">
            <div className="space-y-4">
              <p className="text-[0.75rem] text-[var(--graphite)] tabular-nums">
                Aperture · Local vision inspection workbench
              </p>
              <h1
                className="display-heading font-semibold text-[var(--paper)]"
                style={{ fontSize: "clamp(2.5rem, 1.35rem + 3.6vw, 5rem)" }}
              >
                Inspect what the model sees.
              </h1>
              <p className="editorial-prose text-[0.9375rem] text-[var(--graphite)]">
                Drop any photograph across roads, crops, fruits, or animals. Every model runs locally in a Web Worker, every score stays on its true scale, and uncertain images are flagged rather than guessed.
              </p>
            </div>

            {/* Primary Upload / Drop Trigger */}
            <div className="border border-dashed border-[var(--line)] bg-[var(--panel)] p-4 space-y-3">
              <div className="flex flex-wrap items-center gap-2.5">
                <Button variant="paper" onClick={onOpenFiles}>
                  Upload image
                </Button>
                <span className="text-[0.75rem] text-[var(--graphite)]">
                  or drag onto this page · paste <KeyHint>⌘V</KeyHint>
                </span>
              </div>
              <p className="text-[0.75rem] text-[var(--graphite)]">
                Images never leave this device. On first run, model weights download once from Hugging Face CDN (~{MODEL_SPECS.siglip.approxDownloadMB} MB SigLIP, ~{MODEL_SPECS.vit.approxDownloadMB} MB ViT, ~{MODEL_SPECS.detr.approxDownloadMB} MB DETR).
              </p>
            </div>

            {/* Live Worker Download / Progress Bar (real events only) */}
            {(jobProgress || occRunning) && (
              <div role="status" className="border border-[var(--paper)]/30 bg-[var(--well)] p-3 space-y-2 text-[0.75rem]">
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate text-[var(--paper)]">
                    {occRunning
                      ? `Computing 4×4 occlusion map (${occGrid ? occGrid.scores.filter((s) => s > 0).length : 0}/16)`
                      : jobProgress?.text}
                    {typeof jobProgress?.percent === "number" && !occRunning
                      ? ` · ${Math.round(jobProgress.percent)}%`
                      : ""}
                  </span>
                  <Button
                    size="sm"
                    variant="pencil"
                    onClick={() => {
                      if (occRunning) {
                        cancelOccRef.current?.();
                        setOccRunning(false);
                      } else if (jobProgress) {
                        onCancelJob(jobProgress.jobId);
                      }
                    }}
                  >
                    Cancel
                  </Button>
                </div>
                {typeof jobProgress?.percent === "number" && !occRunning && (
                  <div className="h-[2px] w-full bg-[var(--line)] overflow-hidden">
                    <div
                      className="h-full bg-[var(--paper)] transition-[width] duration-150"
                      style={{ width: `${Math.min(100, Math.max(0, jobProgress.percent))}%` }}
                    />
                  </div>
                )}
              </div>
            )}

            {/* 4 Real Contact-Sheet Sample Plates */}
            <div className="space-y-2.5">
              <div className="flex items-baseline justify-between text-[0.75rem] text-[var(--graphite)]">
                <span>Contact-sheet plates (click to load and inspect)</span>
                <span className="tabular-nums">04</span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                {samplePrints.map(({ domain, idx, print, url }) => {
                  const isActive = Boolean(print && activePrint?.id === print.id);
                  return (
                    <button
                      key={domain.key}
                      type="button"
                      onClick={() => {
                        if (!print) return;
                        onSelectPrint(print.id);
                        if (print.state === "idle") onRunPrint(print);
                      }}
                      aria-pressed={isActive}
                      className={`group text-left rounded-[2px] border bg-[var(--panel)] p-1 transition-colors ${
                        isActive ? "border-[var(--pencil)]" : "border-[var(--line)] hover:border-[var(--paper)]/60"
                      }`}
                    >
                      <div className="relative aspect-[4/3] w-full overflow-hidden bg-[var(--well)]">
                        <img
                          src={url}
                          alt={`${domain.label} sample plate`}
                          className="h-full w-full object-cover"
                        />
                      </div>
                      <div className="mt-1 flex items-center justify-between px-0.5 text-[0.6875rem] tabular-nums">
                        <span className="text-[var(--paper)]">{domain.label}</span>
                        <span className="text-[var(--graphite)]">0{idx + 1}</span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Right Live Inspection Stage */}
          <div className="lg:col-span-7 space-y-3">
            <div className="relative aspect-[4/3] w-full overflow-hidden rounded-[2px] border border-[var(--line)] bg-[var(--well)] flex items-center justify-center">
              {/* Viewfinder hairlines */}
              <span aria-hidden="true" className="pointer-events-none absolute top-2.5 left-2.5 h-3.5 w-3.5 border-t border-l border-[var(--paper)]/40" />
              <span aria-hidden="true" className="pointer-events-none absolute top-2.5 right-2.5 h-3.5 w-3.5 border-t border-r border-[var(--paper)]/40" />
              <span aria-hidden="true" className="pointer-events-none absolute bottom-2.5 left-2.5 h-3.5 w-3.5 border-b border-l border-[var(--paper)]/40" />
              <span aria-hidden="true" className="pointer-events-none absolute bottom-2.5 right-2.5 h-3.5 w-3.5 border-b border-r border-[var(--paper)]/40" />

              {activeUrl ? (
                <div className="relative h-full w-full flex items-center justify-center">
                  <img
                    src={activeUrl}
                    alt={activePrint?.fileName ?? "Active image"}
                    className="max-h-full max-w-full object-contain select-none"
                  />

                  {/* Real progressive worker occlusion map (warm-neutral ramp) */}
                  {!holdOriginal && showOcc && occGrid && (
                    <div
                      aria-label={`Occlusion sensitivity map for ${occGrid.targetClass}`}
                      className="pointer-events-none absolute inset-0 grid"
                      style={{
                        gridTemplateColumns: `repeat(${occGrid.gridSize}, 1fr)`,
                        gridTemplateRows: `repeat(${occGrid.gridSize}, 1fr)`,
                        opacity: occOpacity,
                      }}
                    >
                      {occGrid.scores.map((val, i) => (
                        <div
                          key={i}
                          style={{ backgroundColor: `rgba(245, 224, 196, ${val * 0.88})` }}
                        />
                      ))}
                    </div>
                  )}

                  {/* Real DETR bounding boxes */}
                  {!holdOriginal && showBoxes && boxes.length > 0 && (
                    <div className="pointer-events-none absolute inset-0">
                      {boxes.map((b, i) => {
                        const left = (b.box.xmin / natW) * 100;
                        const top = (b.box.ymin / natH) * 100;
                        const width = ((b.box.xmax - b.box.xmin) / natW) * 100;
                        const height = ((b.box.ymax - b.box.ymin) / natH) * 100;
                        return (
                          <div
                            key={i}
                            className="absolute border border-[var(--paper)]"
                            style={{ left: `${left}%`, top: `${top}%`, width: `${width}%`, height: `${height}%` }}
                          >
                            <span className="absolute -top-5 left-0 whitespace-nowrap border border-[var(--line)] bg-[var(--well)] px-1 py-0.5 text-[0.625rem] text-[var(--paper)] tabular-nums">
                              {b.label} {b.score.toFixed(2)}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {holdOriginal && (
                    <div className="absolute top-3 left-3 border border-[var(--line)] bg-[var(--panel)] px-2 py-0.5 text-[0.6875rem]">
                      Bare original
                    </div>
                  )}
                </div>
              ) : (
                <p className="text-[0.8125rem] text-[var(--graphite)]">Select a plate or upload an image to inspect.</p>
              )}
            </div>

            {/* Stage Controls Strip */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--line)] pb-3 text-[0.75rem]">
              <div className="flex flex-wrap items-center gap-2">
                {activePrint && (
                  <Button variant="paper" size="sm" onClick={() => onRunPrint(activePrint)}>
                    {activePrint.state === "idle" ? "Run inspection" : "Re-run"}
                  </Button>
                )}
                {boxes.length > 0 && (
                  <Button
                    size="sm"
                    aria-pressed={showBoxes}
                    onClick={() => setShowBoxes((v) => !v)}
                  >
                    {showBoxes ? "Hide boxes" : "Show boxes"} ({boxes.length})
                  </Button>
                )}
                {activePrint?.domainOutput && (
                  <Button
                    size="sm"
                    disabled={occRunning}
                    onClick={() => runOcclusion(activePrint.domainOutput!.label, "siglip")}
                  >
                    Occlusion map
                  </Button>
                )}
                {occGrid && (
                  <>
                    <Button size="sm" aria-pressed={showOcc} onClick={() => setShowOcc((v) => !v)}>
                      {showOcc ? "Hide map" : "Show map"}
                    </Button>
                    <label className="flex items-center gap-1.5 text-[var(--graphite)]">
                      <span>Opacity</span>
                      <input
                        type="range"
                        min={0.15}
                        max={0.95}
                        step={0.05}
                        value={occOpacity}
                        onChange={(e) => setOccOpacity(Number(e.target.value))}
                        className="lt-range w-20"
                      />
                    </label>
                  </>
                )}
                {activePrint && (
                  <Button size="sm" onClick={() => onOpenLoupe(activePrint.id)}>
                    Open loupe
                  </Button>
                )}
              </div>
              <div className="text-[var(--graphite)] tabular-nums truncate max-w-[260px]">
                {activePrint?.fileName ?? "—"}
                {pixels ? ` · ${pixels.width}×${pixels.height} · ${pixels.aspectRatio}` : ""}
              </div>
            </div>

            {occError && (
              <p role="alert" className="border border-[var(--pencil)] bg-[var(--panel)] px-3 py-2 text-[0.75rem] text-[var(--pencil)]">
                Occlusion error: {occError}
              </p>
            )}
            {occGrid && (
              <p className="text-[0.75rem] text-[var(--graphite)]">
                Progressive occlusion sensitivity map (4×4 grid masked with neutral grey #303030) explaining{" "}
                <strong className="text-[var(--paper)]">{occGrid.targetClass.replaceAll("_", " ")}</strong>. Hold Space to view bare original.
              </p>
            )}
          </div>
        </div>

        {/* Full-Width Separated Evidence Readout */}
        <div className="border-t border-[var(--line)] pt-8 grid grid-cols-1 gap-8 lg:grid-cols-12">
          {/* Routing Summary & Caveats */}
          <div className="lg:col-span-3 space-y-3">
            <div className="text-[0.75rem] font-medium text-[var(--paper)]">Routing decision</div>
            {activePrint ? <StateMark state={activePrint.state} /> : <span className="text-[var(--graphite)]">—</span>}
            {activePrint?.routing ? (
              <div className="space-y-1.5 text-[0.8125rem] tabular-nums">
                <div className="text-[var(--paper)] font-medium capitalize">
                  {activePrint.routing.category.replaceAll("_", " ")}
                </div>
                <div className="text-[0.75rem] text-[var(--graphite)]">
                  Similarity {activePrint.routing.score.toFixed(3)} · margin {activePrint.routing.margin.toFixed(3)}
                </div>
                <div className="text-[0.75rem] text-[var(--graphite)]">
                  Outside max {activePrint.routing.outsideScore.toFixed(3)} · {activePrint.routing.backend} · {activePrint.routing.latencyMs} ms ({activePrint.routing.coldRun ? "cold" : "warm"})
                </div>
                {activePrint.routing.rejectionReason && (
                  <p className="text-[0.75rem] text-[var(--safelight)]">{activePrint.routing.rejectionReason}</p>
                )}
              </div>
            ) : (
              <p className="text-[0.75rem] text-[var(--graphite)]">
                Run inspection to measure domain routing similarity, abstention margin, and backend latency on this device.
              </p>
            )}

            {fact && (
              <div className="border-t border-[var(--line)] pt-3 text-[0.75rem] text-[var(--graphite)] space-y-1">
                <div className="text-[var(--paper)] font-medium">{fact.title}</div>
                <p>{fact.body}</p>
                <div>Source: {fact.sourceLabel}</div>
              </div>
            )}
            {disclaimer && (
              <p className="border-t border-[var(--line)] pt-3 text-[0.75rem] text-[var(--safelight)]">{disclaimer}</p>
            )}
            {activePrint?.errorMessage && (
              <p className="border-t border-[var(--line)] pt-3 text-[0.75rem] text-[var(--pencil)]">{activePrint.errorMessage}</p>
            )}
          </div>

          {/* 3 Strictly Separated Model Columns */}
          <div className="lg:col-span-6 grid grid-cols-1 sm:grid-cols-3 gap-6">
            {/* SigLIP */}
            <div className="space-y-2.5 border-t sm:border-t-0 sm:border-l border-[var(--line)] pt-4 sm:pt-0 sm:pl-4">
              <div>
                <div className="text-[0.75rem] font-medium text-[var(--paper)]">SigLIP-B/16</div>
                <div className="text-[0.6875rem] text-[var(--graphite)]">Sigmoid similarity (not probability)</div>
              </div>
              {activePrint?.domainOutput ? (
                <ul className="space-y-1.5 text-[0.75rem] tabular-nums">
                  {activePrint.domainOutput.topK.slice(0, 5).map((item) => (
                    <li key={item.label}>
                      <button
                        type="button"
                        onClick={() => runOcclusion(item.label, "siglip")}
                        className="w-full text-left group hover:text-[var(--paper)]"
                        title="Compute occlusion map for this label"
                      >
                        <div className="flex justify-between gap-2">
                          <span className="truncate">{item.label.replaceAll("_", " ")}</span>
                          <span className="text-[var(--graphite)] group-hover:text-[var(--paper)]">
                            {item.score.toFixed(3)}
                          </span>
                        </div>
                        <div className="mt-1 h-[2px] w-full bg-[var(--line)]">
                          <div className="h-full bg-[var(--paper)]" style={{ width: `${Math.min(100, item.score * 100)}%` }} />
                        </div>
                      </button>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-[0.75rem] text-[var(--graphite)]">Not run yet.</p>
              )}
            </div>

            {/* ViT-1K */}
            <div className="space-y-2.5 border-t sm:border-t-0 sm:border-l border-[var(--line)] pt-4 sm:pt-0 sm:pl-4">
              <div>
                <div className="text-[0.75rem] font-medium text-[var(--paper)]">ViT-B/16 (1K)</div>
                <div className="text-[0.6875rem] text-[var(--graphite)]">Uncalibrated softmax probability</div>
              </div>
              {activePrint?.vitOutput ? (
                <ul className="space-y-1.5 text-[0.75rem] tabular-nums">
                  {activePrint.vitOutput.topK.slice(0, 5).map((item) => (
                    <li key={item.label}>
                      <button
                        type="button"
                        onClick={() => runOcclusion(item.label, "vit")}
                        className="w-full text-left group hover:text-[var(--paper)]"
                        title="Compute occlusion map for this ImageNet class"
                      >
                        <div className="flex justify-between gap-2">
                          <span className="truncate">{item.label}</span>
                          <span className="text-[var(--graphite)] group-hover:text-[var(--paper)]">
                            {(item.score * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="mt-1 h-[2px] w-full bg-[var(--line)]">
                          <div className="h-full bg-[var(--graphite)]" style={{ width: `${Math.min(100, item.score * 100)}%` }} />
                        </div>
                      </button>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-[0.75rem] text-[var(--graphite)]">Not run yet.</p>
              )}
            </div>

            {/* DETR */}
            <div className="space-y-2.5 border-t sm:border-t-0 sm:border-l border-[var(--line)] pt-4 sm:pt-0 sm:pl-4">
              <div>
                <div className="text-[0.75rem] font-medium text-[var(--paper)]">DETR-ResNet-50</div>
                <div className="text-[0.6875rem] text-[var(--graphite)]">COCO-80 detector score (≥ 0.50)</div>
              </div>
              {activePrint?.detrOutput ? (
                boxes.length > 0 ? (
                  <ul className="space-y-1.5 text-[0.75rem] tabular-nums">
                    {boxes.slice(0, 5).map((b, i) => (
                      <li key={i} className="flex justify-between gap-2">
                        <span className="truncate capitalize">{b.label}</span>
                        <span className="text-[var(--graphite)]">{b.score.toFixed(2)}</span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-[0.75rem] text-[var(--graphite)]">No COCO-80 object above 0.50.</p>
                )
              ) : (
                <p className="text-[0.75rem] text-[var(--graphite)]">Not run yet.</p>
              )}
            </div>
          </div>

          {/* Live Measured Image Telemetry & Luminance Histogram */}
          <div className="lg:col-span-3 space-y-3 border-t lg:border-t-0 lg:border-l border-[var(--line)] pt-4 lg:pt-0 lg:pl-4">
            <div className="text-[0.75rem] font-medium text-[var(--paper)]">Measured image pixels</div>
            {pixels ? (
              <div className="space-y-3 text-[0.75rem] tabular-nums">
                <div className="grid grid-cols-2 gap-y-1.5 text-[var(--graphite)]">
                  <span>Dimensions</span>
                  <span className="text-right text-[var(--paper)]">{pixels.width} × {pixels.height}</span>
                  <span>Resolution</span>
                  <span className="text-right text-[var(--paper)]">{pixels.megapixels} MP ({pixels.aspectRatio})</span>
                  <span>Luminance</span>
                  <span className="text-right text-[var(--paper)]">{pixels.meanLuminance} / 255</span>
                  <span>RMS contrast</span>
                  <span className="text-right text-[var(--paper)]">{pixels.rmsContrast}</span>
                  <span>Mean RGB</span>
                  <span className="flex items-center justify-end gap-1.5 text-[var(--paper)]">
                    <span
                      className="inline-block h-2.5 w-2.5 border border-[var(--line)]"
                      style={{ backgroundColor: `rgb(${pixels.meanR}, ${pixels.meanG}, ${pixels.meanB})` }}
                      aria-hidden="true"
                    />
                    {pixels.meanR},{pixels.meanG},{pixels.meanB}
                  </span>
                </div>
                <div className="space-y-1">
                  <div className="text-[0.6875rem] text-[var(--graphite)]">Luminance histogram (24 bins)</div>
                  <svg
                    viewBox="0 0 240 48"
                    className="h-12 w-full bg-[var(--well)] border border-[var(--line)]"
                    role="img"
                    aria-label="24-bin luminance histogram computed from the image pixels"
                  >
                    {pixels.histogram.map((v, i) => {
                      const h = Math.max(1, v * 42);
                      return (
                        <rect
                          key={i}
                          x={i * 10 + 1}
                          y={46 - h}
                          width={8}
                          height={h}
                          fill="var(--paper)"
                          fillOpacity={0.78}
                        />
                      );
                    })}
                  </svg>
                </div>
              </div>
            ) : (
              <p className="text-[0.75rem] text-[var(--graphite)]">Load an image to read canvas pixels.</p>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
