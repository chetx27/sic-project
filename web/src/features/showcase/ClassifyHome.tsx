"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { computePixelStats, type PixelStats } from "@/domain/pixelStats";
import { getDomainDisclaimer, getDomainFact } from "@/domain/domainFacts";
import { inferenceClient } from "@/inference/client";
import { classPreviewUrl, CORE_DOMAINS, MODEL_SPECS } from "@/inference/registry";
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

  const [previewDomainKey, setPreviewDomainKey] = useState("fruits");
  const [pixels, setPixels] = useState<PixelStats | null>(null);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showOcc, setShowOcc] = useState(true);
  const [compareSplit, setCompareSplit] = useState(100);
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
    if (typeof window !== "undefined" && window.location.hash === "#stage") {
      requestAnimationFrame(() => {
        document.getElementById("stage")?.scrollIntoView({ behavior: "smooth" });
      });
    }
  }, []);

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
      const topDomainKey = activePrint.routing
        ? activePrint.routing.category !== "outside_domain"
          ? activePrint.routing.category
          : Object.keys(activePrint.routing.scores)[0]
        : undefined;
      const domain =
        mode === "siglip" && topDomainKey
          ? getAllDomains().find((d) => d.key === topDomainKey)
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
    setPreviewDomainKey(domainKey);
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
  const matchedDomainKey = activePrint?.routing
    ? activePrint.routing.category !== "outside_domain"
      ? activePrint.routing.category
      : Object.keys(activePrint.routing.scores)[0] ?? null
    : null;
  const topLabel = activePrint?.domainOutput?.label ?? null;
  const topRefImg = matchedDomainKey && topLabel ? classPreviewUrl(matchedDomainKey, topLabel) : null;
  const fact =
    activePrint?.state === "accepted" && activePrint.routing
      ? getDomainFact(activePrint.routing.category)
      : null;
  const disclaimer = activePrint?.routing
    ? getDomainDisclaimer(activePrint.routing.category)
    : null;
  const isRunning = activePrint?.state === "running" || Boolean(ctx.jobProgress) || occRunning;
  const activePreviewDomain = CORE_DOMAINS.find((d) => d.key === previewDomainKey) ?? CORE_DOMAINS[0];

  return (
    <>
      {/* Hero + Domain Cards */}
      <section className="border-b border-[var(--line)]">
        <div className="mx-auto max-w-[1440px] px-5 pt-14 pb-12 md:px-10 md:pt-18 md:pb-16 space-y-12">
          <div className="grid grid-cols-1 gap-8 lg:grid-cols-12 items-end">
            <div className="lg:col-span-8 space-y-5">
              <p className="text-[0.9375rem] text-[var(--graphite)]">
                Local browser vision inspection
              </p>
              <h1
                className="display-heading font-semibold text-[var(--paper)]"
                style={{ fontSize: "clamp(2.8rem, 1.5rem + 4.4vw, 5.5rem)" }}
              >
                See what the model sees.
              </h1>
              <p className="editorial-prose text-[1.125rem] leading-[1.45] text-[var(--graphite)]">
                Upload any photo across roads, crops, fruits, or animals. You jump straight to the inspection stage with your image on the left and the matched class reference preview on the right.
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

          {/* 4 Domain Cards */}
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
                    <img src={thumb} alt={`${d.label} example`} className="card-photo h-full w-full object-cover" />
                    <span className="absolute top-3 left-3 bg-[var(--well)]/85 border border-[var(--line)] px-2 py-0.5 text-[0.75rem] text-[var(--paper)] tabular-nums">
                      0{i + 1}
                    </span>
                  </div>
                  <div className="p-4 space-y-1">
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="text-[1.125rem] font-semibold text-[var(--paper)]">{d.label}</span>
                      <span className="text-[0.8125rem] text-[var(--graphite)] tabular-nums">{d.classes.length} classes</span>
                    </div>
                    <p className="text-[0.875rem] text-[var(--graphite)] line-clamp-1">
                      {d.classes.map((c) => c.replaceAll("_", " ")).join(", ")}
                    </p>
                  </div>
                </button>
              );
            })}
          </div>

          {/* Interactive Real Dataset Class Preview Gallery (all 19 classes!) */}
          <div className="space-y-4 border-t border-[var(--line)] pt-8">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-[1.125rem] font-semibold text-[var(--paper)]">Class reference gallery</h2>
                <p className="text-[0.875rem] text-[var(--graphite)]">
                  Real photographs from the dataset for all 19 supported classes — used beside predictions to show what each match looks like.
                </p>
              </div>
              <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Domain classes">
                {CORE_DOMAINS.map((d) => (
                  <button
                    key={d.key}
                    type="button"
                    role="tab"
                    aria-selected={previewDomainKey === d.key}
                    onClick={() => setPreviewDomainKey(d.key)}
                    className={`rounded-[2px] border px-3 py-1.5 text-[0.875rem] transition-colors ${
                      previewDomainKey === d.key
                        ? "border-[var(--paper)] bg-[var(--paper)] text-[var(--well)] font-medium"
                        : "border-[var(--line)] text-[var(--graphite)] hover:text-[var(--paper)]"
                    }`}
                  >
                    {d.label} ({d.classes.length})
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-3">
              {activePreviewDomain.classes.map((cls) => {
                const refSrc = classPreviewUrl(activePreviewDomain.key, cls);
                return (
                  <div
                    key={cls}
                    className="rounded-[2px] border border-[var(--line)] bg-[var(--panel)] overflow-hidden"
                  >
                    <div className="aspect-[4/3] bg-[var(--well)] overflow-hidden">
                      {refSrc && (
                        <img
                          src={refSrc}
                          alt={`${activePreviewDomain.label} class ${cls.replaceAll("_", " ")}`}
                          className="h-full w-full object-cover"
                        />
                      )}
                    </div>
                    <div className="px-2.5 py-2 text-[0.875rem] text-[var(--paper)] truncate">
                      {cls.replaceAll("_", " ")}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </section>

      {/* Side-by-Side Classification Stage (Upload jumps right here!) */}
      <section id="stage" className="scroll-mt-20 border-b border-[var(--line)] bg-[var(--panel)]">
        <div className="mx-auto max-w-[1440px] px-5 py-14 md:px-10 md:py-20 space-y-8">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div className="space-y-1">
              <p className="text-[0.875rem] text-[var(--graphite)]">Uploaded image → matched class</p>
              <h2 className="text-[1.75rem] md:text-[2.25rem] font-semibold tracking-tight text-[var(--paper)]">
                {activePrint?.fileName ?? "Select or upload a photo"}
              </h2>
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <Button className="h-10 px-4 text-[0.875rem]" onClick={ctx.openFiles}>
                Upload another
              </Button>
              {activePrint && (
                <Button variant="paper" className="h-10 px-5 text-[0.875rem]" onClick={() => ctx.runPrint(activePrint)}>
                  {activePrint.state === "idle" ? "Run inspection" : "Re-run"}
                </Button>
              )}
              {activePrint && (
                <Button className="h-10 px-4 text-[0.875rem]" onClick={() => setLoupePrintId(activePrint.id)}>
                  Full-screen loupe
                </Button>
              )}
            </div>
          </div>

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

          {/* Left: Your Image  |  Right: Matched Class & Reference Preview */}
          <div className="grid grid-cols-1 gap-10 lg:grid-cols-12 items-start">
            {/* LEFT: Photo Stage */}
            <div className="lg:col-span-6 space-y-5">
              <div className="relative aspect-[4/3] w-full overflow-hidden rounded-[2px] border border-[var(--line-strong)] bg-[var(--well)] flex items-center justify-center">
                {activeUrl ? (
                  <>
                    <img
                      src={activeUrl}
                      alt={activePrint?.fileName ?? "Inspection photo"}
                      className="max-h-full max-w-full object-contain select-none"
                      style={{ filter: imgFilter }}
                    />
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
                              <div key={idx} style={{ backgroundColor: `rgba(245, 198, 128, ${val * 0.9})` }} />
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
                    {hasOverlay && compareSplit > 0 && compareSplit < 100 && (
                      <div
                        aria-hidden="true"
                        className="pointer-events-none absolute inset-y-0 w-[2px] bg-[var(--pencil)]"
                        style={{ left: `${compareSplit}%` }}
                      />
                    )}
                    {isRunning && (
                      <div
                        aria-hidden="true"
                        className="aperture-scan pointer-events-none absolute inset-x-0 top-0 h-[2px] bg-[var(--pencil)]"
                      />
                    )}
                  </>
                ) : (
                  <p className="text-[1rem] text-[var(--graphite)]">Upload a photo or select a card above.</p>
                )}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 rounded-[2px] border border-[var(--line)] bg-[var(--surround)] p-4">
                <div className="space-y-3">
                  <div className="text-[0.875rem] font-medium text-[var(--paper)]">Overlays &amp; wipe</div>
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
                      <span>Before / after ({compareSplit}%)</span>
                      <input type="range" min={0} max={100} value={compareSplit} onChange={(e) => setCompareSplit(Number(e.target.value))} className="lt-range w-full" />
                    </label>
                  )}
                  {occError && <p className="text-[0.8125rem] text-[var(--pencil)]">{occError}</p>}
                </div>

                <div className="space-y-2.5 text-[0.8125rem]">
                  <div className="flex items-center justify-between">
                    <span className="text-[0.875rem] font-medium text-[var(--paper)]">Adjust preview</span>
                    {(brightness !== 100 || contrast !== 100 || blur !== 0) && (
                      <button type="button" onClick={() => { setBrightness(100); setContrast(100); setBlur(0); }} className="text-[0.75rem] text-[var(--pencil)] hover:underline">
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

              {pixels && (
                <div className="space-y-2 text-[0.875rem] tabular-nums">
                  <div className="flex justify-between text-[var(--graphite)]">
                    <span>{pixels.width}×{pixels.height} · {pixels.megapixels} MP · {pixels.aspectRatio}</span>
                    <span>Lum {pixels.meanLuminance}/255 · Contrast {pixels.rmsContrast}</span>
                  </div>
                  <svg viewBox="0 0 240 48" className="h-12 w-full bg-[var(--well)] border border-[var(--line)]" role="img" aria-label="24-bin luminance histogram">
                    {pixels.histogram.map((v, i) => {
                      const h = Math.max(1, v * 42);
                      return <rect key={i} x={i * 10 + 1} y={46 - h} width={8} height={h} fill="var(--paper)" fillOpacity={0.82} />;
                    })}
                  </svg>
                </div>
              )}
            </div>

            {/* RIGHT: What It Matches (Reference Photo + Ranked Visual Classes!) */}
            <div className="lg:col-span-6 space-y-6">
              {/* Top Match Hero Card */}
              <div className="rounded-[2px] border border-[var(--line-strong)] bg-[var(--surround)] p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-[0.875rem] text-[var(--graphite)]">What it matches</span>
                  {activePrint && <StateMark state={activePrint.state} />}
                </div>

                {activePrint?.domainOutput && topLabel ? (
                  <div className="grid grid-cols-1 sm:grid-cols-[140px_1fr] gap-5 items-center">
                    <div className="aspect-[4/3] w-full overflow-hidden rounded-[2px] border border-[var(--line)] bg-[var(--well)]">
                      {topRefImg && (
                        <img
                          src={topRefImg}
                          alt={`Dataset reference for ${topLabel.replaceAll("_", " ")}`}
                          className="h-full w-full object-cover"
                        />
                      )}
                    </div>
                    <div className="space-y-1.5">
                      <div className="text-[0.8125rem] text-[var(--graphite)] capitalize">
                        {matchedDomainKey ?? "domain"} · SigLIP-B/16 top match
                      </div>
                      <div className="text-[2.25rem] font-semibold tracking-tight leading-none text-[var(--paper)]">
                        {topLabel.replaceAll("_", " ")}
                      </div>
                      <p className="text-[0.875rem] text-[var(--graphite)] tabular-nums">
                        Similarity {activePrint.domainOutput.score.toFixed(4)}
                        {activePrint.routing ? ` · ${activePrint.routing.backend.toUpperCase()} · ${activePrint.routing.latencyMs} ms` : ""}
                      </p>
                      <p className="text-[0.8125rem] text-[var(--graphite)]">
                        Reference preview from <code>dataset/raw/{matchedDomainKey}/{topLabel}</code>
                      </p>
                    </div>
                  </div>
                ) : activePrint?.state === "failed" ? (
                  <div className="space-y-2">
                    <p className="text-[0.9375rem] text-[var(--pencil)]">{activePrint.errorMessage}</p>
                    <Button variant="paper" size="sm" onClick={() => ctx.runPrint(activePrint)}>Retry inspection</Button>
                  </div>
                ) : (
                  <p className="text-[1rem] text-[var(--graphite)]">
                    Click <strong className="text-[var(--paper)]">Run inspection</strong> or upload a photo to see the closest matched class beside its real dataset reference photo. First run downloads ~{MODEL_SPECS.siglip.approxDownloadMB} MB from Hugging Face CDN.
                  </p>
                )}

                {activePrint?.routing?.rejectionReason && (
                  <p className="border-t border-[var(--line)] pt-3 text-[0.875rem] text-[var(--safelight)]">
                    {activePrint.routing.rejectionReason}
                  </p>
                )}
              </div>

              {/* SigLIP Ranked Candidates with Real Reference Thumbnails */}
              <div className="space-y-3">
                <div>
                  <h3 className="text-[1rem] font-semibold text-[var(--paper)]">SigLIP-B/16 class ranking</h3>
                  <p className="text-[0.8125rem] text-[var(--graphite)]">
                    Independent sigmoid similarity (raw logit + learned negative bias). Click any row to compute its 4×4 occlusion map.
                  </p>
                </div>
                {activePrint?.domainOutput ? (
                  <ul className="space-y-2.5 tabular-nums">
                    {activePrint.domainOutput.topK.slice(0, 5).map((item) => {
                      const thumb = matchedDomainKey ? classPreviewUrl(matchedDomainKey, item.label) : null;
                      return (
                        <li key={item.label}>
                          <button
                            type="button"
                            onClick={() => runOcclusion(item.label, "siglip")}
                            className="flex w-full items-center gap-3 rounded-[2px] border border-[var(--line)] bg-[var(--surround)] p-2 text-left hover:border-[var(--line-strong)] transition-colors"
                          >
                            <div className="h-12 w-16 shrink-0 overflow-hidden rounded-[2px] bg-[var(--well)]">
                              {thumb && <img src={thumb} alt="" className="h-full w-full object-cover" />}
                            </div>
                            <div className="min-w-0 flex-1 space-y-1.5">
                              <div className="flex justify-between gap-2 text-[0.9375rem]">
                                <span className="font-medium text-[var(--paper)] truncate">
                                  {item.label.replaceAll("_", " ")}
                                </span>
                                <span className="text-[var(--graphite)]">{item.score.toFixed(4)}</span>
                              </div>
                              <div className="h-1.5 w-full bg-[var(--well)] overflow-hidden">
                                <div className="h-full bg-[var(--paper)]" style={{ width: `${Math.min(100, Math.max(2, item.score * 100))}%` }} />
                              </div>
                            </div>
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                ) : (
                  <p className="text-[0.875rem] text-[var(--graphite)]">Waiting for inspection.</p>
                )}
              </div>

              {/* ViT-1K & DETR honest separate scales */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-5 border-t border-[var(--line)] pt-5">
                <div className="space-y-2.5">
                  <div>
                    <h3 className="text-[0.9375rem] font-semibold text-[var(--paper)]">ViT-B/16 (ImageNet-1K)</h3>
                    <p className="text-[0.75rem] text-[var(--graphite)]">Softmax % — omits classes like mango</p>
                  </div>
                  {activePrint?.vitOutput ? (
                    <ul className="space-y-2 text-[0.875rem] tabular-nums">
                      {activePrint.vitOutput.topK.slice(0, 4).map((item) => (
                        <li key={item.label}>
                          <button
                            type="button"
                            onClick={() => runOcclusion(item.label, "vit")}
                            className="w-full text-left hover:opacity-85"
                          >
                            <div className="flex justify-between gap-2">
                              <span className="truncate text-[var(--paper)]">{item.label}</span>
                              <span className="text-[var(--graphite)]">{(item.score * 100).toFixed(1)}%</span>
                            </div>
                            <div className="mt-1 h-1 w-full bg-[var(--well)]">
                              <div className="h-full bg-[var(--graphite)]" style={{ width: `${Math.min(100, item.score * 100)}%` }} />
                            </div>
                          </button>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="text-[0.8125rem] text-[var(--graphite)]">Waiting.</p>
                  )}
                </div>

                <div className="space-y-2.5">
                  <div>
                    <h3 className="text-[0.9375rem] font-semibold text-[var(--paper)]">DETR-ResNet-50</h3>
                    <p className="text-[0.75rem] text-[var(--graphite)]">COCO-80 boxes — omits mango &amp; diseases</p>
                  </div>
                  {activePrint?.detrOutput ? (
                    boxes.length > 0 ? (
                      <ul className="space-y-1.5 text-[0.875rem] tabular-nums">
                        {boxes.slice(0, 4).map((b, i) => (
                          <li key={i} className="flex justify-between gap-2">
                            <span className="capitalize text-[var(--paper)]">{b.label}</span>
                            <span className="text-[var(--graphite)]">{b.score.toFixed(2)}</span>
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="text-[0.8125rem] text-[var(--graphite)]">No COCO-80 object above 0.50.</p>
                    )
                  ) : (
                    <p className="text-[0.8125rem] text-[var(--graphite)]">Waiting.</p>
                  )}
                </div>
              </div>

              {fact && <p className="border-t border-[var(--line)] pt-4 text-[0.875rem] text-[var(--graphite)]">{fact.body}</p>}
              {disclaimer && <p className="text-[0.875rem] text-[var(--safelight)]">{disclaimer}</p>}
            </div>
          </div>
        </div>
      </section>

      {/* Multi-Page Navigation Strip */}
      <section className="mx-auto max-w-[1440px] px-5 py-16 md:px-10">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {[
            { href: "/workbench", idx: "01", title: "Batch workbench & review", desc: "Zoomable Light Table, threshold scrubber, Loupe masking brush, and CSV/JSON export." },
            { href: "/compare", idx: "02", title: "3-model lineup & guide", desc: "Synchronized SigLIP / ViT / DETR pan-zoom comparison and deterministic Evidence Guide." },
            { href: "/audit", idx: "03", title: "Dataset audit & hosting", desc: "10,499-image shortcut baselines, Roads LOCO table, licences, and free hosting steps." },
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
