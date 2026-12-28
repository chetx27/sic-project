"use client";

import { useEffect, useRef, useState } from "react";
import type { DetectedObject } from "@/lib/types";
import { getImageDimensions } from "@/lib/saliency";

type ViewMode = "original" | "split" | "heatmap";

interface ImageInspectorProps {
  imageSrc: string;
  heatmapDataUrl?: string;
  detections?: DetectedObject[];
  altText?: string;
  scanning?: boolean;
  scanStatus?: string;
  scanProgress?: number | null;
}

export function ImageInspector({
  imageSrc,
  heatmapDataUrl,
  detections = [],
  altText = "Inspected image",
  scanning = false,
  scanStatus,
  scanProgress = null,
}: ImageInspectorProps) {
  const frameRef = useRef<HTMLDivElement>(null);
  const [mode, setMode] = useState<ViewMode>(heatmapDataUrl ? "split" : "original");
  const [splitPct, setSplitPct] = useState(52);
  const [dragging, setDragging] = useState(false);
  const [showBoxes, setShowBoxes] = useState(true);
  const [dims, setDims] = useState<{ width: number; height: number } | null>(null);

  useEffect(() => {
    let active = true;
    getImageDimensions(imageSrc)
      .then((d) => {
        if (active) setDims(d);
      })
      .catch(() => {
        if (active) setDims(null);
      });
    return () => {
      active = false;
    };
  }, [imageSrc]);

  useEffect(() => {
    if (!heatmapDataUrl && mode !== "original") setMode("original");
    if (heatmapDataUrl && mode === "original" && !scanning) setMode("split");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [heatmapDataUrl, scanning]);

  const updateSplitFromClientX = (clientX: number) => {
    const rect = frameRef.current?.getBoundingClientRect();
    if (!rect || rect.width === 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPct(Math.max(2, Math.min(98, pct)));
  };

  return (
    <div className="space-y-3">
      <div
        className={`relative overflow-hidden rounded-2xl border bg-[#060808] transition-colors ${
          scanning ? "border-emerald-500/45 shadow-[0_0_32px_rgba(16,185,129,0.08)]" : "border-[var(--line)]"
        }`}
      >
        {/* Luminous green top loading bar */}
        {scanning && (
          <div className="relative h-[3px] w-full bg-emerald-950/60 overflow-hidden z-30">
            {typeof scanProgress === "number" ? (
              <div
                className="h-full bg-gradient-to-r from-emerald-500 via-emerald-300 to-emerald-400 shadow-[0_0_12px_#34d399] transition-all duration-200"
                style={{ width: `${Math.max(4, Math.round(scanProgress))}%` }}
              />
            ) : (
              <div className="h-full w-full loading-line-indeterminate" />
            )}
          </div>
        )}

        <div className="flex min-h-[340px] max-h-[540px] items-center justify-center p-3 sm:p-5">
          <div
            ref={frameRef}
            onPointerDown={(e) => {
              if (mode !== "split" || !heatmapDataUrl || scanning) return;
              setDragging(true);
              e.currentTarget.setPointerCapture(e.pointerId);
              updateSplitFromClientX(e.clientX);
            }}
            onPointerMove={(e) => {
              if (!dragging || mode !== "split") return;
              updateSplitFromClientX(e.clientX);
            }}
            onPointerUp={() => setDragging(false)}
            onPointerCancel={() => setDragging(false)}
            className={`relative inline-block max-h-[490px] select-none overflow-hidden rounded-xl ${
              mode === "split" && heatmapDataUrl && !scanning ? "cursor-ew-resize" : ""
            }`}
          >
            <img
              src={imageSrc}
              alt={altText}
              draggable={false}
              className="block max-h-[490px] w-auto max-w-full"
            />

            {/* Signature sweeping green laser line while scanning */}
            {scanning && (
              <>
                <div className="pointer-events-none absolute inset-0 bg-emerald-950/20" />
                <div className="scan-beam">
                  <div className="scan-beam-trail" />
                </div>
                {/* Crisp optical corner brackets */}
                <span aria-hidden="true" className="pointer-events-none absolute top-2.5 left-2.5 h-5 w-5 border-t-2 border-l-2 border-emerald-400/90 rounded-tl-sm" />
                <span aria-hidden="true" className="pointer-events-none absolute top-2.5 right-2.5 h-5 w-5 border-t-2 border-r-2 border-emerald-400/90 rounded-tr-sm" />
                <span aria-hidden="true" className="pointer-events-none absolute bottom-2.5 left-2.5 h-5 w-5 border-b-2 border-l-2 border-emerald-400/90 rounded-bl-sm" />
                <span aria-hidden="true" className="pointer-events-none absolute bottom-2.5 right-2.5 h-5 w-5 border-b-2 border-r-2 border-emerald-400/90 rounded-br-sm" />
                {scanStatus && (
                  <div className="pointer-events-none absolute bottom-3 left-1/2 -translate-x-1/2 flex items-center gap-2 rounded-full border border-emerald-400/40 bg-black/75 px-3 py-1 text-[11px] font-medium text-emerald-300 backdrop-blur-md whitespace-nowrap">
                    <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" aria-hidden="true" />
                    {scanStatus}
                  </div>
                )}
              </>
            )}

            {/* Full heatmap */}
            {!scanning && heatmapDataUrl && mode === "heatmap" && (
              <img
                src={heatmapDataUrl}
                alt="Attention heatmap"
                draggable={false}
                className="pointer-events-none absolute inset-0 h-full w-full"
              />
            )}

            {/* Interactive before/after wipe curtain */}
            {!scanning && heatmapDataUrl && mode === "split" && (
              <>
                <div
                  className="pointer-events-none absolute inset-0 overflow-hidden"
                  style={{ clipPath: `inset(0 0 0 ${splitPct}%)` }}
                >
                  <img
                    src={heatmapDataUrl}
                    alt="Attention heatmap layer"
                    draggable={false}
                    className="h-full w-full"
                  />
                </div>
                <div
                  className="pointer-events-none absolute inset-y-0 w-[1.5px] bg-emerald-400 shadow-[0_0_10px_rgba(52,211,153,0.85)]"
                  style={{ left: `${splitPct}%` }}
                >
                  <span className="absolute top-1/2 left-1/2 flex h-7 w-7 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-emerald-300 bg-black/80 text-[10px] text-emerald-300 shadow-lg backdrop-blur-sm">
                    ⇆
                  </span>
                </div>
              </>
            )}

            {/* Emerald-trimmed object detection boxes */}
            {!scanning &&
              showBoxes &&
              detections.length > 0 &&
              dims &&
              detections.map((det, idx) => (
                <div
                  key={`${det.label}-${idx}`}
                  className="pointer-events-none absolute rounded-[4px] border border-emerald-400/90 shadow-[0_0_0_1px_rgba(0,0,0,0.35)]"
                  style={{
                    left: `${(det.box.xmin / dims.width) * 100}%`,
                    top: `${(det.box.ymin / dims.height) * 100}%`,
                    width: `${((det.box.xmax - det.box.xmin) / dims.width) * 100}%`,
                    height: `${((det.box.ymax - det.box.ymin) / dims.height) * 100}%`,
                  }}
                >
                  <span className="absolute -top-5 left-0 whitespace-nowrap rounded bg-emerald-500 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-slate-950 shadow">
                    {det.label} {Math.round(det.score * 100)}%
                  </span>
                </div>
              ))}
          </div>
        </div>
      </div>

      {/* Control bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div
          className="inline-flex items-center rounded-lg border border-[var(--line)] bg-[var(--surface)] p-0.5"
          role="group"
          aria-label="Display mode"
        >
          {(
            [
              { id: "original", label: "Original" },
              { id: "split", label: "Compare" },
              { id: "heatmap", label: "Attention" },
            ] as const
          ).map(({ id, label }) => {
            const disabled = scanning || (id !== "original" && !heatmapDataUrl);
            const active = mode === id;
            return (
              <button
                key={id}
                type="button"
                disabled={disabled}
                aria-pressed={active}
                onClick={() => setMode(id)}
                className={`rounded-md px-3 py-1 font-medium transition-colors disabled:opacity-35 ${
                  active
                    ? "bg-[var(--primary)] text-[var(--primary-ink)]"
                    : "text-[var(--muted)] hover:text-[var(--ink)]"
                }`}
              >
                {label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-3 text-[var(--muted)]">
          {!scanning && mode === "split" && heatmapDataUrl && (
            <label className="hidden sm:flex items-center gap-2">
              <span className="sr-only">Reveal slider</span>
              <input
                type="range"
                min={2}
                max={98}
                value={Math.round(splitPct)}
                onChange={(e) => setSplitPct(Number(e.target.value))}
                className="clean-range w-24"
              />
            </label>
          )}
          {detections.length > 0 && !scanning && (
            <button
              type="button"
              aria-pressed={showBoxes}
              onClick={() => setShowBoxes((v) => !v)}
              className={`rounded-md border px-2.5 py-1 transition-colors ${
                showBoxes
                  ? "border-emerald-500/50 text-[var(--signal)] bg-emerald-500/10"
                  : "border-[var(--line)] text-[var(--muted)]"
              }`}
            >
              Boxes ({detections.length})
            </button>
          )}
          {dims && (
            <span className="font-mono text-[11px] tabular-nums">
              {dims.width} × {dims.height}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
