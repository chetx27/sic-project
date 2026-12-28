"use client";

import { useEffect, useState } from "react";
import { getImageDimensions } from "@/lib/imageUtils";
import type { DetectedObject } from "@/lib/types";

interface ImageInspectorProps {
  imageSrc: string;
  detections?: DetectedObject[];
  altText?: string;
}

/**
 * Neutral print viewer with optional DETR object-detection boxes.
 * Real class activation maps and occlusion sensitivity maps are scheduled
 * for Phase 3/6 once calibrated ONNX classifiers ship.
 */
export function ImageInspector({
  imageSrc,
  detections = [],
  altText = "Inspected photograph",
}: ImageInspectorProps) {
  const [showBoxes, setShowBoxes] = useState(true);
  const [dims, setDims] = useState<{ width: number; height: number } | null>(null);
  const [dimError, setDimError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setDimError(null);
    getImageDimensions(imageSrc)
      .then((d) => {
        if (active) setDims(d);
      })
      .catch((err: Error) => {
        if (active) {
          setDims(null);
          setDimError(err.message);
        }
      });
    return () => {
      active = false;
    };
  }, [imageSrc]);

  return (
    <div className="space-y-2">
      <div className="flex min-h-[320px] max-h-[540px] items-center justify-center rounded-[2px] border border-[var(--line)] bg-[var(--well)] p-4">
        <div className="relative inline-block max-h-[500px] overflow-hidden">
          <img
            src={imageSrc}
            alt={altText}
            draggable={false}
            className="block max-h-[500px] w-auto max-w-full"
          />

          {showBoxes &&
            detections.length > 0 &&
            dims &&
            detections.map((det, idx) => (
              <div
                key={`${det.label}-${idx}`}
                className="pointer-events-none absolute border border-[var(--ink)]"
                style={{
                  left: `${(det.box.xmin / dims.width) * 100}%`,
                  top: `${(det.box.ymin / dims.height) * 100}%`,
                  width: `${((det.box.xmax - det.box.xmin) / dims.width) * 100}%`,
                  height: `${((det.box.ymax - det.box.ymin) / dims.height) * 100}%`,
                }}
              >
                <span className="absolute -top-5 left-0 whitespace-nowrap bg-[var(--well)] px-1.5 py-0.5 text-[10px] text-[var(--ink)] tabular-nums border border-[var(--line)]">
                  {det.label} {det.score.toFixed(2)}
                </span>
              </div>
            ))}
        </div>
      </div>

      <div className="flex items-center justify-between gap-2 text-xs text-[var(--muted)]">
        <div className="flex items-center gap-3">
          <span>Original photograph</span>
          {detections.length > 0 && (
            <button
              type="button"
              aria-pressed={showBoxes}
              onClick={() => setShowBoxes((v) => !v)}
              className={`rounded-[2px] border px-2 py-0.5 ${
                showBoxes
                  ? "border-[var(--ink)] text-[var(--ink)]"
                  : "border-[var(--line)] text-[var(--muted)]"
              }`}
            >
              Detector boxes ({detections.length})
            </button>
          )}
        </div>
        <span className="tabular-nums">
          {dims ? `${dims.width} × ${dims.height}` : dimError ?? ""}
        </span>
      </div>
    </div>
  );
}
