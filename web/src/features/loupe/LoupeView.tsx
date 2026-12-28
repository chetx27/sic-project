"use client";

import { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import type { PrintRecord } from "@/domain/types";
import { inferenceClient } from "@/inference/client";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";
import { Button, Panel, StateMark } from "@/ui/Primitives";

export function LoupeView({
  print,
  imageUrl,
  onClose,
}: {
  print: PrintRecord;
  imageUrl: string;
  onClose: () => void;
}) {
  const settings = useWorkbenchStore((s) => s.settings);
  const getAllDomains = useWorkbenchStore((s) => s.getAllDomains);
  const addAnnotation = useWorkbenchStore((s) => s.addAnnotation);

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const cancelOccRef = useRef<(() => void) | null>(null);
  const cancelStressRef = useRef<(() => void) | null>(null);

  const [zoom, setZoom] = useState(1);
  const [holdOriginal, setHoldOriginal] = useState(false);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showOcclusion, setShowOcclusion] = useState(true);
  const [occOpacity, setOccOpacity] = useState(0.55);
  const [occGrid, setOccGrid] = useState<{ gridSize: number; targetClass: string; scores: number[]; done: boolean } | null>(null);
  const [occRunning, setOccRunning] = useState(false);
  const [pixelInfo, setPixelInfo] = useState<string>("");

  // Interactive occlusion brush
  const [brushMode, setBrushMode] = useState(false);
  const [brushPainting, setBrushPainting] = useState(false);
  const [maskedScore, setMaskedScore] = useState<string | null>(null);

  // Stress dials (brightness, blur, rotation, JPEG quality)
  const [brightness, setBrightness] = useState(1);
  const [blurPx, setBlurPx] = useState(0);
  const [rotationDeg, setRotationDeg] = useState(0);
  const [jpegQuality, setJpegQuality] = useState(0.92);
  const [stressHistory, setStressHistory] = useState<Array<{ label: string; score: number; param: string }>>([]);
  const [stressRunning, setStressRunning] = useState(false);

  // Load image into canvas once
  useEffect(() => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      imgRef.current = img;
      const c = canvasRef.current;
      if (!c) return;
      c.width = img.naturalWidth;
      c.height = img.naturalHeight;
      const ctx = c.getContext("2d");
      ctx?.drawImage(img, 0, 0);
    };
    img.src = imageUrl;
    return () => {
      cancelOccRef.current?.();
      cancelStressRef.current?.();
    };
  }, [imageUrl]);

  // Hold Space for bare original comparison
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (e.code === "Space" && (e.target as HTMLElement)?.tagName !== "INPUT") {
        e.preventDefault();
        setHoldOriginal(true);
      }
      if (e.key === "Escape") onClose();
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
  }, [onClose]);

  const redrawOriginal = () => {
    const c = canvasRef.current;
    const img = imgRef.current;
    if (!c || !img) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.save();
    ctx.filter = `brightness(${brightness}) blur(${blurPx}px)`;
    ctx.translate(c.width / 2, c.height / 2);
    ctx.rotate((rotationDeg * Math.PI) / 180);
    ctx.drawImage(img, -c.width / 2, -c.height / 2, c.width, c.height);
    ctx.restore();
    setMaskedScore(null);
  };

  useEffect(() => {
    redrawOriginal();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [brightness, blurPx, rotationDeg]);

  const runOcclusionForClass = async (targetClass: string, mode: "siglip" | "vit") => {
    cancelOccRef.current?.();
    const img = imgRef.current;
    if (!img) return;
    setOccRunning(true);
    setOccGrid(null);
    const bitmap = await createImageBitmap(img);
    const domain =
      mode === "siglip" && print.routing
        ? getAllDomains().find((d) => d.key === print.routing!.category)
        : undefined;
    const jobId = `occ-${Date.now()}`;
    cancelOccRef.current = inferenceClient.run(
      {
        type: "occlusion",
        jobId,
        imageBitmap: bitmap,
        targetClass,
        mode,
        domain,
        gridSize: 4, // 16 patches — responsive real inference
        preferWebGPU: settings.preferWebGPU,
      },
      (msg) => {
        if (msg.type === "occlusion_grid") {
          setOccGrid({ gridSize: msg.gridSize, targetClass: msg.targetClass, scores: msg.scores, done: msg.done });
          if (msg.done) setOccRunning(false);
        } else if (msg.type === "cancelled" || msg.type === "error") {
          setOccRunning(false);
        }
      }
    );
  };

  const runMaskedOrStressedVit = async (paramLabel: string) => {
    const c = canvasRef.current;
    if (!c) return;
    cancelStressRef.current?.();
    setStressRunning(true);
    const blob = await new Promise<Blob | null>((res) =>
      c.toBlob(res, "image/jpeg", jpegQuality)
    );
    if (!blob) {
      setStressRunning(false);
      return;
    }
    const bitmap = await createImageBitmap(blob);
    const jobId = `stress-${Date.now()}`;
    cancelStressRef.current = inferenceClient.run(
      {
        type: "classify_vit_only",
        jobId,
        imageBitmap: bitmap,
        preferWebGPU: settings.preferWebGPU,
      },
      (msg) => {
        if (msg.type === "vit_result") {
          const top = msg.vitOutput;
          setMaskedScore(`${top.label} ${(top.score * 100).toFixed(1)}% (ViT softmax, ${top.latencyMs} ms)`);
          setStressHistory((prev) => [
            ...prev.slice(-11),
            { label: top.label, score: top.score, param: paramLabel },
          ]);
          setStressRunning(false);
        } else if (msg.type === "error" || msg.type === "cancelled") {
          setStressRunning(false);
        }
      }
    );
  };

  const paintMaskAt = (clientX: number, clientY: number) => {
    const c = canvasRef.current;
    if (!c) return;
    const rect = c.getBoundingClientRect();
    const x = ((clientX - rect.left) / rect.width) * c.width;
    const y = ((clientY - rect.top) / rect.height) * c.height;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#303030";
    ctx.beginPath();
    ctx.arc(x, y, Math.max(12, c.width * 0.06), 0, Math.PI * 2);
    ctx.fill();
  };

  const samplePixel = (clientX: number, clientY: number) => {
    const c = canvasRef.current;
    if (!c) return;
    const rect = c.getBoundingClientRect();
    const x = Math.max(0, Math.min(c.width - 1, Math.floor(((clientX - rect.left) / rect.width) * c.width)));
    const y = Math.max(0, Math.min(c.height - 1, Math.floor(((clientY - rect.top) / rect.height) * c.height)));
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const px = ctx.getImageData(x, y, 1, 1).data;
    setPixelInfo(`(${x}, ${y}) RGB ${px[0]}, ${px[1]}, ${px[2]}`);
  };

  const detBoxes = print.detrOutput?.boxes ?? [];
  const baseVitLabel = print.vitOutput?.label;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Loupe: ${print.fileName}`}
      className="fixed inset-0 z-50 flex flex-col bg-[var(--well)] text-[var(--paper)]"
    >
      {/* Top Loupe bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--line)] bg-[var(--panel)] px-4 py-2 text-[12px]">
        <div className="flex items-center gap-3 min-w-0">
          <span className="font-medium truncate">{print.fileName}</span>
          <StateMark state={print.state} />
          {pixelInfo && <span className="text-[var(--graphite)] tabular-nums hidden sm:inline">{pixelInfo}</span>}
        </div>
        <div className="flex items-center gap-2">
          <Button size="sm" variant={brushMode ? "pencil" : "default"} onClick={() => setBrushMode((v) => !v)}>
            {brushMode ? "Occlusion brush ON" : "Occlusion brush"}
          </Button>
          {brushMode && (
            <Button size="sm" onClick={() => runMaskedOrStressedVit("masked")} disabled={stressRunning}>
              Re-run masked
            </Button>
          )}
          <Button size="sm" onClick={redrawOriginal}>Reset</Button>
          <Button size="sm" onClick={() => setZoom((z) => (z === 1 ? 2 : 1))}>{zoom === 1 ? "2×" : "1×"}</Button>
          <Button size="sm" aria-label="Close loupe" onClick={onClose}>
            <X className="h-3.5 w-3.5" aria-hidden="true" />
          </Button>
        </div>
      </div>

      {/* Main Loupe Body */}
      <div className="flex-1 grid grid-cols-1 lg:grid-cols-12 min-h-0 overflow-hidden">
        <div className="lg:col-span-8 relative flex items-center justify-center overflow-auto bg-[var(--well)] p-4">
          <div className="relative inline-block" style={{ transform: `scale(${zoom})`, transformOrigin: "center" }}>
            <canvas
              ref={canvasRef}
              onPointerDown={(e) => {
                if (!brushMode) return;
                setBrushPainting(true);
                paintMaskAt(e.clientX, e.clientY);
              }}
              onPointerMove={(e) => {
                samplePixel(e.clientX, e.clientY);
                if (brushMode && brushPainting) paintMaskAt(e.clientX, e.clientY);
              }}
              onPointerUp={() => setBrushPainting(false)}
              onPointerLeave={() => setBrushPainting(false)}
              onDoubleClick={() => {
                if (!brushMode) {
                  addAnnotation(print.id, { id: `ann-${Date.now()}`, x: 0.2, y: 0.2, w: 0.25, h: 0.25, note: "Mark" });
                }
              }}
              className={`block max-h-[72dvh] w-auto max-w-full border border-[var(--line)] ${
                brushMode ? "cursor-crosshair" : "cursor-default"
              }`}
            />

            {/* Real progressive occlusion sensitivity (warm-neutral luminance ramp) */}
            {!holdOriginal && showOcclusion && occGrid && (
              <div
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
                    style={{
                      backgroundColor: `rgba(245, 224, 196, ${val * 0.9})`,
                    }}
                  />
                ))}
              </div>
            )}

            {/* Machine DETR boxes (white hairlines) */}
            {!holdOriginal &&
              showBoxes &&
              print.width > 0 &&
              detBoxes.map((det, idx) => (
                <div
                  key={`${det.label}-${idx}`}
                  className="pointer-events-none absolute border border-[var(--paper)]"
                  style={{
                    left: `${(det.box.xmin / print.width) * 100}%`,
                    top: `${(det.box.ymin / print.height) * 100}%`,
                    width: `${((det.box.xmax - det.box.xmin) / print.width) * 100}%`,
                    height: `${((det.box.ymax - det.box.ymin) / print.height) * 100}%`,
                  }}
                >
                  <span className="absolute -top-4 left-0 bg-[var(--well)] border border-[var(--line)] px-1 text-[10px] text-[var(--paper)]">
                    {det.label} {det.score.toFixed(2)}
                  </span>
                </div>
              ))}

            {/* Human pencil annotations */}
            {!holdOriginal &&
              print.annotations.map((ann) => (
                <div
                  key={ann.id}
                  className="pointer-events-none absolute border-2 border-[var(--pencil)]"
                  style={{
                    left: `${ann.x * 100}%`,
                    top: `${ann.y * 100}%`,
                    width: `${ann.w * 100}%`,
                    height: `${ann.h * 100}%`,
                  }}
                />
              ))}
          </div>
          {holdOriginal && (
            <div className="absolute top-3 left-3 border border-[var(--line)] bg-[var(--panel)] px-2 py-0.5 text-[11px]">
              Showing bare original (Space held)
            </div>
          )}
        </div>

        {/* Right Controls Rail */}
        <aside className="lg:col-span-4 border-l border-[var(--line)] bg-[var(--panel)] p-4 overflow-y-auto space-y-4 text-[12px]">
          <Panel className="p-3 space-y-2">
            <div className="font-medium">Layers (hold Space for bare original)</div>
            <label className="flex items-center gap-2 text-[var(--graphite)]">
              <input type="checkbox" checked={showBoxes} onChange={(e) => setShowBoxes(e.target.checked)} />
              DETR boxes ({detBoxes.length})
            </label>
            <label className="flex items-center gap-2 text-[var(--graphite)]">
              <input type="checkbox" checked={showOcclusion} onChange={(e) => setShowOcclusion(e.target.checked)} />
              Occlusion sensitivity map
            </label>
            <input
              type="range"
              min={0.1}
              max={1}
              step={0.05}
              value={occOpacity}
              onChange={(e) => setOccOpacity(Number(e.target.value))}
              aria-label="Occlusion map opacity"
              className="lt-range w-full"
            />
          </Panel>

          <Panel className="p-3 space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-medium">Why this class (real occlusion)</span>
              {occRunning && (
                <Button size="sm" variant="pencil" onClick={() => cancelOccRef.current?.()}>
                  Cancel
                </Button>
              )}
            </div>
            <p className="text-[11px] text-[var(--graphite)]">
              Masks a 4×4 grid one patch at a time and re-runs the classifier in the worker. Warm luminance marks patches whose removal lowered the score.
            </p>
            <div className="flex flex-wrap gap-1.5">
              {print.domainOutput?.topK.slice(0, 4).map((k) => (
                <Button key={`s-${k.label}`} size="sm" disabled={occRunning} onClick={() => runOcclusionForClass(k.label, "siglip")}>
                  SigLIP: {k.label.replaceAll("_", " ")}
                </Button>
              ))}
              {print.vitOutput?.topK.slice(0, 3).map((k) => (
                <Button key={`v-${k.label}`} size="sm" disabled={occRunning} onClick={() => runOcclusionForClass(k.label, "vit")}>
                  ViT: {k.label}
                </Button>
              ))}
            </div>
            {occGrid && (
              <p className="text-[11px] text-[var(--graphite)]">
                Method: patch occlusion (4×4) · Class: {occGrid.targetClass} · {occGrid.done ? "Complete" : "Running..."}
              </p>
            )}
          </Panel>

          <Panel className="p-3 space-y-2.5">
            <div className="font-medium">Stress dials (ViT-1K re-run)</div>
            <label className="block space-y-1">
              <span className="flex justify-between text-[var(--graphite)]"><span>Brightness</span><span className="tabular-nums">{brightness.toFixed(2)}×</span></span>
              <input type="range" min={0.4} max={1.8} step={0.1} value={brightness} onChange={(e) => setBrightness(Number(e.target.value))} className="lt-range w-full" />
            </label>
            <label className="block space-y-1">
              <span className="flex justify-between text-[var(--graphite)]"><span>Blur</span><span className="tabular-nums">{blurPx}px</span></span>
              <input type="range" min={0} max={12} step={1} value={blurPx} onChange={(e) => setBlurPx(Number(e.target.value))} className="lt-range w-full" />
            </label>
            <label className="block space-y-1">
              <span className="flex justify-between text-[var(--graphite)]"><span>Rotation</span><span className="tabular-nums">{rotationDeg}°</span></span>
              <input type="range" min={-45} max={45} step={5} value={rotationDeg} onChange={(e) => setRotationDeg(Number(e.target.value))} className="lt-range w-full" />
            </label>
            <label className="block space-y-1">
              <span className="flex justify-between text-[var(--graphite)]"><span>JPEG quality</span><span className="tabular-nums">{Math.round(jpegQuality * 100)}%</span></span>
              <input type="range" min={0.1} max={0.95} step={0.05} value={jpegQuality} onChange={(e) => setJpegQuality(Number(e.target.value))} className="lt-range w-full" />
            </label>
            <Button size="sm" variant="paper" disabled={stressRunning} onClick={() => runMaskedOrStressedVit(`b=${brightness},blur=${blurPx},rot=${rotationDeg},q=${jpegQuality}`)}>
              {stressRunning ? "Running..." : "Evaluate perturbed image"}
            </Button>
            {maskedScore && <p className="text-[11px] tabular-nums text-[var(--paper)]">{maskedScore}</p>}
            {stressHistory.length > 0 && (
              <ul className="space-y-1 pt-1 border-t border-[var(--line)] text-[11px] tabular-nums">
                {stressHistory.map((h, i) => {
                  const flipped = baseVitLabel && h.label.toLowerCase() !== baseVitLabel.toLowerCase();
                  return (
                    <li key={i} className={`flex justify-between ${flipped ? "text-[var(--safelight)]" : "text-[var(--graphite)]"}`}>
                      <span className="truncate pr-2">{h.param}</span>
                      <span>{h.label} {(h.score * 100).toFixed(0)}%{flipped ? " (flip)" : ""}</span>
                    </li>
                  );
                })}
              </ul>
            )}
          </Panel>
        </aside>
      </div>
    </div>
  );
}
