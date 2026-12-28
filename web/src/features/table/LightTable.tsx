"use client";

import { useMemo, useRef, useState } from "react";
import { motion } from "framer-motion";
import { classifyWithThreshold } from "@/domain/calibration";
import type { GroupByMode, PrintRecord } from "@/domain/types";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";
import { Button, StateMark } from "@/ui/Primitives";

function effectiveState(p: PrintRecord, thresholdOverride: number | null) {
  if (
    thresholdOverride !== null &&
    p.routing &&
    (p.state === "accepted" || p.state === "unsure")
  ) {
    return classifyWithThreshold(p.routing.score, p.state, thresholdOverride);
  }
  return p.state;
}

function groupKeyFor(p: PrintRecord, groupBy: GroupByMode, thr: number | null): string {
  if (groupBy === "domain") return p.routing?.category ?? "Unrouted";
  if (groupBy === "label") return (p.domainOutput?.label ?? p.vitOutput?.label ?? "Unclassified").replaceAll("_", " ");
  if (groupBy === "state") return effectiveState(p, thr);
  const s = p.routing?.score ?? 0;
  if (s >= 0.7) return "Similarity >= 0.70";
  if (s >= 0.4) return "Similarity 0.40 – 0.69";
  if (s > 0) return "Similarity < 0.40";
  return "No score yet";
}

export function LightTable({
  prints,
  onRunPrint,
}: {
  prints: PrintRecord[];
  onRunPrint: (p: PrintRecord) => void;
}) {
  const objectUrls = useWorkbenchStore((s) => s.objectUrls);
  const selectedIds = useWorkbenchStore((s) => s.selectedIds);
  const setSelectedIds = useWorkbenchStore((s) => s.setSelectedIds);
  const setLoupePrintId = useWorkbenchStore((s) => s.setLoupePrintId);
  const groupBy = useWorkbenchStore((s) => s.groupBy);
  const viewMode = useWorkbenchStore((s) => s.viewMode);
  const setViewMode = useWorkbenchStore((s) => s.setViewMode);
  const thresholdOverride = useWorkbenchStore((s) => s.thresholdOverride);

  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [panning, setPanning] = useState<{ x: number; y: number } | null>(null);
  const surfaceRef = useRef<HTMLDivElement>(null);

  const grouped = useMemo(() => {
    const map = new Map<string, PrintRecord[]>();
    for (const p of prints) {
      const k = groupKeyFor(p, groupBy, thresholdOverride);
      const arr = map.get(k) ?? [];
      arr.push(p);
      map.set(k, arr);
    }
    return Array.from(map.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  }, [prints, groupBy, thresholdOverride]);

  if (viewMode === "list") {
    return (
      <div className="flex h-full flex-col">
        <div className="flex items-center justify-between border-b border-[var(--line)] px-4 py-2 text-[12px]">
          <span className="text-[var(--graphite)] tabular-nums">{prints.length} prints</span>
          <Button size="sm" onClick={() => setViewMode("table")}>Table view</Button>
        </div>
        <div className="table-wrapper flex-1 p-4" tabIndex={0} role="region" aria-label="Accessible print list">
          <table className="w-full text-left text-[12px]">
            <thead className="border-b border-[var(--line)] text-[var(--graphite)]">
              <tr>
                <th scope="col" className="py-2 pr-3 font-medium">File</th>
                <th scope="col" className="py-2 pr-3 font-medium">State</th>
                <th scope="col" className="py-2 pr-3 font-medium">Domain</th>
                <th scope="col" className="py-2 pr-3 font-medium">Label</th>
                <th scope="col" className="py-2 pr-3 font-medium">Score (scale)</th>
                <th scope="col" className="py-2 font-medium">Action</th>
              </tr>
            </thead>
            <tbody>
              {prints.map((p) => (
                <tr key={p.id} className="border-b border-[var(--line)]/60">
                  <td className="py-2 pr-3">{p.fileName}</td>
                  <td className="py-2 pr-3"><StateMark state={effectiveState(p, thresholdOverride)} /></td>
                  <td className="py-2 pr-3">{p.routing?.category ?? "-"}</td>
                  <td className="py-2 pr-3">{p.domainOutput?.label?.replaceAll("_", " ") ?? "-"}</td>
                  <td className="py-2 pr-3 tabular-nums">
                    {p.domainOutput ? `${p.domainOutput.score.toFixed(3)} (${p.domainOutput.scoreKind})` : "-"}
                  </td>
                  <td className="py-2 flex gap-2">
                    <Button size="sm" onClick={() => setLoupePrintId(p.id)}>Loupe</Button>
                    {p.state === "idle" && (
                      <Button size="sm" onClick={() => onRunPrint(p)}>Run</Button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    );
  }

  return (
    <div className="relative flex h-full flex-col overflow-hidden bg-[var(--surround)]">
      {/* Minimal top strip */}
      <div className="z-10 flex items-center justify-between border-b border-[var(--line)] bg-[var(--panel)]/95 px-3 py-1.5 text-[12px]">
        <div className="flex items-center gap-3 text-[var(--graphite)] tabular-nums">
          <span>{prints.length} print{prints.length === 1 ? "" : "s"}</span>
          <span>{Math.round(zoom * 100)}%</span>
        </div>
        <div className="flex items-center gap-1.5">
          <Button size="sm" onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.15).toFixed(2))))}>−</Button>
          <Button size="sm" onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }); }}>Fit</Button>
          <Button size="sm" onClick={() => setZoom((z) => Math.min(2.5, Number((z + 0.15).toFixed(2))))}>+</Button>
          <Button size="sm" onClick={() => setViewMode("list")}>List</Button>
        </div>
      </div>

      {/* Pannable, zoomable contact-sheet table */}
      <div
        ref={surfaceRef}
        className="relative flex-1 overflow-auto cursor-grab active:cursor-grabbing p-6"
        onWheel={(e) => {
          if (e.ctrlKey || e.metaKey) {
            e.preventDefault();
            setZoom((z) => Math.max(0.5, Math.min(2.5, z - e.deltaY * 0.002)));
          }
        }}
        onPointerDown={(e) => {
          if (e.target === e.currentTarget) {
            setPanning({ x: e.clientX - pan.x, y: e.clientY - pan.y });
          }
        }}
        onPointerMove={(e) => {
          if (panning) setPan({ x: e.clientX - panning.x, y: e.clientY - panning.y });
        }}
        onPointerUp={() => setPanning(null)}
        onPointerCancel={() => setPanning(null)}
      >
        <div
          className="space-y-8 origin-top-left"
          style={{
            transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
          }}
        >
          {grouped.length === 0 ? (
            <div className="rounded-[2px] border border-dashed border-[var(--line)] p-12 text-center text-[var(--graphite)] max-w-md mx-auto">
              Drop images or a folder onto the table, or press Ctrl/Cmd+K.
            </div>
          ) : (
            grouped.map(([groupName, groupPrints]) => (
              <section key={groupName} className="space-y-3">
                <div className="flex items-baseline justify-between border-b border-[var(--line)] pb-1 max-w-4xl">
                  <h2 className="text-[13px] font-medium text-[var(--paper)] capitalize">
                    {groupName}
                  </h2>
                  <span className="text-[12px] text-[var(--graphite)] tabular-nums">
                    {groupPrints.length}
                  </span>
                </div>
                <div className="flex flex-wrap gap-4">
                  {groupPrints.map((p) => {
                    const st = effectiveState(p, thresholdOverride);
                    const selected = selectedIds.includes(p.id);
                    const hasCorrection = Boolean(p.correction);
                    const url = objectUrls[p.id] ?? p.sampleUrl;
                    return (
                      <motion.div
                        key={p.id}
                        layout
                        transition={{ duration: 0.22 }}
                        role="button"
                        tabIndex={0}
                        aria-pressed={selected}
                        aria-label={`${p.fileName}, ${st}`}
                        onClick={() => setSelectedIds([p.id])}
                        onDoubleClick={() => {
                          setSelectedIds([p.id]);
                          if (p.state === "idle") onRunPrint(p);
                          setLoupePrintId(p.id);
                        }}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") {
                            setSelectedIds([p.id]);
                            if (p.state === "idle") onRunPrint(p);
                            setLoupePrintId(p.id);
                          }
                        }}
                        className={`w-48 rounded-[2px] bg-[var(--panel)] p-1.5 border transition-colors cursor-pointer ${
                          selected
                            ? "border-[var(--pencil)]"
                            : st === "unsure" || st === "outside_domain"
                            ? "border-[var(--safelight)]"
                            : "border-[var(--line)]"
                        }`}
                      >
                        <div className="relative aspect-[4/3] bg-[var(--well)] overflow-hidden rounded-[2px]">
                          {url && (
                            <img
                              src={url}
                              alt={p.fileName}
                              draggable={false}
                              className="h-full w-full object-cover"
                            />
                          )}
                          {/* Grease-pencil corner mark for human corrections */}
                          {hasCorrection && (
                            <span
                              title={`Human mark: ${p.correction?.decision}`}
                              className="absolute top-1.5 right-1.5 h-3 w-3 rounded-full border-2 border-[var(--pencil)] bg-[var(--well)]"
                            />
                          )}
                          {st === "unsure" && (
                            <span className="absolute bottom-1.5 left-1.5 bg-[var(--well)] border border-[var(--safelight)] px-1.5 py-0.5 text-[10px] text-[var(--safelight)]">
                              Unsure
                            </span>
                          )}
                          {st === "outside_domain" && (
                            <span className="absolute bottom-1.5 left-1.5 bg-[var(--well)] border border-[var(--safelight)] px-1.5 py-0.5 text-[10px] text-[var(--safelight)]">
                              Outside
                            </span>
                          )}
                        </div>
                        <div className="mt-1.5 px-0.5 space-y-0.5 text-[12px]">
                          <div className="truncate text-[var(--paper)]">{p.fileName}</div>
                          <div className="flex items-center justify-between text-[11px] text-[var(--graphite)] tabular-nums">
                            <span className="truncate pr-1">
                              {p.domainOutput?.label.replaceAll("_", " ") ?? st}
                            </span>
                            {p.domainOutput && <span>{p.domainOutput.score.toFixed(2)}</span>}
                          </div>
                        </div>
                      </motion.div>
                    );
                  })}
                </div>
              </section>
            ))
          )}
        </div>
      </div>

      {/* Minimap indicator */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute bottom-3 right-3 h-14 w-20 rounded-[2px] border border-[var(--line)] bg-[var(--well)]/90 p-1 flex flex-wrap gap-0.5 content-start overflow-hidden"
      >
        {prints.slice(0, 48).map((p) => (
          <span
            key={p.id}
            className="h-1.5 w-1.5"
            style={{
              backgroundColor: selectedIds.includes(p.id)
                ? "var(--pencil)"
                : p.state === "unsure" || p.state === "outside_domain"
                ? "var(--safelight)"
                : "var(--graphite)",
            }}
          />
        ))}
      </div>
    </div>
  );
}
