"use client";

import { useState } from "react";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";
import { Button, Panel, StateMark } from "@/ui/Primitives";

export function LineupPanel() {
  const prints = useWorkbenchStore((s) => s.prints);
  const objectUrls = useWorkbenchStore((s) => s.objectUrls);
  const selectedIds = useWorkbenchStore((s) => s.selectedIds);
  const setLoupePrintId = useWorkbenchStore((s) => s.setLoupePrintId);

  const [onlyDisagreements, setOnlyDisagreements] = useState(false);
  const [syncZoom, setSyncZoom] = useState(1);
  const [syncPan, setSyncPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState<{ x: number; y: number } | null>(null);

  const hasDisagreement = (p: (typeof prints)[number]) => {
    if (!p.domainOutput || !p.vitOutput) return false;
    const a = p.domainOutput.label.toLowerCase().replaceAll("_", " ");
    const b = p.vitOutput.label.toLowerCase();
    return !(a.includes(b) || b.includes(a));
  };

  const candidates = onlyDisagreements ? prints.filter(hasDisagreement) : prints;
  const activePrint =
    prints.find((p) => p.id === selectedIds[0]) ?? candidates[0] ?? null;

  return (
    <div className="flex h-full flex-col gap-4 p-4 overflow-y-auto">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-[14px] font-semibold">Lineup</h2>
          <p className="text-[12px] text-[var(--graphite)]">
            Synchronized inspection across models. SigLIP similarities and ViT softmax scores stay on separate scales.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button
            size="sm"
            variant={onlyDisagreements ? "paper" : "default"}
            onClick={() => setOnlyDisagreements((v) => !v)}
          >
            Disagreements only ({prints.filter(hasDisagreement).length})
          </Button>
          <Button
            size="sm"
            onClick={() => {
              setSyncZoom(1);
              setSyncPan({ x: 0, y: 0 });
            }}
          >
            Reset view
          </Button>
        </div>
      </div>

      {activePrint ? (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {[
            {
              title: "SigLIP-B/16 (similarity)",
              out: activePrint.domainOutput,
              kind: "similarity",
            },
            {
              title: "ViT-B/16-1K (softmax)",
              out: activePrint.vitOutput,
              kind: "probability",
            },
            {
              title: "DETR-ResNet-50 (detector)",
              out: activePrint.detrOutput,
              kind: "detector_score",
            },
          ].map(({ title, out, kind }) => (
            <Panel key={title} className="overflow-hidden flex flex-col">
              <div className="flex items-center justify-between border-b border-[var(--line)] px-3 py-2 text-[12px]">
                <span className="font-medium truncate">{title}</span>
                {out && (
                  <span className="text-[11px] text-[var(--graphite)] tabular-nums shrink-0">
                    {out.latencyMs} ms · {out.coldRun ? "cold" : "warm"} · {out.backend}
                  </span>
                )}
              </div>
              <div
                className="relative h-56 overflow-hidden bg-[var(--well)] cursor-grab active:cursor-grabbing"
                onWheel={(e) => {
                  e.preventDefault();
                  setSyncZoom((z) => Math.max(1, Math.min(4, z - e.deltaY * 0.002)));
                }}
                onPointerDown={(e) => setDragging({ x: e.clientX - syncPan.x, y: e.clientY - syncPan.y })}
                onPointerMove={(e) => {
                  if (dragging) setSyncPan({ x: e.clientX - dragging.x, y: e.clientY - dragging.y });
                }}
                onPointerUp={() => setDragging(null)}
              >
                {(objectUrls[activePrint.id] ?? activePrint.sampleUrl) && (
                  <img
                    src={objectUrls[activePrint.id] ?? activePrint.sampleUrl}
                    alt={activePrint.fileName}
                    draggable={false}
                    className="h-full w-full object-contain select-none"
                    style={{
                      transform: `translate(${syncPan.x}px, ${syncPan.y}px) scale(${syncZoom})`,
                    }}
                  />
                )}
              </div>
              <div className="p-3 space-y-1.5 text-[12px]">
                {out ? (
                  <>
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="font-medium">{out.label.replaceAll("_", " ")}</span>
                      <span className="tabular-nums text-[var(--graphite)]">
                        {kind === "probability" ? `${(out.score * 100).toFixed(1)}%` : out.score.toFixed(3)}
                      </span>
                    </div>
                    <ul className="space-y-0.5 text-[11px] text-[var(--graphite)]">
                      {out.topK.slice(0, 4).map((item, idx) => (
                        <li key={`${item.label}-${idx}`} className="flex justify-between">
                          <span className="truncate pr-2">{item.label.replaceAll("_", " ")}</span>
                          <span className="tabular-nums">
                            {kind === "probability" ? `${(item.score * 100).toFixed(1)}%` : item.score.toFixed(3)}
                          </span>
                        </li>
                      ))}
                    </ul>
                  </>
                ) : (
                  <p className="text-[var(--graphite)]">Not run for this print.</p>
                )}
              </div>
            </Panel>
          ))}
        </div>
      ) : (
        <Panel className="p-6 text-[var(--graphite)]">
          No prints match this filter. Open prints in Inspect first.
        </Panel>
      )}

      {candidates.length > 0 && (
        <div className="space-y-2">
          <div className="text-[12px] text-[var(--graphite)]">Set ({candidates.length})</div>
          <div className="table-wrapper" tabIndex={0} role="region" aria-label="Lineup print list">
            <table className="w-full text-left text-[12px]">
              <thead className="border-b border-[var(--line)] text-[var(--graphite)]">
                <tr>
                  <th scope="col" className="py-1.5 pr-3 font-medium">Print</th>
                  <th scope="col" className="py-1.5 pr-3 font-medium">State</th>
                  <th scope="col" className="py-1.5 pr-3 font-medium">SigLIP top</th>
                  <th scope="col" className="py-1.5 pr-3 font-medium">ViT-1K top</th>
                  <th scope="col" className="py-1.5 font-medium">Match</th>
                </tr>
              </thead>
              <tbody>
                {candidates.map((p) => {
                  const disagree = hasDisagreement(p);
                  return (
                    <tr
                      key={p.id}
                      onClick={() => useWorkbenchStore.getState().setSelectedIds([p.id])}
                      onDoubleClick={() => setLoupePrintId(p.id)}
                      className={`border-b border-[var(--line)]/50 cursor-pointer hover:bg-[var(--well)] ${
                        activePrint?.id === p.id ? "bg-[var(--well)]" : ""
                      }`}
                    >
                      <td className="py-1.5 pr-3">{p.fileName}</td>
                      <td className="py-1.5 pr-3"><StateMark state={p.state} /></td>
                      <td className="py-1.5 pr-3">{p.domainOutput?.label ?? "-"}</td>
                      <td className="py-1.5 pr-3">{p.vitOutput?.label ?? "-"}</td>
                      <td className={`py-1.5 ${disagree ? "text-[var(--safelight)]" : "text-[var(--graphite)]"}`}>
                        {p.domainOutput && p.vitOutput ? (disagree ? "Differs" : "Aligned") : "-"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
