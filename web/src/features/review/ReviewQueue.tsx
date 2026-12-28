"use client";

import { useEffect, useMemo, useState } from "react";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";
import { Button, KeyHint, Panel, StateMark } from "@/ui/Primitives";

function downloadFile(name: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

export function ReviewQueue() {
  const prints = useWorkbenchStore((s) => s.prints);
  const objectUrls = useWorkbenchStore((s) => s.objectUrls);
  const applyCorrection = useWorkbenchStore((s) => s.applyCorrection);
  const undo = useWorkbenchStore((s) => s.undo);

  const [cursor, setCursor] = useState(0);
  const [labelDraft, setLabelDraft] = useState("");

  // Order by uncertainty (unsure / outside_domain first, then lowest score).
  const ordered = useMemo(() => {
    const rank = (s: string) =>
      s === "unsure" ? 0 : s === "outside_domain" ? 1 : s === "failed" ? 2 : 3;
    return [...prints].sort((a, b) => {
      const ra = rank(a.state);
      const rb = rank(b.state);
      if (ra !== rb) return ra - rb;
      return (a.routing?.score ?? 0) - (b.routing?.score ?? 0);
    });
  }, [prints]);

  const current = ordered[cursor] ?? ordered[0] ?? null;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!current) return;
      if ((e.target as HTMLElement)?.tagName === "INPUT") return;
      const k = e.key.toLowerCase();
      if (k === "arrowright" || k === "arrowdown") {
        setCursor((c) => Math.min(ordered.length - 1, c + 1));
      } else if (k === "arrowleft" || k === "arrowup") {
        setCursor((c) => Math.max(0, c - 1));
      } else if (k === "a") {
        applyCorrection(current.id, {
          decision: "accept",
          correctedDomain: current.routing?.category,
          correctedLabel: current.domainOutput?.label,
          updatedAt: new Date().toISOString(),
        });
      } else if (k === "c") {
        applyCorrection(current.id, {
          decision: "correct",
          correctedDomain: current.routing?.category,
          correctedLabel: labelDraft.trim() || current.vitOutput?.label,
          updatedAt: new Date().toISOString(),
        });
        setLabelDraft("");
      } else if (k === "r") {
        applyCorrection(current.id, {
          decision: "reject",
          updatedAt: new Date().toISOString(),
        });
      } else if (k === "u") {
        undo();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [current, ordered.length, applyCorrection, undo, labelDraft]);

  const exportCsv = () => {
    const header = "id,file_name,state,domain,predicted_label,score,decision,corrected_label,updated_at";
    const esc = (v: unknown) => `"${String(v ?? "").replaceAll('"', '""')}"`;
    const rows = prints
      .filter((p) => p.correction)
      .map((p) =>
        [
          p.id,
          p.fileName,
          p.state,
          p.routing?.category ?? "",
          p.domainOutput?.label ?? "",
          p.domainOutput?.score ?? "",
          p.correction?.decision ?? "",
          p.correction?.correctedLabel ?? "",
          p.correction?.updatedAt ?? "",
        ]
          .map(esc)
          .join(",")
      );
    downloadFile("aperture_review_corrections.csv", [header, ...rows].join("\n"), "text/csv");
  };

  const exportManifestJson = () => {
    const payload = prints
      .filter((p) => p.correction)
      .map((p) => ({
        file_name: p.fileName,
        decision: p.correction?.decision,
        domain: p.correction?.correctedDomain ?? p.routing?.category,
        label: p.correction?.correctedLabel ?? p.domainOutput?.label,
        updated_at: p.correction?.updatedAt,
      }));
    downloadFile("aperture_retrain_manifest.json", JSON.stringify(payload, null, 2), "application/json");
  };

  const reviewedCount = prints.filter((p) => p.correction).length;

  return (
    <div className="flex h-full flex-col gap-4 p-4 overflow-y-auto">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-[14px] font-semibold">Review queue</h2>
          <p className="text-[12px] text-[var(--graphite)]">
            Ordered by uncertainty. {reviewedCount} / {prints.length} marked.
          </p>
        </div>
        <div className="flex gap-2">
          <Button size="sm" disabled={reviewedCount === 0} onClick={exportCsv}>Export CSV</Button>
          <Button size="sm" disabled={reviewedCount === 0} onClick={exportManifestJson}>Export manifest JSON</Button>
        </div>
      </div>

      {current ? (
        <div className="grid grid-cols-1 md:grid-cols-12 gap-4">
          <div className="md:col-span-7 flex items-center justify-center rounded-[2px] border border-[var(--line)] bg-[var(--well)] p-3 min-h-[280px]">
            {(objectUrls[current.id] ?? current.sampleUrl) && (
              <img src={objectUrls[current.id] ?? current.sampleUrl} alt={current.fileName} className="max-h-[420px] object-contain" />
            )}
          </div>
          <Panel className="md:col-span-5 p-4 space-y-4">
            <div className="flex items-center justify-between text-[12px]">
              <span className="tabular-nums text-[var(--graphite)]">{cursor + 1} / {ordered.length}</span>
              <StateMark state={current.state} />
            </div>
            <div>
              <div className="font-medium truncate">{current.fileName}</div>
              <div className="text-[12px] text-[var(--graphite)] mt-0.5">
                SigLIP: {current.domainOutput?.label.replaceAll("_", " ") ?? "-"} · ViT: {current.vitOutput?.label ?? "-"}
              </div>
              {current.correction && (
                <div className="mt-2 border border-[var(--pencil)] px-2 py-1 text-[12px] text-[var(--pencil)]">
                  Human mark: {current.correction.decision} {current.correction.correctedLabel ? `→ ${current.correction.correctedLabel}` : ""}
                </div>
              )}
            </div>

            <input
              type="text"
              value={labelDraft}
              onChange={(e) => setLabelDraft(e.target.value)}
              placeholder="Correct label"
              aria-label="Correct label"
              className="w-full rounded-[2px] border border-[var(--line)] bg-[var(--well)] px-2.5 py-1.5 text-[12px]"
            />

            <div className="flex flex-wrap gap-2">
              <Button variant="paper" onClick={() => applyCorrection(current.id, { decision: "accept", correctedDomain: current.routing?.category, correctedLabel: current.domainOutput?.label, updatedAt: new Date().toISOString() })}>
                Accept <KeyHint>A</KeyHint>
              </Button>
              <Button variant="pencil" onClick={() => { applyCorrection(current.id, { decision: "correct", correctedDomain: current.routing?.category, correctedLabel: labelDraft.trim() || current.vitOutput?.label, updatedAt: new Date().toISOString() }); setLabelDraft(""); }}>
                Correct <KeyHint>C</KeyHint>
              </Button>
              <Button onClick={() => applyCorrection(current.id, { decision: "reject", updatedAt: new Date().toISOString() })}>
                Reject <KeyHint>R</KeyHint>
              </Button>
              <Button variant="ghost" onClick={undo}>
                Undo <KeyHint>U</KeyHint>
              </Button>
            </div>
          </Panel>
        </div>
      ) : (
        <Panel className="p-6 text-[var(--graphite)]">No prints queued for review.</Panel>
      )}
    </div>
  );
}
