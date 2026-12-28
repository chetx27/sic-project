"use client";

import dynamic from "next/dynamic";
import { useMemo, useState } from "react";
import { classifyWithThreshold } from "@/domain/calibration";
import type { GroupByMode } from "@/domain/types";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";
import { Button, StateMark } from "@/ui/Primitives";
import { SiteShell } from "@/features/shell/SiteShell";
import { LightTable } from "@/features/table/LightTable";

const ReviewQueue = dynamic(() => import("@/features/review/ReviewQueue").then((m) => m.ReviewQueue), {
  ssr: false,
});
const LoupeView = dynamic(() => import("@/features/loupe/LoupeView").then((m) => m.LoupeView), {
  ssr: false,
});

export default function WorkbenchPage() {
  const [tab, setTab] = useState<"table" | "review">("table");
  const prints = useWorkbenchStore((s) => s.prints);
  const objectUrls = useWorkbenchStore((s) => s.objectUrls);
  const selectedIds = useWorkbenchStore((s) => s.selectedIds);
  const loupePrintId = useWorkbenchStore((s) => s.loupePrintId);
  const setLoupePrintId = useWorkbenchStore((s) => s.setLoupePrintId);
  const groupBy = useWorkbenchStore((s) => s.groupBy);
  const setGroupBy = useWorkbenchStore((s) => s.setGroupBy);
  const filterState = useWorkbenchStore((s) => s.filterState);
  const setFilterState = useWorkbenchStore((s) => s.setFilterState);
  const thresholdOverride = useWorkbenchStore((s) => s.thresholdOverride);
  const setThresholdOverride = useWorkbenchStore((s) => s.setThresholdOverride);
  const settings = useWorkbenchStore((s) => s.settings);

  const filtered = useMemo(() => {
    return prints.filter((p) => {
      const st =
        thresholdOverride !== null && p.routing && (p.state === "accepted" || p.state === "unsure")
          ? classifyWithThreshold(p.routing.score, p.state, thresholdOverride)
          : p.state;
      if (filterState !== "all" && st !== filterState) return false;
      return true;
    });
  }, [prints, filterState, thresholdOverride]);

  const activePrint = prints.find((p) => p.id === selectedIds[0]) ?? null;
  const loupePrint = prints.find((p) => p.id === loupePrintId) ?? null;

  return (
    <SiteShell>
      {(ctx) => (
        <div className="mx-auto max-w-[1440px] px-5 py-10 md:px-10 space-y-6">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div className="space-y-1">
              <p className="text-[0.875rem] text-[var(--graphite)]">Batch inspection</p>
              <h1 className="text-[2.25rem] font-semibold tracking-tight text-[var(--paper)]">
                Light table &amp; review queue
              </h1>
            </div>
            <div className="flex items-center gap-2">
              <Button variant={tab === "table" ? "paper" : "default"} onClick={() => setTab("table")}>
                Contact table
              </Button>
              <Button variant={tab === "review" ? "paper" : "default"} onClick={() => setTab("review")}>
                Review queue
              </Button>
            </div>
          </div>

          <div className="border border-[var(--line)] rounded-[2px] overflow-hidden flex flex-col h-[min(78dvh,760px)] bg-[var(--surround)]">
            <div className="flex-1 grid grid-cols-1 lg:grid-cols-[200px_1fr_270px] min-h-0 overflow-hidden">
              <aside className="hidden lg:flex flex-col gap-5 border-r border-[var(--line)] bg-[var(--panel)] p-4 overflow-y-auto text-[0.875rem]">
                <div className="space-y-1">
                  <div className="font-medium text-[var(--paper)] mb-1.5">Group by</div>
                  {(["domain", "label", "state", "score"] as GroupByMode[]).map((g) => (
                    <button
                      key={g}
                      type="button"
                      onClick={() => setGroupBy(g)}
                      className={`block w-full rounded-[2px] px-2.5 py-1.5 text-left capitalize ${
                        groupBy === g ? "bg-[var(--elevated)] text-[var(--paper)] font-medium" : "text-[var(--graphite)] hover:text-[var(--paper)]"
                      }`}
                    >
                      {g}
                    </button>
                  ))}
                </div>
                <div className="space-y-1 border-t border-[var(--line)] pt-4">
                  <div className="font-medium text-[var(--paper)] mb-1.5">State</div>
                  {(["all", "accepted", "unsure", "outside_domain", "failed"] as const).map((st) => (
                    <button
                      key={st}
                      type="button"
                      onClick={() => setFilterState(st)}
                      className={`block w-full rounded-[2px] px-2.5 py-1.5 text-left ${
                        filterState === st ? "bg-[var(--elevated)] text-[var(--paper)] font-medium" : "text-[var(--graphite)] hover:text-[var(--paper)]"
                      }`}
                    >
                      {st.replaceAll("_", " ")}
                    </button>
                  ))}
                </div>
              </aside>

              <div className="min-h-0 overflow-hidden">
                {tab === "table" ? (
                  <LightTable prints={filtered} onRunPrint={ctx.runPrint} />
                ) : (
                  <ReviewQueue />
                )}
              </div>

              <aside className="hidden lg:flex flex-col gap-4 border-l border-[var(--line)] bg-[var(--panel)] p-4 overflow-y-auto text-[0.875rem]">
                <div className="font-medium text-[var(--paper)]">Selected</div>
                {activePrint ? (
                  <div className="space-y-3">
                    <div className="font-medium truncate">{activePrint.fileName}</div>
                    <StateMark state={activePrint.state} />
                    <div className="flex flex-wrap gap-2">
                      <Button size="sm" variant="paper" onClick={() => ctx.runPrint(activePrint)}>Run</Button>
                      <Button size="sm" onClick={() => setLoupePrintId(activePrint.id)}>Open loupe</Button>
                    </div>
                    {activePrint.routing && (
                      <p className="text-[0.8125rem] text-[var(--graphite)] tabular-nums">
                        {activePrint.routing.category} · {activePrint.routing.score.toFixed(3)} · {activePrint.routing.backend}
                      </p>
                    )}
                    {activePrint.errorMessage && (
                      <p className="text-[0.8125rem] text-[var(--pencil)]">{activePrint.errorMessage}</p>
                    )}
                  </div>
                ) : (
                  <p className="text-[var(--graphite)]">Select any print to view details.</p>
                )}
              </aside>
            </div>

            <div className="flex h-12 shrink-0 items-center justify-between gap-4 border-t border-[var(--line)] bg-[var(--panel)] px-4 text-[0.8125rem]">
              <div className="flex items-center gap-3 min-w-0">
                {ctx.jobProgress ? (
                  <>
                    <span className="truncate">{ctx.jobProgress.text}</span>
                    <Button size="sm" variant="pencil" onClick={() => ctx.cancelJob(ctx.jobProgress!.jobId)}>
                      Cancel
                    </Button>
                  </>
                ) : (
                  <span className="text-[var(--graphite)]">Double-click any print for Loupe</span>
                )}
              </div>
              <label className="hidden sm:flex items-center gap-2.5 text-[var(--graphite)]">
                <span>Threshold</span>
                <input
                  type="range"
                  min={0.05}
                  max={0.9}
                  step={0.01}
                  value={thresholdOverride ?? settings.minSimilarity}
                  onChange={(e) => setThresholdOverride(Number(e.target.value))}
                  className="lt-range w-32"
                />
                <span className="tabular-nums w-9 text-right text-[var(--paper)]">
                  {(thresholdOverride ?? settings.minSimilarity).toFixed(2)}
                </span>
              </label>
            </div>
          </div>

          {loupePrint && (objectUrls[loupePrint.id] ?? loupePrint.sampleUrl) && (
            <LoupeView
              print={loupePrint}
              imageUrl={objectUrls[loupePrint.id] ?? loupePrint.sampleUrl!}
              onClose={() => setLoupePrintId(null)}
            />
          )}
        </div>
      )}
    </SiteShell>
  );
}
