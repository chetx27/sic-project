"use client";

import dynamic from "next/dynamic";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CORE_DOMAINS, MODEL_SPECS } from "@/inference/registry";
import { inferenceClient, srcToBitmap } from "@/inference/client";
import { classifyWithThreshold } from "@/domain/calibration";
import { ShortcutBaselinesSchema } from "@/domain/schemas";
import type { GroupByMode, PrintRecord, WorkbenchMode } from "@/domain/types";
import {
  listStoredPrints,
  loadCustomDomainsIDB,
  loadEvaluationBundleIDB,
  loadSettingsIDB,
  migrateLegacyLocalStorage,
} from "@/storage/db";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";
import { getDomainDisclaimer, getDomainFact } from "@/domain/domainFacts";
import { Button, KeyHint, StateMark } from "@/ui/Primitives";
import { LightTable } from "@/features/table/LightTable";
import { CommandMenu } from "./CommandMenu";

const LoupeView = dynamic(() => import("@/features/loupe/LoupeView").then((m) => m.LoupeView), {
  ssr: false,
});
const LineupPanel = dynamic(() => import("@/features/lineup/LineupPanel").then((m) => m.LineupPanel), {
  ssr: false,
});
const EvaluationLab = dynamic(() => import("@/features/eval/EvaluationLab").then((m) => m.EvaluationLab), {
  ssr: false,
});
const ReviewQueue = dynamic(() => import("@/features/review/ReviewQueue").then((m) => m.ReviewQueue), {
  ssr: false,
});

function makeSamplePrints(): PrintRecord[] {
  return CORE_DOMAINS.map((d) => ({
    id: `sample-${d.key}`,
    fileName: `${d.key}_sample.jpg`,
    createdAt: new Date().toISOString(),
    width: 0,
    height: 0,
    state: "idle" as const,
    routing: null,
    domainOutput: null,
    vitOutput: null,
    detrOutput: null,
    annotations: [],
    sampleUrl: d.sampleUrl,
    isSample: true,
  }));
}

export function Workbench() {
  const fileRef = useRef<HTMLInputElement>(null);
  const cancelMapRef = useRef<Map<string, () => void>>(new Map());

  const mode = useWorkbenchStore((s) => s.mode);
  const setMode = useWorkbenchStore((s) => s.setMode);
  const prints = useWorkbenchStore((s) => s.prints);
  const objectUrls = useWorkbenchStore((s) => s.objectUrls);
  const selectedIds = useWorkbenchStore((s) => s.selectedIds);
  const loupePrintId = useWorkbenchStore((s) => s.loupePrintId);
  const setLoupePrintId = useWorkbenchStore((s) => s.setLoupePrintId);
  const groupBy = useWorkbenchStore((s) => s.groupBy);
  const setGroupBy = useWorkbenchStore((s) => s.setGroupBy);
  const filterState = useWorkbenchStore((s) => s.filterState);
  const setFilterState = useWorkbenchStore((s) => s.setFilterState);
  const filterDomain = useWorkbenchStore((s) => s.filterDomain);
  const setFilterDomain = useWorkbenchStore((s) => s.setFilterDomain);
  const filterLabel = useWorkbenchStore((s) => s.filterLabel);
  const setFilterLabel = useWorkbenchStore((s) => s.setFilterLabel);
  const thresholdOverride = useWorkbenchStore((s) => s.thresholdOverride);
  const setThresholdOverride = useWorkbenchStore((s) => s.setThresholdOverride);
  const settings = useWorkbenchStore((s) => s.settings);
  const updateSettings = useWorkbenchStore((s) => s.updateSettings);
  const hydrateInitial = useWorkbenchStore((s) => s.hydrateInitial);
  const addPrint = useWorkbenchStore((s) => s.addPrint);
  const updatePrint = useWorkbenchStore((s) => s.updatePrint);
  const getAllDomains = useWorkbenchStore((s) => s.getAllDomains);
  const setCommandOpen = useWorkbenchStore((s) => s.setCommandOpen);
  const setShortcutsOpen = useWorkbenchStore((s) => s.setShortcutsOpen);

  const [jobProgress, setJobProgress] = useState<{ jobId: string; text: string; percent?: number } | null>(null);
  const [hydrationNote, setHydrationNote] = useState<string | null>(null);

  // Hydrate Dexie IndexedDB + one-time localStorage migration + real shortcut baselines
  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        await migrateLegacyLocalStorage();
        const [stored, savedSettings, customDomains, evalBundle, baselinesRes] = await Promise.all([
          listStoredPrints(),
          loadSettingsIDB(),
          loadCustomDomainsIDB(),
          loadEvaluationBundleIDB(),
          fetch("/metrics/shortcut_baselines.json"),
        ]);

        let parsedBaselines = null;
        if (baselinesRes.ok) {
          const check = ShortcutBaselinesSchema.safeParse(await baselinesRes.json());
          if (check.success) parsedBaselines = check.data;
        }

        if (!alive) return;
        const initialRows =
          stored.length > 0
            ? stored
            : makeSamplePrints().map((record) => ({ record }));

        hydrateInitial({
          prints: initialRows,
          settings: savedSettings,
          customDomains,
          evaluationBundle: evalBundle,
          shortcutBaselines: parsedBaselines,
        });
        if (typeof document !== "undefined") {
          if (savedSettings.theme === "system") document.documentElement.removeAttribute("data-theme");
          else document.documentElement.setAttribute("data-theme", savedSettings.theme);
        }
      } catch (err) {
        if (alive) setHydrationNote(`Storage initialization warning: ${(err as Error).message}`);
      }
    })();
    return () => {
      alive = false;
    };
  }, [hydrateInitial]);

  // Global keyboard shortcuts (1-4 modes, Cmd/Ctrl+K, ?)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCommandOpen(true);
        return;
      }
      if ((e.target as HTMLElement)?.tagName === "INPUT" || (e.target as HTMLElement)?.tagName === "TEXTAREA") return;
      if (e.key === "?") setShortcutsOpen(true);
      if (e.key === "1") setMode("inspect");
      if (e.key === "2") setMode("lineup");
      if (e.key === "3") setMode("eval");
      if (e.key === "4") setMode("review");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setCommandOpen, setShortcutsOpen, setMode]);

  const runPrint = useCallback(
    async (record: PrintRecord) => {
      const src = useWorkbenchStore.getState().objectUrls[record.id] ?? record.sampleUrl;
      if (!src) {
        updatePrint(record.id, { state: "failed", errorMessage: "Image blob missing." });
        return;
      }
      updatePrint(record.id, { state: "running", errorMessage: undefined });
      try {
        const { bitmap, width, height } = await srcToBitmap(src);
        updatePrint(record.id, { width, height });
        const jobId = `job-${record.id}-${Date.now()}`;
        const activeSettings = useWorkbenchStore.getState().settings;
        const cancel = inferenceClient.run(
          {
            type: "analyze",
            jobId,
            imageBitmap: bitmap,
            domains: getAllDomains(),
            minSimilarity: activeSettings.minSimilarity,
            minMargin: activeSettings.minMargin,
            preferWebGPU: activeSettings.preferWebGPU,
            runDetr: activeSettings.autoRunDetr,
          },
          (msg) => {
            if (msg.type === "progress") {
              const label = msg.file
                ? `Downloading ${msg.file}`
                : msg.stage;
              setJobProgress({ jobId, text: label, percent: msg.percent });
            } else if (msg.type === "analyze_result") {
              updatePrint(record.id, {
                state: msg.routing.state,
                routing: msg.routing,
                domainOutput: msg.domainOutput,
                vitOutput: msg.vitOutput,
                detrOutput: msg.detrOutput,
              });
              setJobProgress(null);
              cancelMapRef.current.delete(jobId);
            } else if (msg.type === "cancelled") {
              updatePrint(record.id, { state: "idle" });
              setJobProgress(null);
              cancelMapRef.current.delete(jobId);
            } else if (msg.type === "error") {
              updatePrint(record.id, { state: "failed", errorMessage: msg.message });
              setJobProgress(null);
              cancelMapRef.current.delete(jobId);
            }
          }
        );
        cancelMapRef.current.set(jobId, cancel);
      } catch (err) {
        updatePrint(record.id, { state: "failed", errorMessage: (err as Error).message });
        setJobProgress(null);
      }
    },
    [getAllDomains, updatePrint]
  );

  const ingestFiles = useCallback(
    async (files: FileList | null) => {
      if (!files || files.length === 0) return;
      for (const f of Array.from(files)) {
        const rec: PrintRecord = {
          id: `print-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          fileName: f.name,
          createdAt: new Date().toISOString(),
          width: 0,
          height: 0,
          state: "idle",
          routing: null,
          domainOutput: null,
          vitOutput: null,
          detrOutput: null,
          annotations: [],
        };
        addPrint(rec, f);
        // Sequential run keeps worker memory bounded.
        await runPrint(rec);
      }
    },
    [addPrint, runPrint]
  );

  const filteredPrints = useMemo(() => {
    return prints.filter((p) => {
      const st =
        thresholdOverride !== null && p.routing && (p.state === "accepted" || p.state === "unsure")
          ? classifyWithThreshold(p.routing.score, p.state, thresholdOverride)
          : p.state;
      if (filterState !== "all" && st !== filterState) return false;
      if (filterDomain !== "all" && (p.routing?.category ?? "unrouted") !== filterDomain) return false;
      if (filterLabel && (p.domainOutput?.label ?? p.vitOutput?.label) !== filterLabel) return false;
      return true;
    });
  }, [prints, filterState, filterDomain, filterLabel, thresholdOverride]);

  const activePrint = prints.find((p) => p.id === selectedIds[0]) ?? null;
  const loupePrint = prints.find((p) => p.id === loupePrintId) ?? null;

  const toggleTheme = () => {
    updateSettings({ ...settings, theme: settings.theme === "dark" ? "light" : "dark" });
  };

  return (
    <div
      className="flex h-dvh flex-col overflow-hidden bg-[var(--surround)] text-[var(--paper)]"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        ingestFiles(e.dataTransfer.files);
      }}
    >
      <input ref={fileRef} type="file" accept="image/*" multiple onChange={(e) => ingestFiles(e.target.files)} className="hidden" />

      {/* Compact Top Bar */}
      <header className="flex h-11 shrink-0 items-center justify-between border-b border-[var(--line)] bg-[var(--panel)] px-3">
        <div className="flex items-center gap-4">
          <span className="text-[13px] font-semibold tracking-tight">Aperture</span>
          <nav aria-label="Workspace modes" className="flex items-center gap-1">
            {(
              [
                ["inspect", "Inspect"],
                ["lineup", "Lineup"],
                ["eval", "Evaluation"],
                ["review", "Review"],
              ] as Array<[WorkbenchMode, string]>
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                aria-current={mode === k ? "page" : undefined}
                onClick={() => setMode(k)}
                className={`rounded-[2px] px-2.5 py-1 text-[12px] ${
                  mode === k
                    ? "bg-[var(--paper)] text-[var(--well)] font-medium"
                    : "text-[var(--graphite)] hover:text-[var(--paper)]"
                }`}
              >
                {label}
              </button>
            ))}
          </nav>
        </div>

        <div className="flex items-center gap-2">
          <Button size="sm" onClick={() => fileRef.current?.click()}>Add images</Button>
          <Button size="sm" variant="ghost" onClick={() => setCommandOpen(true)}>
            Commands <KeyHint>⌘K</KeyHint>
          </Button>
          <Button size="sm" variant="ghost" onClick={toggleTheme}>
            {settings.theme === "dark" ? "Light" : "Dark"}
          </Button>
        </div>
      </header>

      {/* Main 3-Pane Body */}
      <div className="flex-1 grid grid-cols-1 lg:grid-cols-[200px_1fr_290px] min-h-0 overflow-hidden">
        {/* Left Rail: Sets / Filter / Group */}
        <aside className="hidden lg:flex flex-col gap-4 border-r border-[var(--line)] bg-[var(--panel)] p-3 overflow-y-auto text-[12px]">
          <div className="space-y-1.5">
            <div className="font-medium text-[var(--paper)]">Group by</div>
            {(["domain", "label", "state", "score"] as GroupByMode[]).map((g) => (
              <button
                key={g}
                type="button"
                aria-pressed={groupBy === g}
                onClick={() => setGroupBy(g)}
                className={`block w-full rounded-[2px] px-2 py-1 text-left capitalize ${
                  groupBy === g ? "bg-[var(--well)] text-[var(--paper)]" : "text-[var(--graphite)] hover:text-[var(--paper)]"
                }`}
              >
                {g}
              </button>
            ))}
          </div>

          <div className="space-y-1.5 border-t border-[var(--line)] pt-3">
            <div className="font-medium text-[var(--paper)]">State filter</div>
            {(["all", "accepted", "unsure", "outside_domain", "failed"] as const).map((st) => (
              <button
                key={st}
                type="button"
                aria-pressed={filterState === st}
                onClick={() => setFilterState(st)}
                className={`block w-full rounded-[2px] px-2 py-1 text-left ${
                  filterState === st ? "bg-[var(--well)] text-[var(--paper)]" : "text-[var(--graphite)] hover:text-[var(--paper)]"
                }`}
              >
                {st.replaceAll("_", " ")}
              </button>
            ))}
          </div>

          <div className="space-y-1.5 border-t border-[var(--line)] pt-3">
            <div className="font-medium text-[var(--paper)]">Domain filter</div>
            {["all", "roads", "crops", "fruits", "animals", "outside_domain"].map((d) => (
              <button
                key={d}
                type="button"
                aria-pressed={filterDomain === d}
                onClick={() => setFilterDomain(d)}
                className={`block w-full rounded-[2px] px-2 py-1 text-left capitalize ${
                  filterDomain === d ? "bg-[var(--well)] text-[var(--paper)]" : "text-[var(--graphite)] hover:text-[var(--paper)]"
                }`}
              >
                {d.replaceAll("_", " ")}
              </button>
            ))}
            {filterLabel && (
              <Button size="sm" onClick={() => setFilterLabel(null)}>Clear label: {filterLabel}</Button>
            )}
          </div>

          <div className="mt-auto border-t border-[var(--line)] pt-3 text-[11px] text-[var(--graphite)] space-y-1">
            <div>Model sizes (downloaded on demand):</div>
            <div>SigLIP-B/16: ~{MODEL_SPECS.siglip.approxDownloadMB} MB</div>
            <div>ViT-1K: ~{MODEL_SPECS.vit.approxDownloadMB} MB</div>
            <div>DETR: ~{MODEL_SPECS.detr.approxDownloadMB} MB</div>
          </div>
        </aside>

        {/* Centre Workspace */}
        <main id="main-content" className="min-h-0 overflow-hidden bg-[var(--surround)]">
          {hydrationNote && (
            <div role="alert" className="border-b border-[var(--safelight)] bg-[var(--panel)] px-4 py-2 text-[12px] text-[var(--safelight)]">
              {hydrationNote}
            </div>
          )}
          {mode === "inspect" && <LightTable prints={filteredPrints} onRunPrint={runPrint} />}
          {mode === "lineup" && <LineupPanel />}
          {mode === "eval" && <EvaluationLab />}
          {mode === "review" && <ReviewQueue />}
        </main>

        {/* Right Rail: Evidence */}
        <aside className="hidden lg:flex flex-col gap-4 border-l border-[var(--line)] bg-[var(--panel)] p-3 overflow-y-auto text-[12px]">
          <div className="font-medium">Evidence</div>
          {!activePrint ? (
            <p className="text-[var(--graphite)]">Select a print on the table to inspect evidence.</p>
          ) : (
            <div className="space-y-4">
              <div className="space-y-1">
                <div className="truncate font-medium">{activePrint.fileName}</div>
                <StateMark state={activePrint.state} />
                {activePrint.state === "idle" && (
                  <div className="pt-2">
                    <Button variant="paper" size="sm" onClick={() => runPrint(activePrint)}>Run inspection</Button>
                  </div>
                )}
                {activePrint.state !== "idle" && (
                  <div className="pt-1">
                    <Button size="sm" onClick={() => setLoupePrintId(activePrint.id)}>Open in loupe</Button>
                  </div>
                )}
              </div>

              {activePrint.routing && (
                <div className="border-t border-[var(--line)] pt-3 space-y-1">
                  <div className="text-[var(--graphite)]">Answer (SigLIP router)</div>
                  <div>{activePrint.routing.category} · similarity {activePrint.routing.score.toFixed(3)}</div>
                  <div className="text-[11px] text-[var(--graphite)] tabular-nums">
                    margin {activePrint.routing.margin.toFixed(3)} · {activePrint.routing.backend} · {activePrint.routing.latencyMs} ms
                  </div>
                  {activePrint.routing.rejectionReason && (
                    <p className="text-[11px] text-[var(--safelight)]">{activePrint.routing.rejectionReason}</p>
                  )}
                </div>
              )}

              {activePrint.domainOutput && (
                <div className="border-t border-[var(--line)] pt-3 space-y-1">
                  <div className="text-[var(--graphite)]">Domain ranking (similarity)</div>
                  {activePrint.domainOutput.topK.slice(0, 4).map((k) => (
                    <div key={k.label} className="flex justify-between tabular-nums">
                      <span>{k.label.replaceAll("_", " ")}</span>
                      <span className="text-[var(--graphite)]">{k.score.toFixed(3)}</span>
                    </div>
                  ))}
                </div>
              )}

              {activePrint.vitOutput && (
                <div className="border-t border-[var(--line)] pt-3 space-y-1">
                  <div className="text-[var(--graphite)]">ViT-1K (softmax probability)</div>
                  {activePrint.vitOutput.topK.slice(0, 4).map((k) => (
                    <div key={k.label} className="flex justify-between tabular-nums">
                      <span>{k.label}</span>
                      <span className="text-[var(--graphite)]">{(k.score * 100).toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
              )}

              {activePrint.state === "accepted" && activePrint.routing && (() => {
                const fact = getDomainFact(activePrint.routing.category);
                if (!fact) return null;
                return (
                  <div className="border-t border-[var(--line)] pt-3 space-y-1 text-[11px] text-[var(--graphite)]">
                    <div className="text-[var(--paper)] font-medium">Trust & dataset note</div>
                    <p>{fact.body}</p>
                    <div>Source: {fact.sourceLabel}</div>
                  </div>
                );
              })()}

              {activePrint.routing && getDomainDisclaimer(activePrint.routing.category) && (
                <p className="border-t border-[var(--line)] pt-3 text-[11px] text-[var(--safelight)]">
                  {getDomainDisclaimer(activePrint.routing.category)}
                </p>
              )}

              {activePrint.errorMessage && (
                <p className="border-t border-[var(--line)] pt-3 text-[11px] text-[var(--pencil)]">
                  {activePrint.errorMessage}
                </p>
              )}
            </div>
          )}
        </aside>
      </div>

      {/* Bottom Filmstrip / Job Queue / Threshold Scrubber */}
      <footer className="flex h-10 shrink-0 items-center justify-between gap-4 border-t border-[var(--line)] bg-[var(--panel)] px-3 text-[11px]">
        <div className="flex items-center gap-3 min-w-0">
          {jobProgress ? (
            <>
              <span className="truncate">{jobProgress.text}{typeof jobProgress.percent === "number" ? ` (${Math.round(jobProgress.percent)}%)` : ""}</span>
              <Button size="sm" variant="pencil" onClick={() => cancelMapRef.current.get(jobProgress.jobId)?.()}>
                Cancel
              </Button>
            </>
          ) : (
            <span className="text-[var(--graphite)]">Idle · Double-click any print to open Loupe</span>
          )}
        </div>
        <label className="hidden sm:flex items-center gap-2 text-[var(--graphite)]">
          <span>Threshold</span>
          <input
            type="range"
            min={0.05}
            max={0.9}
            step={0.01}
            value={thresholdOverride ?? settings.minSimilarity}
            onChange={(e) => setThresholdOverride(Number(e.target.value))}
            className="lt-range w-28"
          />
          <span className="tabular-nums w-8 text-right">{(thresholdOverride ?? settings.minSimilarity).toFixed(2)}</span>
        </label>
      </footer>

      {loupePrint && (objectUrls[loupePrint.id] ?? loupePrint.sampleUrl) && (
        <LoupeView
          print={loupePrint}
          imageUrl={objectUrls[loupePrint.id] ?? loupePrint.sampleUrl!}
          onClose={() => setLoupePrintId(null)}
        />
      )}

      <CommandMenu onOpenFiles={() => fileRef.current?.click()} onToggleTheme={toggleTheme} />
    </div>
  );
}
