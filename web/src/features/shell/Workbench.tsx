"use client";

import dynamic from "next/dynamic";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CORE_DOMAINS, MODEL_SPECS } from "@/inference/registry";
import { inferenceClient, srcToBitmap } from "@/inference/client";
import { classifyWithThreshold } from "@/domain/calibration";
import { getDomainDisclaimer, getDomainFact } from "@/domain/domainFacts";
import type { PixelStats } from "@/domain/pixelStats";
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
import { Button, KeyHint, StateMark } from "@/ui/Primitives";
import { HeroClassifier } from "@/features/showcase/HeroClassifier";
import { EvidenceGuidePanel } from "@/features/showcase/EvidenceGuidePanel";
import { ProjectMonograph } from "@/features/showcase/ProjectMonograph";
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
  const setSelectedIds = useWorkbenchStore((s) => s.setSelectedIds);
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
  const shortcutBaselines = useWorkbenchStore((s) => s.shortcutBaselines);
  const hydrateInitial = useWorkbenchStore((s) => s.hydrateInitial);
  const addPrint = useWorkbenchStore((s) => s.addPrint);
  const updatePrint = useWorkbenchStore((s) => s.updatePrint);
  const getAllDomains = useWorkbenchStore((s) => s.getAllDomains);
  const setCommandOpen = useWorkbenchStore((s) => s.setCommandOpen);
  const setShortcutsOpen = useWorkbenchStore((s) => s.setShortcutsOpen);

  const [jobProgress, setJobProgress] = useState<{ jobId: string; text: string; percent?: number } | null>(null);
  const [hydrationNote, setHydrationNote] = useState<string | null>(null);
  const [pixelStats, setPixelStats] = useState<PixelStats | null>(null);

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
        if (initialRows.length > 0) {
          setSelectedIds([initialRows[0].record.id]);
        }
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
  }, [hydrateInitial, setSelectedIds]);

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
              const label = msg.file ? `Downloading ${msg.file}` : msg.stage;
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
    async (files: FileList | File[] | null) => {
      if (!files) return;
      const list = Array.from(files).filter((f) => f.type.startsWith("image/"));
      if (list.length === 0) return;
      for (const f of list) {
        const rec: PrintRecord = {
          id: `print-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          fileName: f.name || "pasted-image.png",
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
        setSelectedIds([rec.id]);
        document.getElementById("inspect")?.scrollIntoView({ behavior: "smooth" });
        await runPrint(rec);
      }
    },
    [addPrint, runPrint, setSelectedIds]
  );

  // Global keyboard shortcuts & clipboard image paste
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCommandOpen(true);
        return;
      }
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      if (e.key === "?") setShortcutsOpen(true);
      if (e.key === "1") setMode("inspect");
      if (e.key === "2") setMode("lineup");
      if (e.key === "3") setMode("eval");
      if (e.key === "4") setMode("review");
    };
    const onPaste = (e: ClipboardEvent) => {
      const items = Array.from(e.clipboardData?.items ?? []);
      const imgs = items
        .filter((item) => item.type.startsWith("image/"))
        .map((item) => item.getAsFile())
        .filter((f): f is File => Boolean(f));
      if (imgs.length > 0) ingestFiles(imgs);
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("paste", onPaste);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("paste", onPaste);
    };
  }, [ingestFiles, setCommandOpen, setShortcutsOpen, setMode]);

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

  const activePrint = prints.find((p) => p.id === selectedIds[0]) ?? prints[0] ?? null;
  const activeUrl = activePrint ? (objectUrls[activePrint.id] ?? activePrint.sampleUrl ?? null) : null;
  const loupePrint = prints.find((p) => p.id === loupePrintId) ?? null;

  const toggleTheme = () => {
    updateSettings({ ...settings, theme: settings.theme === "dark" ? "light" : "dark" });
  };

  return (
    <div
      className="min-h-dvh bg-[var(--surround)] text-[var(--paper)]"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        ingestFiles(e.dataTransfer.files);
      }}
    >
      <a href="#main-content" className="visually-hidden fixed top-2 left-2 z-50 bg-[var(--paper)] px-3 py-1.5 text-[var(--well)]">
        Skip to content
      </a>

      <input
        ref={fileRef}
        type="file"
        accept="image/*"
        multiple
        onChange={(e) => ingestFiles(e.target.files)}
        className="hidden"
      />

      {/* Sticky Editorial Top Bar with Scroll Progress Hairline */}
      <header className="sticky top-0 z-40 border-b border-[var(--line)] bg-[var(--panel)]">
        <div className="mx-auto flex h-12 max-w-[1440px] items-center justify-between gap-4 px-5 md:px-8">
          <div className="flex items-center gap-6 min-w-0">
            <a href="#inspect" className="text-[0.875rem] font-semibold tracking-tight text-[var(--paper)] shrink-0">
              Aperture
            </a>
            <nav aria-label="Sections" className="hidden md:flex items-center gap-5 text-[0.75rem] text-[var(--graphite)]">
              <a href="#inspect" className="hover:text-[var(--paper)] transition-colors">Inspect</a>
              <a href="#guide" className="hover:text-[var(--paper)] transition-colors">Guide</a>
              <a href="#workbench" className="hover:text-[var(--paper)] transition-colors">Workbench</a>
              <a href="#audit" className="hover:text-[var(--paper)] transition-colors">Audit</a>
              <a href="#hosting" className="hover:text-[var(--paper)] transition-colors">Hosting</a>
            </nav>
          </div>
          <div className="flex items-center gap-2">
            <Button size="sm" variant="paper" onClick={() => fileRef.current?.click()}>
              Add images
            </Button>
            <Button size="sm" variant="ghost" onClick={() => setCommandOpen(true)} className="hidden sm:inline-flex">
              Commands <KeyHint>⌘K</KeyHint>
            </Button>
            <Button size="sm" variant="ghost" onClick={toggleTheme}>
              {settings.theme === "dark" ? "Light" : "Dark"}
            </Button>
          </div>
        </div>
        <div aria-hidden="true" className="scroll-rule h-[1px] w-full bg-[var(--pencil)]" />
      </header>

      <main id="main-content">
        {hydrationNote && (
          <div role="alert" className="border-b border-[var(--safelight)] bg-[var(--panel)] px-5 py-2 text-[0.75rem] text-[var(--safelight)]">
            {hydrationNote}
          </div>
        )}

        {/* Band 1: Editorial Hero + Live Photographic Classifier */}
        <HeroClassifier
          activePrint={activePrint}
          activeUrl={activeUrl}
          jobProgress={jobProgress}
          onCancelJob={(jobId) => cancelMapRef.current.get(jobId)?.()}
          onOpenFiles={() => fileRef.current?.click()}
          onRunPrint={runPrint}
          onSelectPrint={(id) => setSelectedIds([id])}
          onOpenLoupe={(id) => setLoupePrintId(id)}
          onPixelStatsChange={setPixelStats}
        />

        {/* Band 2: Deterministic Live Evidence Guide */}
        <EvidenceGuidePanel
          print={activePrint}
          pixels={pixelStats}
          baselines={shortcutBaselines}
        />

        {/* Band 3: Full Light Table / Lineup / Evaluation / Review Workbench */}
        <section id="workbench" className="border-b border-[var(--line)]">
          <div className="mx-auto max-w-[1440px] px-5 py-12 md:px-8 space-y-4">
            <div className="flex flex-wrap items-end justify-between gap-4">
              <div className="space-y-1">
                <div className="text-[0.75rem] text-[var(--graphite)]">Batch workspace</div>
                <h2 className="text-[1.25rem] font-semibold text-[var(--paper)]">
                  Light table, lineup, evaluation &amp; review
                </h2>
              </div>
              <nav aria-label="Workbench modes" className="flex flex-wrap items-center gap-1">
                {(
                  [
                    ["inspect", "Contact table"],
                    ["lineup", "Lineup"],
                    ["eval", "Evaluation lab"],
                    ["review", "Review queue"],
                  ] as Array<[WorkbenchMode, string]>
                ).map(([k, label]) => (
                  <button
                    key={k}
                    type="button"
                    aria-current={mode === k ? "page" : undefined}
                    onClick={() => setMode(k)}
                    className={`rounded-[2px] border px-2.5 py-1 text-[0.75rem] transition-colors ${
                      mode === k
                        ? "border-[var(--paper)] bg-[var(--paper)] text-[var(--well)] font-medium"
                        : "border-[var(--line)] text-[var(--graphite)] hover:text-[var(--paper)]"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </nav>
            </div>

            <div className="border border-[var(--line)] rounded-[2px] overflow-hidden flex flex-col h-[min(78dvh,740px)] bg-[var(--surround)]">
              <div className="flex-1 grid grid-cols-1 lg:grid-cols-[190px_1fr_270px] min-h-0 overflow-hidden">
                {/* Left Rail */}
                <aside className="hidden lg:flex flex-col gap-4 border-r border-[var(--line)] bg-[var(--panel)] p-3 overflow-y-auto text-[0.75rem]">
                  <div className="space-y-1">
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
                  <div className="space-y-1 border-t border-[var(--line)] pt-3">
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
                  <div className="space-y-1 border-t border-[var(--line)] pt-3">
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
                      <Button size="sm" onClick={() => setFilterLabel(null)}>Clear: {filterLabel}</Button>
                    )}
                  </div>
                  <div className="mt-auto border-t border-[var(--line)] pt-3 text-[0.6875rem] text-[var(--graphite)] space-y-0.5 tabular-nums">
                    <div>Download on demand:</div>
                    <div>SigLIP-B/16 ~{MODEL_SPECS.siglip.approxDownloadMB} MB</div>
                    <div>ViT-1K ~{MODEL_SPECS.vit.approxDownloadMB} MB</div>
                    <div>DETR ~{MODEL_SPECS.detr.approxDownloadMB} MB</div>
                  </div>
                </aside>

                {/* Centre Workspace */}
                <div className="min-h-0 overflow-hidden bg-[var(--surround)]">
                  {mode === "inspect" && <LightTable prints={filteredPrints} onRunPrint={runPrint} />}
                  {mode === "lineup" && <LineupPanel />}
                  {mode === "eval" && <EvaluationLab />}
                  {mode === "review" && <ReviewQueue />}
                </div>

                {/* Right Rail */}
                <aside className="hidden lg:flex flex-col gap-3 border-l border-[var(--line)] bg-[var(--panel)] p-3 overflow-y-auto text-[0.75rem]">
                  <div className="font-medium">Selected print</div>
                  {!activePrint ? (
                    <p className="text-[var(--graphite)]">Select a print to inspect evidence.</p>
                  ) : (
                    <div className="space-y-3">
                      <div className="space-y-1">
                        <div className="truncate font-medium">{activePrint.fileName}</div>
                        <StateMark state={activePrint.state} />
                        <div className="flex flex-wrap gap-1.5 pt-1">
                          {activePrint.state === "idle" && (
                            <Button variant="paper" size="sm" onClick={() => runPrint(activePrint)}>Run</Button>
                          )}
                          <Button size="sm" onClick={() => setLoupePrintId(activePrint.id)}>Open loupe</Button>
                        </div>
                      </div>
                      {activePrint.routing && (
                        <div className="border-t border-[var(--line)] pt-2.5 space-y-0.5 tabular-nums">
                          <div className="text-[var(--graphite)]">Router</div>
                          <div>{activePrint.routing.category} · {activePrint.routing.score.toFixed(3)}</div>
                          <div className="text-[0.6875rem] text-[var(--graphite)]">
                            margin {activePrint.routing.margin.toFixed(3)} · {activePrint.routing.backend}
                          </div>
                        </div>
                      )}
                      {activePrint.state === "accepted" && activePrint.routing && (() => {
                        const f = getDomainFact(activePrint.routing.category);
                        return f ? (
                          <p className="border-t border-[var(--line)] pt-2.5 text-[0.6875rem] text-[var(--graphite)]">{f.body}</p>
                        ) : null;
                      })()}
                      {activePrint.routing && getDomainDisclaimer(activePrint.routing.category) && (
                        <p className="border-t border-[var(--line)] pt-2.5 text-[0.6875rem] text-[var(--safelight)]">
                          {getDomainDisclaimer(activePrint.routing.category)}
                        </p>
                      )}
                    </div>
                  )}
                </aside>
              </div>

              {/* Workbench Footer Bar */}
              <div className="flex h-10 shrink-0 items-center justify-between gap-4 border-t border-[var(--line)] bg-[var(--panel)] px-3 text-[0.6875rem]">
                <div className="flex items-center gap-3 min-w-0">
                  {jobProgress ? (
                    <>
                      <span className="truncate">
                        {jobProgress.text}
                        {typeof jobProgress.percent === "number" ? ` (${Math.round(jobProgress.percent)}%)` : ""}
                      </span>
                      <Button size="sm" variant="pencil" onClick={() => cancelMapRef.current.get(jobProgress.jobId)?.()}>
                        Cancel
                      </Button>
                    </>
                  ) : (
                    <span className="text-[var(--graphite)]">Idle · Double-click any print for full-screen Loupe</span>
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
                  <span className="tabular-nums w-8 text-right">
                    {(thresholdOverride ?? settings.minSimilarity).toFixed(2)}
                  </span>
                </label>
              </div>
            </div>
          </div>
        </section>

        {/* Band 4 & 5: What we built, Dataset Audit, Status Ledger, Hosting & Agent Hook */}
        <ProjectMonograph baselines={shortcutBaselines} />
      </main>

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
