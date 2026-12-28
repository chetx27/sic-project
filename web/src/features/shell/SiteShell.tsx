"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { ShortcutBaselinesSchema } from "@/domain/schemas";
import type { PrintRecord } from "@/domain/types";
import { inferenceClient, srcToBitmap } from "@/inference/client";
import { CORE_DOMAINS } from "@/inference/registry";
import {
  listStoredPrints,
  loadCustomDomainsIDB,
  loadEvaluationBundleIDB,
  loadSettingsIDB,
  migrateLegacyLocalStorage,
} from "@/storage/db";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";
import { Button, KeyHint } from "@/ui/Primitives";
import { CommandMenu } from "@/features/shell/CommandMenu";

const NAV_LINKS = [
  { href: "/", label: "Classify" },
  { href: "/workbench", label: "Workbench" },
  { href: "/compare", label: "Compare" },
  { href: "/audit", label: "Audit & Host" },
];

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

export interface SiteContext {
  jobProgress: { jobId: string; text: string; percent?: number } | null;
  cancelJob: (jobId: string) => void;
  openFiles: () => void;
  runPrint: (record: PrintRecord) => Promise<void>;
  ingestFiles: (files: FileList | File[] | null) => Promise<void>;
}

export function SiteShell({ children }: { children: (ctx: SiteContext) => ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const fileRef = useRef<HTMLInputElement>(null);
  const cancelMapRef = useRef<Map<string, () => void>>(new Map());
  const hydratedRef = useRef(false);

  const settings = useWorkbenchStore((s) => s.settings);
  const updateSettings = useWorkbenchStore((s) => s.updateSettings);
  const hydrateInitial = useWorkbenchStore((s) => s.hydrateInitial);
  const addPrint = useWorkbenchStore((s) => s.addPrint);
  const updatePrint = useWorkbenchStore((s) => s.updatePrint);
  const setSelectedIds = useWorkbenchStore((s) => s.setSelectedIds);
  const getAllDomains = useWorkbenchStore((s) => s.getAllDomains);
  const setCommandOpen = useWorkbenchStore((s) => s.setCommandOpen);
  const setShortcutsOpen = useWorkbenchStore((s) => s.setShortcutsOpen);

  const [jobProgress, setJobProgress] = useState<{ jobId: string; text: string; percent?: number } | null>(null);
  const [hydrationNote, setHydrationNote] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);

  useEffect(() => {
    if (hydratedRef.current && useWorkbenchStore.getState().prints.length > 0) return;
    hydratedRef.current = true;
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
        const rows = stored.length > 0 ? stored : makeSamplePrints().map((record) => ({ record }));
        hydrateInitial({
          prints: rows,
          settings: savedSettings,
          customDomains,
          evaluationBundle: evalBundle,
          shortcutBaselines: parsedBaselines,
        });
        if (rows.length > 0 && useWorkbenchStore.getState().selectedIds.length === 0) {
          setSelectedIds([rows[0].record.id]);
        }
        if (savedSettings.theme === "system") document.documentElement.removeAttribute("data-theme");
        else document.documentElement.setAttribute("data-theme", savedSettings.theme);
      } catch (err) {
        if (alive) setHydrationNote(`Storage warning: ${(err as Error).message}`);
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
              setJobProgress({
                jobId,
                text: msg.file ? `Downloading ${msg.file}` : msg.stage,
                percent: msg.percent,
              });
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
      const lastIndex = list.length - 1;
      for (let i = 0; i < list.length; i++) {
        const f = list[i];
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
        // Redirect / scroll straight to the side-by-side classification stage
        if (i === 0) {
          if (pathname !== "/") {
            router.push("/#stage");
          } else {
            document.getElementById("stage")?.scrollIntoView({ behavior: "smooth" });
          }
        }
        await runPrint(rec);
        if (i === lastIndex && pathname === "/") {
          document.getElementById("stage")?.scrollIntoView({ behavior: "smooth" });
        }
      }
    },
    [addPrint, pathname, router, runPrint, setSelectedIds]
  );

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
    };
    const onPaste = (e: ClipboardEvent) => {
      const imgs = Array.from(e.clipboardData?.items ?? [])
        .filter((i) => i.type.startsWith("image/"))
        .map((i) => i.getAsFile())
        .filter((f): f is File => Boolean(f));
      if (imgs.length > 0) ingestFiles(imgs);
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("paste", onPaste);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("paste", onPaste);
    };
  }, [ingestFiles, setCommandOpen, setShortcutsOpen]);

  const toggleTheme = () => {
    updateSettings({ ...settings, theme: settings.theme === "dark" ? "light" : "dark" });
  };

  return (
    <div
      className="min-h-dvh flex flex-col bg-[var(--surround)] text-[var(--paper)]"
      onDragEnter={(e) => {
        e.preventDefault();
        setDragActive(true);
      }}
      onDragOver={(e) => e.preventDefault()}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDragActive(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDragActive(false);
        ingestFiles(e.dataTransfer.files);
      }}
    >
      <a href="#main-content" className="visually-hidden fixed top-3 left-3 z-50 bg-[var(--paper)] px-3 py-2 text-[0.875rem] font-medium text-[var(--well)]">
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

      {dragActive && (
        <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center border-2 border-dashed border-[var(--pencil)] bg-[var(--well)]/85">
          <div className="text-[1.75rem] font-semibold tracking-tight text-[var(--paper)]">
            Drop images to inspect locally
          </div>
        </div>
      )}

      <header className="sticky top-0 z-40 border-b border-[var(--line)] bg-[var(--panel)]">
        <div className="mx-auto flex h-16 max-w-[1440px] items-center justify-between gap-4 px-5 md:px-10">
          <div className="flex items-center gap-8 min-w-0">
            <Link
              href="/"
              className="flex items-center gap-2.5 text-[1.125rem] font-semibold tracking-tight text-[var(--paper)] shrink-0"
            >
              <span className="inline-block h-3.5 w-3.5 border-2 border-[var(--paper)]" aria-hidden="true" />
              Aperture
            </Link>
            <nav aria-label="Primary" className="hidden md:flex items-center gap-1">
              {NAV_LINKS.map((item) => {
                const active = item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    aria-current={active ? "page" : undefined}
                    className={`rounded-[2px] px-3.5 py-2 text-[0.9375rem] transition-colors ${
                      active
                        ? "bg-[var(--elevated)] text-[var(--paper)] font-medium"
                        : "text-[var(--graphite)] hover:text-[var(--paper)]"
                    }`}
                  >
                    {item.label}
                  </Link>
                );
              })}
            </nav>
          </div>
          <div className="flex items-center gap-2.5">
            <Button variant="paper" className="h-9 px-4 text-[0.875rem]" onClick={() => fileRef.current?.click()}>
              Upload image
            </Button>
            <Button
              variant="ghost"
              className="hidden sm:inline-flex h-9 text-[0.875rem]"
              onClick={() => setCommandOpen(true)}
            >
              <KeyHint>⌘K</KeyHint>
            </Button>
            <Button variant="default" className="h-9 px-3 text-[0.875rem]" onClick={toggleTheme}>
              {settings.theme === "dark" ? "Light" : "Dark"}
            </Button>
          </div>
        </div>
        {/* Mobile nav strip */}
        <nav aria-label="Mobile" className="flex md:hidden items-center gap-1 overflow-x-auto border-t border-[var(--line)] px-4 py-2">
          {NAV_LINKS.map((item) => {
            const active = item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                aria-current={active ? "page" : undefined}
                className={`rounded-[2px] px-3 py-1.5 text-[0.875rem] whitespace-nowrap ${
                  active ? "bg-[var(--paper)] text-[var(--well)] font-medium" : "text-[var(--graphite)]"
                }`}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>
        <div aria-hidden="true" className="scroll-rule h-[2px] w-full bg-[var(--pencil)]" />
      </header>

      {hydrationNote && (
        <div role="alert" className="border-b border-[var(--safelight)] bg-[var(--panel)] px-5 py-2.5 text-[0.875rem] text-[var(--safelight)]">
          {hydrationNote}
        </div>
      )}

      <main id="main-content" className="flex-1">
        {children({
          jobProgress,
          cancelJob: (jobId) => cancelMapRef.current.get(jobId)?.(),
          openFiles: () => fileRef.current?.click(),
          runPrint,
          ingestFiles,
        })}
      </main>

      <footer className="border-t border-[var(--line)] bg-[var(--panel)]">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-4 px-5 py-8 md:px-10 text-[0.875rem] text-[var(--graphite)]">
          <div className="space-y-1">
            <div className="text-[var(--paper)] font-medium">Aperture · Local visual inspection</div>
            <div>Outputs for roads and crops are not professional inspections or diagnoses.</div>
          </div>
          <div className="flex flex-wrap items-center gap-5">
            {NAV_LINKS.map((item) => (
              <Link key={item.href} href={item.href} className="hover:text-[var(--paper)] transition-colors">
                {item.label}
              </Link>
            ))}
          </div>
        </div>
      </footer>

      <CommandMenu onOpenFiles={() => fileRef.current?.click()} onToggleTheme={toggleTheme} />
    </div>
  );
}
