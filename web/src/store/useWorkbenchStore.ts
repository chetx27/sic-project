"use client";

import { create } from "zustand";
import type {
  AppSettings,
  DomainConfig,
  EvaluationBundle,
  GroupByMode,
  PredictionState,
  PrintRecord,
  ShortcutBaselinesBundle,
  UserAnnotation,
  UserCorrection,
  WorkbenchMode,
} from "@/domain/types";
import { CORE_DOMAINS } from "@/inference/registry";
import {
  clearStoredPrints,
  DEFAULT_APP_SETTINGS,
  deleteStoredPrint,
  putPrint,
  saveCustomDomainsIDB,
  saveEvaluationBundleIDB,
  saveSettingsIDB,
} from "@/storage/db";

interface UndoEntry {
  printId: string;
  prevCorrection?: UserCorrection;
  nextCorrection?: UserCorrection;
}

interface WorkbenchState {
  mode: WorkbenchMode;
  prints: PrintRecord[];
  objectUrls: Record<string, string>;
  selectedIds: string[];
  loupePrintId: string | null;
  groupBy: GroupByMode;
  filterState: PredictionState | "all";
  filterDomain: string;
  filterLabel: string | null;
  thresholdOverride: number | null;
  settings: AppSettings;
  customDomains: DomainConfig[];
  shortcutBaselines: ShortcutBaselinesBundle | null;
  evaluationBundle: EvaluationBundle | null;
  commandOpen: boolean;
  shortcutsOpen: boolean;
  undoStack: UndoEntry[];
  redoStack: UndoEntry[];
  viewMode: "table" | "list";
  setMode: (mode: WorkbenchMode) => void;
  setViewMode: (vm: "table" | "list") => void;
  setGroupBy: (g: GroupByMode) => void;
  setFilterState: (s: PredictionState | "all") => void;
  setFilterDomain: (d: string) => void;
  setFilterLabel: (l: string | null) => void;
  setThresholdOverride: (t: number | null) => void;
  setCommandOpen: (v: boolean) => void;
  setShortcutsOpen: (v: boolean) => void;
  setLoupePrintId: (id: string | null) => void;
  setSelectedIds: (ids: string[]) => void;
  hydrateInitial: (data: {
    prints: Array<{ record: PrintRecord; blob?: Blob }>;
    settings: AppSettings;
    customDomains: DomainConfig[];
    evaluationBundle: EvaluationBundle | null;
    shortcutBaselines: ShortcutBaselinesBundle | null;
  }) => void;
  addPrint: (record: PrintRecord, blob?: Blob, url?: string) => void;
  updatePrint: (id: string, patch: Partial<PrintRecord>) => void;
  removePrint: (id: string) => void;
  clearAllPrints: () => void;
  applyCorrection: (id: string, correction: UserCorrection) => void;
  addAnnotation: (id: string, annotation: UserAnnotation) => void;
  undo: () => void;
  redo: () => void;
  updateSettings: (next: AppSettings) => void;
  addCustomDomain: (d: DomainConfig) => void;
  removeCustomDomain: (key: string) => void;
  setEvaluationBundle: (b: EvaluationBundle) => void;
  getAllDomains: () => DomainConfig[];
}

export const useWorkbenchStore = create<WorkbenchState>((set, get) => ({
  mode: "inspect",
  prints: [],
  objectUrls: {},
  selectedIds: [],
  loupePrintId: null,
  groupBy: "domain",
  filterState: "all",
  filterDomain: "all",
  filterLabel: null,
  thresholdOverride: null,
  settings: DEFAULT_APP_SETTINGS,
  customDomains: [],
  shortcutBaselines: null,
  evaluationBundle: null,
  commandOpen: false,
  shortcutsOpen: false,
  undoStack: [],
  redoStack: [],
  viewMode: "table",

  setMode: (mode) => set({ mode }),
  setViewMode: (viewMode) => set({ viewMode }),
  setGroupBy: (groupBy) => set({ groupBy }),
  setFilterState: (filterState) => set({ filterState }),
  setFilterDomain: (filterDomain) => set({ filterDomain }),
  setFilterLabel: (filterLabel) => set({ filterLabel }),
  setThresholdOverride: (thresholdOverride) => set({ thresholdOverride }),
  setCommandOpen: (commandOpen) => set({ commandOpen }),
  setShortcutsOpen: (shortcutsOpen) => set({ shortcutsOpen }),
  setLoupePrintId: (loupePrintId) => set({ loupePrintId }),
  setSelectedIds: (selectedIds) => set({ selectedIds }),

  hydrateInitial: ({ prints, settings, customDomains, evaluationBundle, shortcutBaselines }) => {
    const urls: Record<string, string> = {};
    const records: PrintRecord[] = [];
    for (const row of prints) {
      records.push(row.record);
      if (row.blob) {
        urls[row.record.id] = URL.createObjectURL(row.blob);
      } else if (row.record.sampleUrl) {
        urls[row.record.id] = row.record.sampleUrl;
      }
    }
    set({
      prints: records,
      objectUrls: urls,
      settings,
      customDomains,
      evaluationBundle,
      shortcutBaselines,
    });
  },

  addPrint: (record, blob, url) => {
    const resolvedUrl = url ?? (blob ? URL.createObjectURL(blob) : record.sampleUrl ?? "");
    set((s) => ({
      prints: [record, ...s.prints.filter((p) => p.id !== record.id)],
      objectUrls: resolvedUrl ? { ...s.objectUrls, [record.id]: resolvedUrl } : s.objectUrls,
    }));
    putPrint(record, blob).catch((err) => {
      console.error("Failed to persist print:", err);
    });
  },

  updatePrint: (id, patch) => {
    let updated: PrintRecord | undefined;
    set((s) => ({
      prints: s.prints.map((p) => {
        if (p.id !== id) return p;
        updated = { ...p, ...patch };
        return updated;
      }),
    }));
    if (updated) {
      putPrint(updated).catch((err) => {
        console.error("Failed to update print:", err);
      });
    }
  },

  removePrint: (id) => {
    const prevUrl = get().objectUrls[id];
    if (prevUrl?.startsWith("blob:")) URL.revokeObjectURL(prevUrl);
    set((s) => {
      const nextUrls = { ...s.objectUrls };
      delete nextUrls[id];
      return {
        prints: s.prints.filter((p) => p.id !== id),
        objectUrls: nextUrls,
        selectedIds: s.selectedIds.filter((x) => x !== id),
        loupePrintId: s.loupePrintId === id ? null : s.loupePrintId,
      };
    });
    deleteStoredPrint(id).catch((err) => {
      console.error("Failed to delete print:", err);
    });
  },

  clearAllPrints: () => {
    for (const u of Object.values(get().objectUrls)) {
      if (u.startsWith("blob:")) URL.revokeObjectURL(u);
    }
    set({ prints: [], objectUrls: {}, selectedIds: [], loupePrintId: null });
    clearStoredPrints().catch((err) => {
      console.error("Failed to clear prints:", err);
    });
  },

  applyCorrection: (id, correction) => {
    const target = get().prints.find((p) => p.id === id);
    if (!target) return;
    const entry: UndoEntry = { printId: id, prevCorrection: target.correction, nextCorrection: correction };
    const updated: PrintRecord = { ...target, correction };
    set((s) => ({
      prints: s.prints.map((p) => (p.id === id ? updated : p)),
      undoStack: [...s.undoStack.slice(-49), entry],
      redoStack: [],
    }));
    putPrint(updated).catch((err) => console.error("Failed to persist correction:", err));
  },

  addAnnotation: (id, annotation) => {
    const target = get().prints.find((p) => p.id === id);
    if (!target) return;
    const updated: PrintRecord = { ...target, annotations: [...target.annotations, annotation] };
    set((s) => ({ prints: s.prints.map((p) => (p.id === id ? updated : p)) }));
    putPrint(updated).catch((err) => console.error("Failed to persist annotation:", err));
  },

  undo: () => {
    const stack = get().undoStack;
    if (stack.length === 0) return;
    const last = stack[stack.length - 1];
    const target = get().prints.find((p) => p.id === last.printId);
    if (!target) return;
    const restored: PrintRecord = { ...target, correction: last.prevCorrection };
    set((s) => ({
      prints: s.prints.map((p) => (p.id === last.printId ? restored : p)),
      undoStack: s.undoStack.slice(0, -1),
      redoStack: [...s.redoStack, last],
    }));
    putPrint(restored).catch((err) => console.error("Undo persist failed:", err));
  },

  redo: () => {
    const stack = get().redoStack;
    if (stack.length === 0) return;
    const last = stack[stack.length - 1];
    const target = get().prints.find((p) => p.id === last.printId);
    if (!target) return;
    const reapplied: PrintRecord = { ...target, correction: last.nextCorrection };
    set((s) => ({
      prints: s.prints.map((p) => (p.id === last.printId ? reapplied : p)),
      redoStack: s.redoStack.slice(0, -1),
      undoStack: [...s.undoStack, last],
    }));
    putPrint(reapplied).catch((err) => console.error("Redo persist failed:", err));
  },

  updateSettings: (next) => {
    set({ settings: next });
    saveSettingsIDB(next).catch((err) => console.error("Save settings failed:", err));
  },

  addCustomDomain: (d) => {
    const next = [...get().customDomains.filter((x) => x.key !== d.key), { ...d, isCustom: true, experimental: true }];
    set({ customDomains: next });
    saveCustomDomainsIDB(next).catch((err) => console.error("Save domains failed:", err));
  },

  removeCustomDomain: (key) => {
    const next = get().customDomains.filter((x) => x.key !== key);
    set({ customDomains: next });
    saveCustomDomainsIDB(next).catch((err) => console.error("Remove domain failed:", err));
  },

  setEvaluationBundle: (bundle) => {
    set({ evaluationBundle: bundle });
    saveEvaluationBundleIDB(bundle).catch((err) => console.error("Save evaluation failed:", err));
  },

  getAllDomains: () => [...CORE_DOMAINS, ...get().customDomains],
}));
