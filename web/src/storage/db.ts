import Dexie, { type Table } from "dexie";
import type { AppSettings, DomainConfig, EvaluationBundle, PrintRecord } from "@/domain/types";
import { AppSettingsSchema } from "@/domain/schemas";

export interface StoredPrintRow {
  record: PrintRecord;
  blob?: Blob;
}

export interface StoredKV {
  key: string;
  value: unknown;
}

class ApertureDB extends Dexie {
  prints!: Table<StoredPrintRow, string>;
  kv!: Table<StoredKV, string>;

  constructor() {
    super("aperture_workbench");
    this.version(1).stores({
      prints: "record.id, record.createdAt",
      kv: "key",
    });
  }
}

let dbInstance: ApertureDB | null = null;

function getDB(): ApertureDB {
  if (!dbInstance) {
    dbInstance = new ApertureDB();
  }
  return dbInstance;
}

export const DEFAULT_APP_SETTINGS: AppSettings = {
  theme: "dark",
  // SigLIP uses raw sigmoid(logit + negative bias), so valid matches can start ~0.01+.
  minSimilarity: 0.005,
  minMargin: 0.001,
  preferWebGPU: true,
  autoRunDetr: true,
};

const LEGACY_KEYS = {
  settings: "aperture_settings_v1",
  history: "aperture_history_v1",
  domains: "aperture_custom_domains_v1",
  metrics: "aperture_imported_metrics_v1",
  migratedFlag: "aperture_idb_migrated_v1",
} as const;

/**
 * One-time explicit migration from legacy localStorage keys into Dexie IndexedDB.
 * Converts data URLs into real Blobs and keeps migration idempotent.
 */
export async function migrateLegacyLocalStorage(): Promise<{ migrated: number }> {
  if (typeof window === "undefined") return { migrated: 0 };
  if (window.localStorage.getItem(LEGACY_KEYS.migratedFlag) === "1") {
    return { migrated: 0 };
  }
  const db = getDB();
  let migrated = 0;

  const rawSettings = window.localStorage.getItem(LEGACY_KEYS.settings);
  if (rawSettings) {
    const parsed = AppSettingsSchema.safeParse(JSON.parse(rawSettings));
    if (parsed.success) {
      await db.kv.put({ key: "settings", value: parsed.data });
      migrated++;
    }
  }

  const rawDomains = window.localStorage.getItem(LEGACY_KEYS.domains);
  if (rawDomains) {
    const parsed = JSON.parse(rawDomains) as DomainConfig[];
    await db.kv.put({ key: "custom_domains", value: parsed });
    migrated++;
  }

  const rawMetrics = window.localStorage.getItem(LEGACY_KEYS.metrics);
  if (rawMetrics) {
    const parsed = JSON.parse(rawMetrics) as EvaluationBundle;
    await db.kv.put({ key: "evaluation_bundle", value: parsed });
    migrated++;
  }

  const rawHistory = window.localStorage.getItem(LEGACY_KEYS.history);
  if (rawHistory) {
    const list = JSON.parse(rawHistory) as Array<{
      id: string;
      fileName: string;
      createdAt: string;
      thumbnailDataUrl?: string;
      state?: PrintRecord["state"];
      userFeedback?: { isCorrect: boolean; correctedDomain?: string; correctedLabel?: string; notes?: string; updatedAt: string };
    }>;
    for (const item of list) {
      let blob: Blob | undefined;
      if (item.thumbnailDataUrl?.startsWith("data:image/")) {
        const res = await fetch(item.thumbnailDataUrl);
        blob = await res.blob();
      }
      const record: PrintRecord = {
        id: item.id,
        fileName: item.fileName,
        createdAt: item.createdAt,
        width: 0,
        height: 0,
        state: item.state ?? "idle",
        routing: null,
        domainOutput: null,
        vitOutput: null,
        detrOutput: null,
        annotations: [],
        correction: item.userFeedback
          ? {
              decision: item.userFeedback.isCorrect ? "accept" : "correct",
              correctedDomain: item.userFeedback.correctedDomain,
              correctedLabel: item.userFeedback.correctedLabel,
              notes: item.userFeedback.notes,
              updatedAt: item.userFeedback.updatedAt,
            }
          : undefined,
      };
      await db.prints.put({ record, blob });
      migrated++;
    }
  }

  window.localStorage.setItem(LEGACY_KEYS.migratedFlag, "1");
  return { migrated };
}

export async function putPrint(record: PrintRecord, blob?: Blob): Promise<void> {
  const db = getDB();
  await db.prints.put({ record, blob });
}

export async function listStoredPrints(): Promise<StoredPrintRow[]> {
  const db = getDB();
  return db.prints.toArray();
}

export async function deleteStoredPrint(id: string): Promise<void> {
  const db = getDB();
  await db.prints.delete(id);
}

export async function clearStoredPrints(): Promise<void> {
  const db = getDB();
  await db.prints.clear();
}

export async function loadSettingsIDB(): Promise<AppSettings> {
  if (typeof window === "undefined") return DEFAULT_APP_SETTINGS;
  const db = getDB();
  const row = await db.kv.get("settings_v2");
  if (!row) return DEFAULT_APP_SETTINGS;
  const parsed = AppSettingsSchema.safeParse(row.value);
  return parsed.success ? parsed.data : DEFAULT_APP_SETTINGS;
}

export async function saveSettingsIDB(settings: AppSettings): Promise<void> {
  const db = getDB();
  const validated = AppSettingsSchema.parse(settings);
  await db.kv.put({ key: "settings_v2", value: validated });
  if (typeof document !== "undefined") {
    if (validated.theme === "system") document.documentElement.removeAttribute("data-theme");
    else document.documentElement.setAttribute("data-theme", validated.theme);
  }
}

export async function loadCustomDomainsIDB(): Promise<DomainConfig[]> {
  if (typeof window === "undefined") return [];
  const db = getDB();
  const row = await db.kv.get("custom_domains");
  return Array.isArray(row?.value) ? (row.value as DomainConfig[]) : [];
}

export async function saveCustomDomainsIDB(domains: DomainConfig[]): Promise<void> {
  const db = getDB();
  await db.kv.put({ key: "custom_domains", value: domains });
}

export async function loadEvaluationBundleIDB(): Promise<EvaluationBundle | null> {
  if (typeof window === "undefined") return null;
  const db = getDB();
  const row = await db.kv.get("evaluation_bundle");
  return row ? (row.value as EvaluationBundle) : null;
}

export async function saveEvaluationBundleIDB(bundle: EvaluationBundle): Promise<void> {
  const db = getDB();
  await db.kv.put({ key: "evaluation_bundle", value: bundle });
}
