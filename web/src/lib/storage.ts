import { DEFAULT_DOMAINS, DEFAULT_SETTINGS } from "./constants";
import type { AppSettings, DomainConfig, ScanRecord, WebMetricsBundle } from "./types";

const KEYS = {
  settings: "aperture_settings_v1",
  history: "aperture_history_v1",
  domains: "aperture_custom_domains_v1",
  metrics: "aperture_imported_metrics_v1",
} as const;

const MAX_HISTORY_ITEMS = 40;

function isBrowser(): boolean {
  return typeof window !== "undefined";
}

export function loadSettings(): AppSettings {
  if (!isBrowser()) return DEFAULT_SETTINGS;
  const raw = window.localStorage.getItem(KEYS.settings);
  if (!raw) return DEFAULT_SETTINGS;
  const parsed = JSON.parse(raw) as Partial<AppSettings>;
  return {
    theme: parsed.theme ?? DEFAULT_SETTINGS.theme,
    minSimilarity:
      typeof parsed.minSimilarity === "number"
        ? parsed.minSimilarity
        : DEFAULT_SETTINGS.minSimilarity,
    minMargin:
      typeof parsed.minMargin === "number"
        ? parsed.minMargin
        : DEFAULT_SETTINGS.minMargin,
    preferWebGPU:
      typeof parsed.preferWebGPU === "boolean"
        ? parsed.preferWebGPU
        : DEFAULT_SETTINGS.preferWebGPU,
    autoRunDetr:
      typeof parsed.autoRunDetr === "boolean"
        ? parsed.autoRunDetr
        : DEFAULT_SETTINGS.autoRunDetr,
  };
}

export function saveSettings(settings: AppSettings): void {
  if (!isBrowser()) return;
  window.localStorage.setItem(KEYS.settings, JSON.stringify(settings));
  applyTheme(settings.theme);
}

export function applyTheme(theme: AppSettings["theme"]): void {
  if (!isBrowser()) return;
  const root = document.documentElement;
  if (theme === "system") {
    root.removeAttribute("data-theme");
  } else {
    root.setAttribute("data-theme", theme);
  }
}

export function loadDomains(): DomainConfig[] {
  if (!isBrowser()) return DEFAULT_DOMAINS;
  const raw = window.localStorage.getItem(KEYS.domains);
  if (!raw) return DEFAULT_DOMAINS;
  const custom = JSON.parse(raw) as DomainConfig[];
  return [
    ...DEFAULT_DOMAINS,
    ...custom
      .filter((d) => d.isCustom)
      .map((d) => ({ ...d, experimental: true })),
  ];
}

export function saveCustomDomain(domain: DomainConfig): DomainConfig[] {
  const existing = loadDomains().filter((d) => d.isCustom && d.key !== domain.key);
  const next = [...existing, { ...domain, isCustom: true, experimental: true }];
  if (isBrowser()) {
    window.localStorage.setItem(KEYS.domains, JSON.stringify(next));
  }
  return [...DEFAULT_DOMAINS, ...next];
}

export function removeCustomDomain(key: string): DomainConfig[] {
  const next = loadDomains().filter((d) => d.isCustom && d.key !== key);
  if (isBrowser()) {
    window.localStorage.setItem(KEYS.domains, JSON.stringify(next));
  }
  return [...DEFAULT_DOMAINS, ...next];
}

export function loadHistory(): ScanRecord[] {
  if (!isBrowser()) return [];
  const raw = window.localStorage.getItem(KEYS.history);
  if (!raw) return [];
  return JSON.parse(raw) as ScanRecord[];
}

export function saveScanRecord(record: ScanRecord): ScanRecord[] {
  const current = loadHistory().filter((r) => r.id !== record.id);
  const next = [record, ...current].slice(0, MAX_HISTORY_ITEMS);
  if (isBrowser()) {
    // Let quota errors propagate instead of silently dropping records/fields.
    window.localStorage.setItem(KEYS.history, JSON.stringify(next));
  }
  return next;
}

export function updateScanFeedback(
  id: string,
  feedback: NonNullable<ScanRecord["userFeedback"]>
): ScanRecord[] {
  const next = loadHistory().map((item) =>
    item.id === id ? { ...item, userFeedback: feedback } : item
  );
  if (isBrowser()) {
    window.localStorage.setItem(KEYS.history, JSON.stringify(next));
  }
  return next;
}

export function deleteScanRecord(id: string): ScanRecord[] {
  const next = loadHistory().filter((item) => item.id !== id);
  if (isBrowser()) {
    window.localStorage.setItem(KEYS.history, JSON.stringify(next));
  }
  return next;
}

export function clearHistory(): void {
  if (!isBrowser()) return;
  window.localStorage.removeItem(KEYS.history);
}

export function loadImportedMetrics(): WebMetricsBundle | null {
  if (!isBrowser()) return null;
  const raw = window.localStorage.getItem(KEYS.metrics);
  if (!raw) return null;
  return JSON.parse(raw) as WebMetricsBundle;
}

export function saveImportedMetrics(bundle: WebMetricsBundle): void {
  if (!isBrowser()) return;
  window.localStorage.setItem(KEYS.metrics, JSON.stringify(bundle));
}

export function exportJsonDownload(filename: string, data: unknown): void {
  if (!isBrowser()) return;
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function exportTextDownload(filename: string, content: string, mime = "text/plain"): void {
  if (!isBrowser()) return;
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function createFeedbackCsv(records: ScanRecord[]): string {
  const headers = [
    "id",
    "created_at",
    "file_name",
    "state",
    "routed_domain",
    "predicted_label",
    "score",
    "score_kind",
    "is_correct",
    "corrected_domain",
    "corrected_label",
    "notes",
  ];
  const esc = (v: unknown) => `"${String(v ?? "").replaceAll('"', '""')}"`;
  const rows = records
    .filter((r) => r.userFeedback)
    .map((r) =>
      [
        r.id,
        r.createdAt,
        r.fileName,
        r.state,
        r.routing.category,
        r.primaryResult?.label ?? "",
        r.primaryResult ? r.primaryResult.score.toFixed(4) : "",
        r.primaryResult?.scoreKind ?? "",
        r.userFeedback?.isCorrect,
        r.userFeedback?.correctedDomain ?? "",
        r.userFeedback?.correctedLabel ?? "",
        r.userFeedback?.notes ?? "",
      ]
        .map(esc)
        .join(",")
    );
  return [headers.join(","), ...rows].join("\n");
}
