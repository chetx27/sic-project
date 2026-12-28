import { DEFAULT_DOMAINS, DEFAULT_SETTINGS } from "./constants";
import type { AppSettings, DomainConfig, ScanRecord, WebMetricsBundle } from "./types";

const KEYS = {
  settings: "aperture_settings_v1",
  history: "aperture_history_v1",
  domains: "aperture_custom_domains_v1",
  metrics: "aperture_imported_metrics_v1",
} as const;

const MAX_HISTORY_ITEMS = 60;

function isBrowser(): boolean {
  return typeof window !== "undefined";
}

export function loadSettings(): AppSettings {
  if (!isBrowser()) return DEFAULT_SETTINGS;
  try {
    const raw = window.localStorage.getItem(KEYS.settings);
    if (!raw) return DEFAULT_SETTINGS;
    return { ...DEFAULT_SETTINGS, ...(JSON.parse(raw) as Partial<AppSettings>) };
  } catch {
    return DEFAULT_SETTINGS;
  }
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
  try {
    const raw = window.localStorage.getItem(KEYS.domains);
    if (!raw) return DEFAULT_DOMAINS;
    const custom = JSON.parse(raw) as DomainConfig[];
    return [...DEFAULT_DOMAINS, ...custom.filter((d) => d.isCustom)];
  } catch {
    return DEFAULT_DOMAINS;
  }
}

export function saveCustomDomain(domain: DomainConfig): DomainConfig[] {
  const existing = loadDomains().filter((d) => d.isCustom && d.key !== domain.key);
  const next = [...existing, { ...domain, isCustom: true }];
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
  try {
    const raw = window.localStorage.getItem(KEYS.history);
    if (!raw) return [];
    return JSON.parse(raw) as ScanRecord[];
  } catch {
    return [];
  }
}

export function saveScanRecord(record: ScanRecord): ScanRecord[] {
  const current = loadHistory().filter((r) => r.id !== record.id);
  const next = [record, ...current].slice(0, MAX_HISTORY_ITEMS);
  if (isBrowser()) {
    try {
      window.localStorage.setItem(KEYS.history, JSON.stringify(next));
    } catch {
      // If quota is tight, strip heavy heatmaps on older records
      const compact = next.map((item, idx) =>
        idx > 5 ? { ...item, heatmapDataUrl: undefined } : item
      );
      window.localStorage.setItem(KEYS.history, JSON.stringify(compact.slice(0, 25)));
    }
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
  try {
    const raw = window.localStorage.getItem(KEYS.metrics);
    if (!raw) return null;
    return JSON.parse(raw) as WebMetricsBundle;
  } catch {
    return null;
  }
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

export function exportTextDownload(filename: string, content: string, mime = "text/markdown"): void {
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
    "routed_domain",
    "predicted_label",
    "confidence",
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
        r.routing.category,
        r.primaryResult.label,
        r.primaryResult.confidence.toFixed(4),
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
