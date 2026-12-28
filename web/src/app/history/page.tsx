"use client";

import { useEffect, useState } from "react";
import { Download, Search, Trash2 } from "lucide-react";
import {
  clearHistory,
  createFeedbackCsv,
  deleteScanRecord,
  exportJsonDownload,
  exportTextDownload,
  loadHistory,
} from "@/lib/storage";
import type { ScanRecord } from "@/lib/types";

export default function ReviewPage() {
  const [records, setRecords] = useState<ScanRecord[]>([]);
  const [domainFilter, setDomainFilter] = useState("all");
  const [query, setQuery] = useState("");
  const [storageError, setStorageError] = useState<string | null>(null);

  useEffect(() => {
    try {
      setRecords(loadHistory());
    } catch (err) {
      setStorageError(`Could not read history storage: ${(err as Error).message}`);
    }
  }, []);

  const filtered = records.filter((r) => {
    const matchesDomain = domainFilter === "all" || r.routing.category === domainFilter;
    const label = r.primaryResult?.label ?? r.state;
    const hay = `${r.fileName} ${r.routing.category} ${label}`.toLowerCase();
    return matchesDomain && hay.includes(query.trim().toLowerCase());
  });

  const feedbackCount = records.filter((r) => r.userFeedback).length;

  return (
    <div className="mx-auto max-w-6xl px-4 py-8 sm:px-6 space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Review</h1>
          <p className="mt-1 text-sm text-[var(--muted)]">
            {records.length} stored in localStorage (IndexedDB migration scheduled in Phase 4) · {feedbackCount} reviewed
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs">
          <button
            type="button"
            disabled={feedbackCount === 0}
            onClick={() =>
              exportTextDownload("feedback.csv", createFeedbackCsv(records), "text/csv")
            }
            className="inline-flex items-center gap-1.5 rounded-[2px] border border-[var(--line)] px-3 py-1.5 disabled:opacity-35"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            Export CSV
          </button>
          <button
            type="button"
            disabled={records.length === 0}
            onClick={() => exportJsonDownload("aperture_history.json", records)}
            className="rounded-[2px] border border-[var(--line)] px-3 py-1.5 disabled:opacity-35"
          >
            JSON
          </button>
          <button
            type="button"
            disabled={records.length === 0}
            onClick={() => {
              clearHistory();
              setRecords([]);
            }}
            className="rounded-[2px] border border-[var(--pencil)] px-3 py-1.5 text-[var(--pencil)] disabled:opacity-35"
          >
            Clear
          </button>
        </div>
      </div>

      {storageError && (
        <div role="alert" className="rounded-[2px] border border-[var(--pencil)] bg-[var(--surface)] px-4 py-3 text-xs">
          {storageError}
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-1.5 text-xs">
          {["all", "roads", "crops", "fruits", "animals", "outside_domain"].map((dom) => (
            <button
              key={dom}
              type="button"
              aria-pressed={domainFilter === dom}
              onClick={() => setDomainFilter(dom)}
              className={`rounded-[2px] border px-2.5 py-1 ${
                domainFilter === dom
                  ? "border-[var(--ink)] bg-[var(--ink)] text-[var(--bg)]"
                  : "border-[var(--line)] text-[var(--muted)]"
              }`}
            >
              {dom}
            </button>
          ))}
        </div>
        <div className="relative w-full sm:w-56">
          <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-[var(--muted)]" aria-hidden="true" />
          <label htmlFor="review-search" className="visually-hidden">Search</label>
          <input
            id="review-search"
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter..."
            className="w-full rounded-[2px] border border-[var(--line)] bg-[var(--surface)] pl-8 pr-3 py-1.5 text-xs"
          />
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="rounded-[2px] border border-dashed border-[var(--line)] px-6 py-14 text-center text-xs text-[var(--muted)]">
          No records match the current filter.
        </div>
      ) : (
        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4">
          {filtered.map((item) => (
            <article key={item.id} className="rounded-[2px] border border-[var(--line)] bg-[var(--surface)] overflow-hidden">
              <div className="relative aspect-[4/3] bg-[var(--well)]">
                <img src={item.thumbnailDataUrl} alt={item.fileName} className="h-full w-full object-cover" />
                <button
                  type="button"
                  onClick={() => setRecords(deleteScanRecord(item.id))}
                  aria-label={`Delete ${item.fileName}`}
                  className="absolute top-1.5 right-1.5 rounded-[2px] bg-[var(--well)]/90 border border-[var(--line)] p-1 text-[var(--ink)]"
                >
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
              <div className="p-2.5 space-y-1 text-xs">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="font-medium truncate">
                    {item.primaryResult ? item.primaryResult.label.replaceAll("_", " ") : item.state}
                  </span>
                  {item.primaryResult && (
                    <span className="tabular-nums text-[var(--muted)]">
                      {item.primaryResult.score.toFixed(3)}
                    </span>
                  )}
                </div>
                <div className="flex items-center justify-between text-[11px] text-[var(--muted)]">
                  <span>{item.routing.category}</span>
                  <span>
                    {item.userFeedback
                      ? item.userFeedback.isCorrect
                        ? "Accepted"
                        : "Corrected"
                      : item.state}
                  </span>
                </div>
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
