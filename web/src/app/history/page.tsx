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

export default function ArchivePage() {
  const [records, setRecords] = useState<ScanRecord[]>([]);
  const [domainFilter, setDomainFilter] = useState("all");
  const [query, setQuery] = useState("");

  useEffect(() => {
    setRecords(loadHistory());
  }, []);

  const filtered = records.filter((r) => {
    const matchesDomain = domainFilter === "all" || r.routing.category === domainFilter;
    const hay = `${r.fileName} ${r.routing.category} ${r.primaryResult.label}`.toLowerCase();
    return matchesDomain && hay.includes(query.trim().toLowerCase());
  });

  const feedbackCount = records.filter((r) => r.userFeedback).length;

  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6">
      <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Archive</h1>
          <p className="mt-1 text-sm text-[var(--muted)]">
            {records.length} saved · {feedbackCount} reviewed
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs text-[var(--muted)]">
          <button
            type="button"
            disabled={feedbackCount === 0}
            onClick={() =>
              exportTextDownload("feedback.csv", createFeedbackCsv(records), "text/csv")
            }
            className="inline-flex items-center gap-1.5 hover:text-[var(--ink)] disabled:opacity-35"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            Export CSV
          </button>
          <button
            type="button"
            disabled={records.length === 0}
            onClick={() => exportJsonDownload("aperture_archive.json", records)}
            className="hover:text-[var(--ink)] disabled:opacity-35"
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
            className="hover:text-rose-400 disabled:opacity-35"
          >
            Clear
          </button>
        </div>
      </div>

      <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-1.5 text-xs">
          {["all", "animals", "crops", "fruits", "roads", "unsupported"].map((dom) => (
            <button
              key={dom}
              type="button"
              aria-pressed={domainFilter === dom}
              onClick={() => setDomainFilter(dom)}
              className={`rounded-md px-2.5 py-1 capitalize transition-colors ${
                domainFilter === dom
                  ? "bg-[var(--primary)] text-[var(--primary-ink)] font-medium"
                  : "text-[var(--muted)] hover:text-[var(--ink)]"
              }`}
            >
              {dom}
            </button>
          ))}
        </div>
        <div className="relative w-full sm:w-56">
          <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-[var(--muted)]" aria-hidden="true" />
          <label htmlFor="archive-search" className="visually-hidden">
            Search archive
          </label>
          <input
            id="archive-search"
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search..."
            className="w-full rounded-lg border border-[var(--line)] bg-[var(--surface)] pl-8 pr-3 py-1.5 text-xs"
          />
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="rounded-xl border border-dashed border-[var(--line)] px-6 py-16 text-center text-xs text-[var(--muted)]">
          Nothing archived yet. Analyzed images appear here automatically.
        </div>
      ) : (
        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4">
          {filtered.map((item) => (
            <article key={item.id} className="group space-y-2">
              <div className="relative aspect-[4/3] overflow-hidden rounded-xl border border-[var(--line)] bg-[var(--subtle)]">
                <img
                  src={item.thumbnailDataUrl}
                  alt={item.fileName}
                  className="h-full w-full object-cover transition-transform duration-500 group-hover:scale-[1.03]"
                />
                <button
                  type="button"
                  onClick={() => setRecords(deleteScanRecord(item.id))}
                  aria-label={`Delete ${item.fileName}`}
                  className="absolute top-2 right-2 rounded-md bg-black/70 p-1.5 text-white opacity-0 group-hover:opacity-100 focus-visible:opacity-100 transition-opacity"
                >
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
              <div className="flex items-baseline justify-between gap-2 text-xs">
                <span className="font-medium truncate">
                  {item.primaryResult.label.replaceAll("_", " ")}
                </span>
                <span className="font-mono tabular-nums text-[var(--muted)]">
                  {(item.primaryResult.confidence * 100).toFixed(0)}%
                </span>
              </div>
              <div className="flex items-center justify-between text-[11px] text-[var(--muted)]">
                <span className="capitalize">{item.routing.category}</span>
                {item.userFeedback && (
                  <span>{item.userFeedback.isCorrect ? "Verified" : "Corrected"}</span>
                )}
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
