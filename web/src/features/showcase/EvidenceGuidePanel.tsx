"use client";

import { useId, useMemo, useState } from "react";
import { buildEvidenceGuide } from "@/domain/evidenceGuide";
import type { PixelStats } from "@/domain/pixelStats";
import type { ShortcutBaselines } from "@/domain/schemas";
import type { PrintRecord } from "@/domain/types";

export function EvidenceGuidePanel({
  print,
  pixels,
  baselines,
}: {
  print: PrintRecord | null;
  pixels: PixelStats | null;
  baselines: ShortcutBaselines | null;
}) {
  const inputId = useId();
  const [query, setQuery] = useState("");
  const [selectedId, setSelectedId] = useState("decision");

  const answers = useMemo(
    () => buildEvidenceGuide(print, pixels, baselines),
    [print, pixels, baselines]
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return answers;
    return answers.filter(
      (a) =>
        a.question.toLowerCase().includes(q) ||
        a.summary.toLowerCase().includes(q) ||
        a.detail.toLowerCase().includes(q) ||
        a.keywords.some((k) => k.includes(q))
    );
  }, [answers, query]);

  const active = filtered.find((a) => a.id === selectedId) ?? filtered[0] ?? null;

  return (
    <section id="guide" className="border-b border-[var(--line)] bg-[var(--panel)]">
      <div className="mx-auto max-w-[1440px] px-5 py-14 md:px-10 space-y-8">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-1.5">
            <h2 className="text-[1.75rem] font-semibold tracking-tight text-[var(--paper)]">Evidence guide</h2>
            <p className="text-[0.9375rem] text-[var(--graphite)] editorial-prose">
              Deterministic explainer computed directly from the active print&apos;s model outputs, canvas pixels, and measured dataset baselines — no external LLM or scripted chat.
            </p>
          </div>
          <div className="w-full sm:w-72">
            <label htmlFor={inputId} className="visually-hidden">
              Filter guide questions
            </label>
            <input
              id={inputId}
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter: shortcut, occlusion, host..."
              className="w-full rounded-[2px] border border-[var(--line-strong)] bg-[var(--well)] px-3.5 py-2 text-[0.9375rem] text-[var(--paper)] placeholder:text-[var(--graphite)]"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
          <div className="lg:col-span-5 divide-y divide-[var(--line)] border-y border-[var(--line)]">
            {filtered.map((item) => {
              const isSelected = active?.id === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-pressed={isSelected}
                  onClick={() => setSelectedId(item.id)}
                  className={`flex w-full items-center justify-between gap-3 py-3.5 px-3 text-left text-[0.9375rem] transition-colors ${
                    isSelected
                      ? "bg-[var(--well)] text-[var(--paper)] font-medium"
                      : "text-[var(--graphite)] hover:text-[var(--paper)]"
                  }`}
                >
                  <span>{item.question}</span>
                  <span
                    className="h-2 w-2 shrink-0"
                    style={{
                      backgroundColor: isSelected ? "var(--pencil)" : "transparent",
                      border: isSelected ? "none" : "1px solid var(--line)",
                    }}
                    aria-hidden="true"
                  />
                </button>
              );
            })}
            {filtered.length === 0 && (
              <p className="py-4 px-2 text-[0.8125rem] text-[var(--graphite)]">
                No matching guide topic for &ldquo;{query}&rdquo;.
              </p>
            )}
          </div>

          <div className="lg:col-span-7 border border-[var(--line-strong)] bg-[var(--well)] p-6 md:p-8 space-y-4">
            {active ? (
              <>
                <div className="text-[0.875rem] text-[var(--graphite)]">{active.question}</div>
                <p className="text-[1.25rem] font-semibold text-[var(--paper)] leading-[1.35]">{active.summary}</p>
                <p className="editorial-prose text-[1rem] text-[var(--graphite)]">{active.detail}</p>
                <div className="border-t border-[var(--line)] pt-3.5 text-[0.8125rem] text-[var(--graphite)] tabular-nums">
                  Source: {active.source}
                </div>
              </>
            ) : (
              <p className="text-[0.8125rem] text-[var(--graphite)]">Clear your search filter to view guide answers.</p>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
