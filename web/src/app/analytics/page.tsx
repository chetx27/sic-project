"use client";

import { useEffect, useRef, useState } from "react";
import { Upload } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { REAL_DATASET_STATS } from "@/lib/constants";
import { loadImportedMetrics, saveImportedMetrics } from "@/lib/storage";
import type { WebMetricsBundle } from "@/lib/types";

export default function MetricsPage() {
  const fileRef = useRef<HTMLInputElement>(null);
  const [bundle, setBundle] = useState<WebMetricsBundle | null>(null);
  const [selectedCat, setSelectedCat] = useState("");
  const [importError, setImportError] = useState<string | null>(null);

  useEffect(() => {
    const saved = loadImportedMetrics();
    if (saved) {
      setBundle(saved);
      setSelectedCat(Object.keys(saved.categories)[0] ?? "");
      return;
    }
    fetch("/metrics/web_metrics_bundle.json")
      .then((res) => (res.ok ? res.json() : null))
      .then((data: WebMetricsBundle | null) => {
        if (data?.categories && Object.keys(data.categories).length > 0) {
          setBundle(data);
          setSelectedCat(Object.keys(data.categories)[0]);
        }
      })
      .catch(() => {});
  }, []);

  const handleImport = async (file: File | undefined) => {
    if (!file) return;
    setImportError(null);
    try {
      const parsed = JSON.parse(await file.text()) as WebMetricsBundle;
      if (!parsed.categories || typeof parsed.categories !== "object") {
        throw new Error("Expected an evaluation JSON file with a categories field.");
      }
      saveImportedMetrics(parsed);
      setBundle(parsed);
      setSelectedCat(Object.keys(parsed.categories)[0] ?? "");
    } catch (err) {
      setImportError((err as Error).message);
    }
  };

  const activeData = bundle?.categories[selectedCat];
  const curveRows = activeData?.training_history
    ? activeData.training_history.epochs.map((epoch, idx) => ({
        epoch,
        train: activeData.training_history!.metrics.accuracy?.[idx] ?? null,
        val: activeData.training_history!.metrics.val_accuracy?.[idx] ?? null,
      }))
    : [];

  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6 space-y-12">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Metrics</h1>
          <p className="mt-1 text-sm text-[var(--muted)]">
            Dataset balance and evaluation results.
          </p>
        </div>
        <div>
          <input
            ref={fileRef}
            type="file"
            accept="application/json"
            onChange={(e) => handleImport(e.target.files?.[0])}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--line)] px-3.5 py-2 text-xs font-medium hover:border-[var(--ink)]/40 transition-colors"
          >
            <Upload className="h-3.5 w-3.5" aria-hidden="true" />
            Import evaluation JSON
          </button>
        </div>
      </div>

      {/* Minimal Metric Line */}
      <dl className="grid grid-cols-2 sm:grid-cols-4 gap-6 border-y border-[var(--line)] py-6">
        {[
          { label: "Raw images", val: REAL_DATASET_STATS.totalRawImages.toLocaleString() },
          { label: "After deduplication", val: REAL_DATASET_STATS.preprocessing.kept.toLocaleString() },
          { label: "Train / Val / Test", val: "70 / 15 / 15" },
          { label: "Classes", val: String(REAL_DATASET_STATS.totalClasses) },
        ].map((item) => (
          <div key={item.label}>
            <dt className="text-xs text-[var(--muted)]">{item.label}</dt>
            <dd className="mt-1 font-mono text-2xl font-medium tabular-nums tracking-tight">
              {item.val}
            </dd>
          </div>
        ))}
      </dl>

      {/* Monochrome Class Distribution */}
      <section>
        <h2 className="text-sm font-medium mb-4">Class distribution</h2>
        <div className="h-72 w-full rounded-xl border border-[var(--line)] bg-[var(--surface)] p-4">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={REAL_DATASET_STATS.distribution} margin={{ bottom: 48, left: -12 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(161,161,170,0.12)" vertical={false} />
              <XAxis
                dataKey="className"
                angle={-35}
                textAnchor="end"
                interval={0}
                tick={{ fill: "#8e8e96", fontSize: 10 }}
                axisLine={{ stroke: "rgba(161,161,170,0.18)" }}
                tickLine={false}
              />
              <YAxis tick={{ fill: "#8e8e96", fontSize: 10 }} axisLine={false} tickLine={false} />
              <Tooltip
                cursor={{ fill: "rgba(161,161,170,0.08)" }}
                contentStyle={{
                  background: "#111113",
                  border: "1px solid rgba(255,255,255,0.12)",
                  borderRadius: 8,
                  fontSize: 12,
                }}
              />
              <Bar dataKey="count" fill="#10b981" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      {importError && <p role="alert" className="text-xs text-rose-400">{importError}</p>}

      {/* Evaluation Section */}
      <section className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-sm font-medium">Held-out test evaluation</h2>
          {bundle && (
            <div className="flex gap-1.5">
              {Object.keys(bundle.categories).map((cat) => (
                <button
                  key={cat}
                  type="button"
                  aria-pressed={selectedCat === cat}
                  onClick={() => setSelectedCat(cat)}
                  className={`rounded-md px-3 py-1 text-xs capitalize transition-colors ${
                    selectedCat === cat
                      ? "bg-[var(--primary)] text-[var(--primary-ink)] font-medium"
                      : "text-[var(--muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  {cat}
                </button>
              ))}
            </div>
          )}
        </div>

        {!bundle ? (
          <div className="rounded-xl border border-dashed border-[var(--line)] px-6 py-12 text-center text-xs text-[var(--muted)]">
            No evaluation results loaded yet. After training in Colab, import{" "}
            <code className="font-mono">web_metrics_bundle.json</code> to inspect accuracy, curves, and confusion matrices.
          </div>
        ) : (
          activeData && (
            <div className="space-y-8">
              <dl className="grid grid-cols-2 sm:grid-cols-4 gap-6 border-b border-[var(--line)] pb-6">
                {[
                  { label: "Accuracy", val: `${(activeData.metrics.accuracy * 100).toFixed(2)}%` },
                  { label: "Macro F1", val: `${(activeData.metrics.macro_f1 * 100).toFixed(2)}%` },
                  { label: "ECE", val: activeData.metrics.ece.toFixed(4) },
                  { label: "Samples", val: String(activeData.metrics.num_samples) },
                ].map((s) => (
                  <div key={s.label}>
                    <dt className="text-xs text-[var(--muted)]">{s.label}</dt>
                    <dd className="mt-1 font-mono text-2xl font-medium tabular-nums">{s.val}</dd>
                  </div>
                ))}
              </dl>

              {curveRows.length > 0 && (
                <div className="h-64 w-full rounded-xl border border-[var(--line)] bg-[var(--surface)] p-4">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={curveRows}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(161,161,170,0.12)" vertical={false} />
                      <XAxis dataKey="epoch" tick={{ fill: "#8e8e96", fontSize: 11 }} />
                      <YAxis tick={{ fill: "#8e8e96", fontSize: 11 }} />
                      <Tooltip contentStyle={{ background: "#111113", border: "1px solid rgba(255,255,255,0.12)", borderRadius: 8 }} />
                      <Legend />
                      <Line type="monotone" dataKey="train" name="Train" stroke="#34d399" strokeWidth={2} dot={false} />
                      <Line type="monotone" dataKey="val" name="Validation" stroke="#8e9b97" strokeWidth={1.8} strokeDasharray="4 4" dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
                <div className="table-wrapper" tabIndex={0} role="region" aria-label="Per-class metrics">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-[var(--line)] text-[var(--muted)]">
                      <tr>
                        <th scope="col" className="py-2 pr-3 font-medium">Class</th>
                        <th scope="col" className="py-2 pr-3 font-medium text-right">Precision</th>
                        <th scope="col" className="py-2 pr-3 font-medium text-right">Recall</th>
                        <th scope="col" className="py-2 pr-3 font-medium text-right">F1</th>
                        <th scope="col" className="py-2 font-medium text-right">n</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeData.metrics.per_class.map((row) => (
                        <tr key={row.class_name} className="border-b border-[var(--line)]/60">
                          <th scope="row" className="py-2 pr-3 font-normal">{row.class_name}</th>
                          <td className="py-2 pr-3 font-mono tabular-nums text-right text-[var(--muted)]">{row.precision.toFixed(3)}</td>
                          <td className="py-2 pr-3 font-mono tabular-nums text-right text-[var(--muted)]">{row.recall.toFixed(3)}</td>
                          <td className="py-2 pr-3 font-mono tabular-nums text-right">{row.f1.toFixed(3)}</td>
                          <td className="py-2 font-mono tabular-nums text-right text-[var(--muted)]">{row.support}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="table-wrapper" tabIndex={0} role="region" aria-label="Confusion matrix">
                  <table className="w-full border-collapse text-center text-[11px] font-mono tabular-nums">
                    <thead>
                      <tr>
                        <th scope="col" className="p-1.5 text-left font-sans font-medium text-[var(--muted)]">Actual / Pred</th>
                        {activeData.metrics.class_names.map((c) => (
                          <th key={c} scope="col" className="p-1.5 font-sans font-medium text-[var(--muted)]">{c}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {activeData.metrics.confusion_matrix.map((row, rIdx) => {
                        const maxVal = Math.max(1, ...row);
                        return (
                          <tr key={rIdx}>
                            <th scope="row" className="p-1.5 text-left font-sans font-normal text-[var(--muted)]">
                              {activeData.metrics.class_names[rIdx]}
                            </th>
                            {row.map((val, cIdx) => {
                              const opacity = (val / maxVal) * 0.45;
                              return (
                                <td
                                  key={cIdx}
                                  className="p-1.5 border border-[var(--line)]/50"
                                  style={{
                                    backgroundColor:
                                      rIdx === cIdx
                                        ? `rgba(244, 244, 245, ${0.06 + opacity})`
                                        : val > 0
                                        ? `rgba(161, 161, 170, ${opacity * 0.5})`
                                        : "transparent",
                                  }}
                                >
                                  {val}
                                </td>
                              );
                            })}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )
        )}
      </section>
    </div>
  );
}
