"use client";

import { useEffect, useRef, useState } from "react";
import { Upload } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { MEASURED_DATASET_STATS } from "@/lib/constants";
import { loadImportedMetrics, saveImportedMetrics } from "@/lib/storage";
import type { WebMetricsBundle } from "@/lib/types";

export default function EvaluationPage() {
  const fileRef = useRef<HTMLInputElement>(null);
  const [bundle, setBundle] = useState<WebMetricsBundle | null>(null);
  const [selectedCat, setSelectedCat] = useState("");
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [importError, setImportError] = useState<string | null>(null);

  useEffect(() => {
    try {
      const saved = loadImportedMetrics();
      if (saved) {
        setBundle(saved);
        setSelectedCat(Object.keys(saved.categories)[0] ?? "");
        return;
      }
    } catch (err) {
      setImportError(`Could not parse saved metrics: ${(err as Error).message}`);
      return;
    }

    fetch("/metrics/web_metrics_bundle.json")
      .then(async (res) => {
        if (res.status === 404) {
          setStatusMessage(
            "No committed evaluation bundle found at /metrics/web_metrics_bundle.json. Generate one via src/evaluation.py after training (Phase 3)."
          );
          return;
        }
        if (!res.ok) {
          setImportError(`Failed to load /metrics/web_metrics_bundle.json (HTTP ${res.status}).`);
          return;
        }
        const data = (await res.json()) as WebMetricsBundle;
        if (data?.categories && Object.keys(data.categories).length > 0) {
          setBundle(data);
          setSelectedCat(Object.keys(data.categories)[0]);
        }
      })
      .catch((err: Error) => {
        setImportError(`Could not fetch metrics bundle: ${err.message}`);
      });
  }, []);

  const handleImport = async (file: File | undefined) => {
    if (!file) return;
    setImportError(null);
    setStatusMessage(null);
    try {
      const parsed = JSON.parse(await file.text()) as WebMetricsBundle;
      if (!parsed.categories || typeof parsed.categories !== "object") {
        throw new Error("Expected JSON with a categories object from src/evaluation.py.");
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
    <div className="mx-auto max-w-6xl px-4 py-8 sm:px-6 space-y-10">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Evaluation</h1>
          <p className="mt-1 text-sm text-[var(--muted)]">
            Measured raw dataset counts, known shortcut baselines, and committed model metrics.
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
            className="inline-flex items-center gap-1.5 rounded-[2px] border border-[var(--line)] px-3.5 py-2 text-xs hover:border-[var(--ink)]"
          >
            <Upload className="h-3.5 w-3.5" aria-hidden="true" />
            Import evaluation JSON
          </button>
        </div>
      </div>

      <dl className="grid grid-cols-2 sm:grid-cols-4 gap-6 border-y border-[var(--line)] py-5">
        <div>
          <dt className="text-xs text-[var(--muted)]">Raw images (measured)</dt>
          <dd className="mt-1 text-2xl font-medium tabular-nums">
            {MEASURED_DATASET_STATS.totalRawImages.toLocaleString()}
          </dd>
        </div>
        <div>
          <dt className="text-xs text-[var(--muted)]">Roads country shortcut</dt>
          <dd className="mt-1 text-2xl font-medium tabular-nums text-[var(--safelight)]">
            {(MEASURED_DATASET_STATS.knownShortcuts.roadsCountryMajorityAcc * 100).toFixed(2)}%
          </dd>
        </div>
        <div>
          <dt className="text-xs text-[var(--muted)]">Crops species shortcut</dt>
          <dd className="mt-1 text-2xl font-medium tabular-nums text-[var(--safelight)]">
            {(MEASURED_DATASET_STATS.knownShortcuts.cropsSpeciesMajorityAcc * 100).toFixed(2)}%
          </dd>
        </div>
        <div>
          <dt className="text-xs text-[var(--muted)]">Fruits 100×100 share</dt>
          <dd className="mt-1 text-2xl font-medium tabular-nums text-[var(--safelight)]">
            {(MEASURED_DATASET_STATS.knownShortcuts.fruits100x100Share * 100).toFixed(1)}%
          </dd>
        </div>
      </dl>

      <section className="space-y-3">
        <h2 className="text-sm font-medium">Raw class distribution (dataset/raw, Apple=499)</h2>
        <div className="h-72 w-full rounded-[2px] border border-[var(--line)] bg-[var(--surface)] p-4">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={MEASURED_DATASET_STATS.distribution} margin={{ bottom: 48, left: -12 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(242,242,242,0.12)" vertical={false} />
              <XAxis
                dataKey="className"
                angle={-35}
                textAnchor="end"
                interval={0}
                tick={{ fill: "#a8a8a8", fontSize: 10 }}
                tickLine={false}
              />
              <YAxis tick={{ fill: "#a8a8a8", fontSize: 10 }} axisLine={false} tickLine={false} />
              <Tooltip
                cursor={{ fill: "rgba(242,242,242,0.08)" }}
                contentStyle={{
                  background: "#171717",
                  border: "1px solid rgba(242,242,242,0.2)",
                  borderRadius: 2,
                  fontSize: 12,
                }}
              />
              <Bar dataKey="count" fill="#a8a8a8" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      {importError && (
        <p role="alert" className="rounded-[2px] border border-[var(--pencil)] bg-[var(--surface)] px-4 py-3 text-xs">
          {importError}
        </p>
      )}

      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-sm font-medium">Held-out model evaluation</h2>
          {bundle && (
            <div className="flex gap-1.5">
              {Object.keys(bundle.categories).map((cat) => (
                <button
                  key={cat}
                  type="button"
                  aria-pressed={selectedCat === cat}
                  onClick={() => setSelectedCat(cat)}
                  className={`rounded-[2px] border px-3 py-1 text-xs ${
                    selectedCat === cat
                      ? "border-[var(--ink)] bg-[var(--ink)] text-[var(--bg)]"
                      : "border-[var(--line)] text-[var(--muted)]"
                  }`}
                >
                  {cat}
                </button>
              ))}
            </div>
          )}
        </div>

        {!bundle ? (
          <div className="rounded-[2px] border border-dashed border-[var(--line)] px-6 py-10 text-xs text-[var(--muted)]">
            {statusMessage ?? "No evaluation results loaded."}
          </div>
        ) : (
          activeData && (
            <div className="space-y-6">
              <dl className="grid grid-cols-2 sm:grid-cols-4 gap-6 border-b border-[var(--line)] pb-5">
                <div>
                  <dt className="text-xs text-[var(--muted)]">Accuracy</dt>
                  <dd className="mt-1 text-2xl font-medium tabular-nums">
                    {(activeData.metrics.accuracy * 100).toFixed(2)}%
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-[var(--muted)]">Macro F1</dt>
                  <dd className="mt-1 text-2xl font-medium tabular-nums">
                    {(activeData.metrics.macro_f1 * 100).toFixed(2)}%
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-[var(--muted)]">ECE</dt>
                  <dd className="mt-1 text-2xl font-medium tabular-nums">
                    {activeData.metrics.ece.toFixed(4)}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-[var(--muted)]">Samples</dt>
                  <dd className="mt-1 text-2xl font-medium tabular-nums">
                    {activeData.metrics.num_samples}
                  </dd>
                </div>
              </dl>

              {curveRows.length > 0 && (
                <div className="h-64 w-full rounded-[2px] border border-[var(--line)] bg-[var(--surface)] p-4">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={curveRows}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(242,242,242,0.12)" vertical={false} />
                      <XAxis dataKey="epoch" tick={{ fill: "#a8a8a8", fontSize: 11 }} />
                      <YAxis tick={{ fill: "#a8a8a8", fontSize: 11 }} />
                      <Tooltip contentStyle={{ background: "#171717", border: "1px solid rgba(242,242,242,0.2)", borderRadius: 2 }} />
                      <Line type="monotone" dataKey="train" name="Train" stroke="#f2f2f2" strokeWidth={1.8} dot={false} />
                      <Line type="monotone" dataKey="val" name="Validation" stroke="#a8a8a8" strokeWidth={1.5} strokeDasharray="4 4" dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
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
                          <td className="py-2 pr-3 tabular-nums text-right text-[var(--muted)]">{row.precision.toFixed(3)}</td>
                          <td className="py-2 pr-3 tabular-nums text-right text-[var(--muted)]">{row.recall.toFixed(3)}</td>
                          <td className="py-2 pr-3 tabular-nums text-right">{row.f1.toFixed(3)}</td>
                          <td className="py-2 tabular-nums text-right text-[var(--muted)]">{row.support}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="table-wrapper" tabIndex={0} role="region" aria-label="Confusion matrix">
                  <table className="w-full border-collapse text-center text-[11px] tabular-nums">
                    <thead>
                      <tr>
                        <th scope="col" className="p-1.5 text-left font-medium text-[var(--muted)]">Actual / Pred</th>
                        {activeData.metrics.class_names.map((c) => (
                          <th key={c} scope="col" className="p-1.5 font-medium text-[var(--muted)]">{c}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {activeData.metrics.confusion_matrix.map((row, rIdx) => {
                        const maxVal = Math.max(1, ...row);
                        return (
                          <tr key={rIdx}>
                            <th scope="row" className="p-1.5 text-left font-normal text-[var(--muted)]">
                              {activeData.metrics.class_names[rIdx]}
                            </th>
                            {row.map((val, cIdx) => (
                              <td
                                key={cIdx}
                                className="p-1.5 border border-[var(--line)]/60"
                                style={{
                                  backgroundColor:
                                    rIdx === cIdx
                                      ? `rgba(242,242,242,${0.06 + (val / maxVal) * 0.35})`
                                      : val > 0
                                      ? `rgba(245,166,35,${(val / maxVal) * 0.35})`
                                      : "transparent",
                                }}
                              >
                                {val}
                              </td>
                            ))}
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
