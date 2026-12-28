"use client";

import { useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { EvaluationBundleSchema } from "@/domain/schemas";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";
import { Button, Panel } from "@/ui/Primitives";

export function EvaluationLab() {
  const fileRef = useRef<HTMLInputElement>(null);
  const shortcutBaselines = useWorkbenchStore((s) => s.shortcutBaselines);
  const evaluationBundle = useWorkbenchStore((s) => s.evaluationBundle);
  const setEvaluationBundle = useWorkbenchStore((s) => s.setEvaluationBundle);
  const thresholdOverride = useWorkbenchStore((s) => s.thresholdOverride);
  const setThresholdOverride = useWorkbenchStore((s) => s.setThresholdOverride);
  const settings = useWorkbenchStore((s) => s.settings);
  const setMode = useWorkbenchStore((s) => s.setMode);
  const setFilterLabel = useWorkbenchStore((s) => s.setFilterLabel);

  const [selectedDomain, setSelectedDomain] = useState("roads");
  const [importError, setImportError] = useState<string | null>(null);

  const handleImport = async (file: File | undefined) => {
    if (!file) return;
    setImportError(null);
    try {
      const json = JSON.parse(await file.text());
      const parsed = EvaluationBundleSchema.safeParse(json);
      if (!parsed.success) {
        setImportError(`Invalid evaluation JSON schema: ${parsed.error.issues[0]?.message ?? "check format"}`);
        return;
      }
      setEvaluationBundle(parsed.data);
    } catch (err) {
      setImportError((err as Error).message);
    }
  };

  const biasChartData = shortcutBaselines
    ? Object.entries(shortcutBaselines.domains).map(([domain, stats]) => ({
        domain,
        chance: Number((stats.chance_accuracy * 100).toFixed(1)),
        metadata: Number((stats.metadata_only.accuracy * 100).toFixed(1)),
        size: Number((stats.image_size_only.accuracy * 100).toFixed(1)),
        rgb: Number((stats.mean_rgb_only.accuracy * 100).toFixed(1)),
      }))
    : [];

  const roadsLoco = shortcutBaselines?.domains.roads?.leave_one_country_out_majority;
  const activeEval = evaluationBundle?.categories[selectedDomain];

  return (
    <div className="h-full overflow-y-auto p-4 space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 className="text-[14px] font-semibold">Evaluation lab</h2>
          <p className="text-[12px] text-[var(--graphite)]">
            Real shortcut baselines measured on data/manifest.csv plus optional imported model evaluation artifacts.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <input
            ref={fileRef}
            type="file"
            accept="application/json"
            onChange={(e) => handleImport(e.target.files?.[0])}
            className="hidden"
          />
          <Button size="sm" onClick={() => fileRef.current?.click()}>
            Import evaluation JSON
          </Button>
        </div>
      </div>

      {/* Live Threshold Scrubber */}
      <Panel className="p-3 space-y-2 text-[12px]">
        <div className="flex items-center justify-between">
          <span className="font-medium">Live table acceptance threshold</span>
          <span className="tabular-nums text-[var(--graphite)]">
            {(thresholdOverride ?? settings.minSimilarity).toFixed(2)} (re-sorts prints in Inspect)
          </span>
        </div>
        <input
          type="range"
          min={0.05}
          max={0.9}
          step={0.01}
          value={thresholdOverride ?? settings.minSimilarity}
          onChange={(e) => setThresholdOverride(Number(e.target.value))}
          aria-label="Acceptance threshold"
          className="lt-range w-full"
        />
      </Panel>

      {/* Bias & Shortcut Baselines (REAL committed data!) */}
      <section className="space-y-3">
        <div className="flex items-baseline justify-between">
          <h3 className="text-[13px] font-medium">Bias view: shortcut baselines (measured, not trained CNNs)</h3>
          {shortcutBaselines && (
            <span className="text-[11px] text-[var(--graphite)] tabular-nums">
              manifest {shortcutBaselines.manifest_sha256.slice(0, 10)}
            </span>
          )}
        </div>

        {shortcutBaselines ? (
          <div className="space-y-4">
            <div className="h-64 w-full rounded-[2px] border border-[var(--line)] bg-[var(--panel)] p-3">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={biasChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(242,242,242,0.12)" vertical={false} />
                  <XAxis dataKey="domain" tick={{ fill: "#a8a8a8", fontSize: 11 }} />
                  <YAxis unit="%" domain={[0, 100]} tick={{ fill: "#a8a8a8", fontSize: 11 }} />
                  <Tooltip contentStyle={{ background: "#171717", border: "1px solid rgba(242,242,242,0.2)", borderRadius: 2 }} />
                  <Bar dataKey="chance" name="Chance" fill="#525252" />
                  <Bar dataKey="metadata" name="Metadata only" fill="#f5a623" />
                  <Bar dataKey="size" name="Image size only" fill="#d4d4d4" />
                  <Bar dataKey="rgb" name="Mean RGB only" fill="#a8a8a8" />
                </BarChart>
              </ResponsiveContainer>
            </div>

            {roadsLoco && (
              <Panel className="p-3 space-y-2">
                <div className="text-[12px] font-medium">Roads leave-one-country-out majority baseline</div>
                <div className="table-wrapper" tabIndex={0} role="region" aria-label="Roads leave-one-country-out baseline">
                  <table className="w-full text-left text-[12px]">
                    <thead className="border-b border-[var(--line)] text-[var(--graphite)]">
                      <tr>
                        <th scope="col" className="py-1.5 pr-3 font-medium">Held-out source</th>
                        <th scope="col" className="py-1.5 pr-3 font-medium">Majority pred</th>
                        <th scope="col" className="py-1.5 pr-3 font-medium text-right">Accuracy</th>
                        <th scope="col" className="py-1.5 font-medium text-right">n</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(roadsLoco).map(([country, info]) => (
                        <tr key={country} className="border-b border-[var(--line)]/50">
                          <td className="py-1.5 pr-3">{country}</td>
                          <td className="py-1.5 pr-3 text-[var(--graphite)]">{info.majority_pred}</td>
                          <td className="py-1.5 pr-3 text-right tabular-nums">{(info.accuracy * 100).toFixed(1)}%</td>
                          <td className="py-1.5 text-right tabular-nums text-[var(--graphite)]">{info.n_test}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>
            )}
          </div>
        ) : (
          <Panel className="p-4 text-[var(--graphite)]">
            No shortcut_baselines.json loaded. Run <code>.venv/bin/python scripts/shortcut_baselines.py</code>.
          </Panel>
        )}
      </section>

      {importError && (
        <p role="alert" className="rounded-[2px] border border-[var(--pencil)] bg-[var(--panel)] p-3 text-[12px]">
          {importError}
        </p>
      )}

      {/* Optional Committed/Imported Model Evaluation */}
      <section className="space-y-3">
        <h3 className="text-[13px] font-medium">Trained model evaluation</h3>
        {!evaluationBundle ? (
          <Panel className="p-4 text-[var(--graphite)]">
            No trained domain classifier evaluation bundle is committed yet. Run training per configs/*.json in Phase 3, evaluate with src/evaluation.py, then import web_metrics_bundle.json here.
          </Panel>
        ) : (
          <div className="space-y-3">
            <div className="flex gap-1.5">
              {Object.keys(evaluationBundle.categories).map((cat) => (
                <Button
                  key={cat}
                  size="sm"
                  variant={selectedDomain === cat ? "paper" : "default"}
                  onClick={() => setSelectedDomain(cat)}
                >
                  {cat}
                </Button>
              ))}
            </div>
            {activeEval && (
              <Panel className="p-3 space-y-2">
                <div className="text-[12px] tabular-nums">
                  Accuracy {(activeEval.metrics.accuracy * 100).toFixed(2)}% · Macro F1 {(activeEval.metrics.macro_f1 * 100).toFixed(2)}% · ECE {activeEval.metrics.ece.toFixed(4)}
                </div>
                <div className="table-wrapper" tabIndex={0} role="region" aria-label="Clickable confusion matrix">
                  <table className="w-full border-collapse text-center text-[11px] tabular-nums">
                    <thead>
                      <tr>
                        <th scope="col" className="p-1 text-left text-[var(--graphite)]">Actual / Pred</th>
                        {activeEval.metrics.class_names.map((c) => (
                          <th key={c} scope="col" className="p-1 text-[var(--graphite)]">{c}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {activeEval.metrics.confusion_matrix.map((row, r) => (
                        <tr key={r}>
                          <th scope="row" className="p-1 text-left font-normal text-[var(--graphite)]">
                            {activeEval.metrics.class_names[r]}
                          </th>
                          {row.map((val, c) => (
                            <td key={c} className="p-0.5 border border-[var(--line)]/50">
                              <button
                                type="button"
                                className="w-full px-2 py-1 hover:bg-[var(--surround)]"
                                onClick={() => {
                                  setFilterLabel(activeEval.metrics.class_names[c]);
                                  setMode("inspect");
                                }}
                                title="Filter table to this predicted class"
                              >
                                {val}
                              </button>
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
