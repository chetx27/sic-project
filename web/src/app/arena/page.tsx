"use client";

import { useRef, useState } from "react";
import { Loader2, Upload } from "lucide-react";
import { DEFAULT_DOMAINS } from "@/lib/constants";
import { loadDomains, loadSettings } from "@/lib/storage";
import { runColabTfjsClassifier } from "@/lib/tfjsBridge";
import type { InferenceEngineResult } from "@/lib/types";
import {
  runClipClassClassifier,
  runClipDomainRouter,
  runDetrDetector,
  runVitClassifier,
} from "@/lib/visionEngine";

const ENGINE_LABELS: Record<InferenceEngineResult["engine"], string> = {
  "hf-clip": "Zero-Shot (SigLIP-B/16)",
  "hf-vit": "Vision Transformer (1K)",
  "hf-detr": "Object Detector",
  "colab-tfjs": "Custom MobileNetV2",
};

export default function ComparePage() {
  const fileRef = useRef<HTMLInputElement>(null);
  const [imageSrc, setImageSrc] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [results, setResults] = useState<InferenceEngineResult[]>([]);
  const [status, setStatus] = useState("");

  const runComparison = async (src: string) => {
    setImageSrc(src);
    setRunning(true);
    setResults([]);
    const settings = loadSettings();
    const domains = loadDomains();

    try {
      setStatus("Routing image...");
      const route = await runClipDomainRouter(src, domains, {
        minConfidence: settings.minConfidence,
        minMargin: settings.minMargin,
        preferWebGPU: settings.preferWebGPU,
      });
      const domain = domains.find((d) => d.key === route.category) ?? domains[0];
      const collected: InferenceEngineResult[] = [];

      setStatus("Running Vision Transformer (1,000 classes)...");
      collected.push(await runVitClassifier(src, settings.preferWebGPU));
      setResults([...collected]);

      if (domains.some((d) => d.key === route.category)) {
        setStatus(`Running open-vocabulary ${domain.label.toLowerCase()} classifier...`);
        collected.push(await runClipClassClassifier(src, domain, settings.preferWebGPU));
        setResults([...collected]);
      }

      setStatus("Running object detector...");
      collected.push(await runDetrDetector(src, settings.preferWebGPU));
      setResults([...collected]);

      const custom = await runColabTfjsClassifier(domain.key, src).catch(() => null);
      if (custom) {
        collected.push(custom);
        setResults([...collected]);
      }
      setStatus("");
    } catch (err) {
      setStatus(`Error: ${(err as Error).message}`);
    } finally {
      setRunning(false);
    }
  };

  const fastest =
    results.length > 0
      ? results.reduce((a, b) => (a.latencyMs < b.latencyMs ? a : b))
      : null;

  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6">
      <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Compare</h1>
          <p className="mt-1 text-sm text-[var(--muted)]">
            Run one image across multiple vision models side by side.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <input
            ref={fileRef}
            type="file"
            accept="image/*"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) runComparison(URL.createObjectURL(f));
            }}
            className="hidden"
          />
          <button
            type="button"
            disabled={running}
            onClick={() => fileRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--primary)] px-3.5 py-2 text-xs font-medium text-[var(--primary-ink)] disabled:opacity-40"
          >
            <Upload className="h-3.5 w-3.5" aria-hidden="true" />
            Choose image
          </button>
        </div>
      </div>

      {!imageSrc && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-8">
          {DEFAULT_DOMAINS.map((d) => (
            <button
              key={d.key}
              type="button"
              disabled={running}
              onClick={() => d.sampleUrl && runComparison(d.sampleUrl)}
              className="group text-left"
            >
              <div className="aspect-[4/3] overflow-hidden rounded-xl border border-[var(--line)] bg-[var(--subtle)]">
                {d.sampleUrl && (
                  <img
                    src={d.sampleUrl}
                    alt={`${d.label} sample`}
                    className="h-full w-full object-cover transition-transform duration-500 group-hover:scale-[1.03]"
                  />
                )}
              </div>
              <span className="mt-1.5 block text-xs font-medium text-[var(--muted)] group-hover:text-[var(--ink)]">
                {d.label}
              </span>
            </button>
          ))}
        </div>
      )}

      {running && (
        <div role="status" className="mb-6 space-y-2">
          <div className="flex items-center gap-2.5 text-xs text-[var(--signal)]">
            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            <span>{status}</span>
          </div>
          <div className="h-[3px] w-full rounded-full loading-line-indeterminate" />
        </div>
      )}
      {!running && status.startsWith("Error:") && (
        <p role="alert" className="mb-6 text-xs text-rose-400">
          {status}
        </p>
      )}

      {imageSrc && (
        <div className="space-y-8">
          <div className="relative overflow-hidden rounded-xl border border-[var(--line)] bg-[#060808] p-4 flex justify-center">
            {running && <div className="scan-beam"><div className="scan-beam-trail" /></div>}
            <img src={imageSrc} alt="Comparison input" className="max-h-72 rounded-lg object-contain" />
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-x-8 gap-y-8">
            {results.map((res) => (
              <article key={res.engine} className="border-t border-[var(--line)] pt-4 flex flex-col gap-4">
                <div className="flex items-center justify-between text-[11px] text-[var(--muted)]">
                  <span>{ENGINE_LABELS[res.engine]}</span>
                  <span className="font-mono tabular-nums">
                    {res.latencyMs}ms{fastest?.engine === res.engine ? " · fastest" : ""}
                  </span>
                </div>

                <div>
                  <h2 className="text-lg font-semibold tracking-tight leading-snug">
                    {res.label.replaceAll("_", " ")}
                  </h2>
                  <p className="font-mono text-sm tabular-nums text-[var(--muted)]">
                    {(res.confidence * 100).toFixed(1)}%
                  </p>
                </div>

                <ul className="space-y-2 text-xs">
                  {res.topK.slice(0, 4).map((t, i) => (
                    <li key={`${t.label}-${i}`} className="space-y-1">
                      <div className="flex justify-between">
                        <span className={i === 0 ? "text-[var(--ink)]" : "text-[var(--muted)] truncate pr-2"}>
                          {t.label.replaceAll("_", " ")}
                        </span>
                        <span className="font-mono tabular-nums text-[var(--muted)]">
                          {(t.score * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-[2px] w-full bg-[var(--subtle)]">
                        <div
                          className="h-full bg-[var(--bar)]"
                          style={{ width: `${Math.max(2, t.score * 100)}%`, opacity: i === 0 ? 1 : 0.35 }}
                        />
                      </div>
                    </li>
                  ))}
                </ul>

                <p className="mt-auto text-[11px] font-mono text-[var(--muted)] truncate">
                  {res.modelId}
                </p>
              </article>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
