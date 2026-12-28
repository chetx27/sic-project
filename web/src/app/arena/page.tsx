"use client";

import { useEffect, useRef, useState } from "react";
import { Loader2, Upload } from "lucide-react";
import { DEFAULT_DOMAINS } from "@/lib/constants";
import { loadDomains, loadSettings } from "@/lib/storage";
import type { InferenceEngineResult } from "@/lib/types";
import {
  runDetrDetector,
  runSiglipClassClassifier,
  runSiglipDomainRouter,
  runVitClassifier,
} from "@/lib/visionEngine";

const SCALE_LABELS: Record<InferenceEngineResult["scoreKind"], string> = {
  similarity: "SigLIP sigmoid similarity (not probability)",
  probability: "ImageNet-1K softmax probability (uncalibrated)",
  detector_score: "DETR detector score",
};

export default function LineupPage() {
  const fileRef = useRef<HTMLInputElement>(null);
  const urlsRef = useRef<string[]>([]);
  const [imageSrc, setImageSrc] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [results, setResults] = useState<InferenceEngineResult[]>([]);
  const [status, setStatus] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      for (const u of urlsRef.current) URL.revokeObjectURL(u);
      urlsRef.current = [];
    };
  }, []);

  const runComparison = async (src: string) => {
    setImageSrc(src);
    setRunning(true);
    setResults([]);
    setErrorMsg(null);

    try {
      const settings = loadSettings();
      const domains = loadDomains();

      setStatus("Routing with SigLIP-B/16");
      const route = await runSiglipDomainRouter(src, domains, {
        minSimilarity: settings.minSimilarity,
        minMargin: settings.minMargin,
        preferWebGPU: settings.preferWebGPU,
      });

      const collected: InferenceEngineResult[] = [];
      const domain = domains.find((d) => d.key === route.category);
      if (domain) {
        setStatus(`Running SigLIP within ${domain.label}`);
        collected.push(await runSiglipClassClassifier(src, domain, settings.preferWebGPU));
        setResults([...collected]);
      }

      setStatus("Running ImageNet-1K ViT-B/16");
      collected.push(await runVitClassifier(src, settings.preferWebGPU));
      setResults([...collected]);

      setStatus("Running DETR object detector");
      collected.push(await runDetrDetector(src, settings.preferWebGPU));
      setResults([...collected]);
      setStatus("");
    } catch (err) {
      setErrorMsg((err as Error).message || "Comparison failed.");
      setStatus("");
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="mx-auto max-w-6xl px-4 py-8 sm:px-6 space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Lineup</h1>
          <p className="mt-1 text-sm text-[var(--muted)]">
            Run independent models on the same photograph. Scores are shown on their own scales and never compared across models.
          </p>
        </div>
        <div>
          <input
            ref={fileRef}
            type="file"
            accept="image/*"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) {
                const url = URL.createObjectURL(f);
                urlsRef.current.push(url);
                runComparison(url);
              }
            }}
            className="hidden"
          />
          <button
            type="button"
            disabled={running}
            onClick={() => fileRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-[2px] bg-[var(--ink)] px-3.5 py-2 text-xs font-medium text-[var(--bg)] disabled:opacity-40"
          >
            <Upload className="h-3.5 w-3.5" aria-hidden="true" />
            Choose image
          </button>
        </div>
      </div>

      {!imageSrc && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          {DEFAULT_DOMAINS.map((d) => (
            <button
              key={d.key}
              type="button"
              disabled={running}
              onClick={() => d.sampleUrl && runComparison(d.sampleUrl)}
              className="text-left rounded-[2px] border border-[var(--line)] bg-[var(--surface)] overflow-hidden hover:border-[var(--ink)]"
            >
              {d.sampleUrl && (
                <img src={d.sampleUrl} alt={`${d.label} sample`} className="aspect-[4/3] w-full object-cover bg-[var(--well)]" />
              )}
              <span className="block px-2.5 py-2 text-xs">{d.label}</span>
            </button>
          ))}
        </div>
      )}

      {running && (
        <div role="status" className="flex items-center gap-2 text-xs text-[var(--muted)]">
          <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
          <span>{status}</span>
        </div>
      )}

      {errorMsg && (
        <p role="alert" className="rounded-[2px] border border-[var(--pencil)] bg-[var(--surface)] px-4 py-3 text-xs">
          Failed: {errorMsg}
        </p>
      )}

      {imageSrc && (
        <div className="space-y-6">
          <div className="flex justify-center rounded-[2px] border border-[var(--line)] bg-[var(--well)] p-4">
            <img src={imageSrc} alt="Comparison input" className="max-h-72 object-contain" />
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {results.map((res) => (
              <article
                key={res.engine}
                className="rounded-[2px] border border-[var(--line)] bg-[var(--surface)] p-4 flex flex-col gap-3"
              >
                <div className="flex items-center justify-between text-xs text-[var(--muted)]">
                  <span>{res.modelId}</span>
                  <span className="tabular-nums">{res.latencyMs} ms</span>
                </div>
                <div>
                  <h2 className="text-base font-semibold">{res.label.replaceAll("_", " ")}</h2>
                  <p className="text-xs text-[var(--muted)] tabular-nums">
                    {res.scoreKind === "probability"
                      ? `${(res.score * 100).toFixed(1)}%`
                      : res.score.toFixed(3)}{" "}
                    · {SCALE_LABELS[res.scoreKind]}
                  </p>
                </div>
                <ul className="space-y-1 text-xs">
                  {res.topK.slice(0, 5).map((t, i) => (
                    <li key={`${t.label}-${i}`} className="flex justify-between">
                      <span className={i === 0 ? "text-[var(--ink)]" : "text-[var(--muted)]"}>
                        {t.label.replaceAll("_", " ")}
                      </span>
                      <span className="tabular-nums text-[var(--muted)]">
                        {t.scoreKind === "probability"
                          ? `${(t.score * 100).toFixed(1)}%`
                          : t.score.toFixed(3)}
                      </span>
                    </li>
                  ))}
                </ul>
              </article>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
