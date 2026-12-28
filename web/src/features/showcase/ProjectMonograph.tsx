"use client";

import type { ShortcutBaselines } from "@/domain/schemas";

const LICENCES: Array<{ domain: string; images: string; source: string; licence: string }> = [
  { domain: "Roads", images: "1,500", source: "RDD2022 (sekilab/RoadDamageDetector)", licence: "CC-BY-SA-4.0 (verified)" },
  { domain: "Crops", images: "2,000", source: "PlantVillage (spMohanty)", licence: "CC-BY-SA-3.0 (verified)" },
  { domain: "Fruits (100×100)", images: "1,503", source: "Fruits-360 (github.com/fruits-360)", licence: "CC-BY-SA-4.0 (rename lost IDs)" },
  { domain: "Fruits (other)", images: "496", source: "Unverified mixed photos", licence: "UNVERIFIED — exclude/replace" },
  { domain: "Animals", images: "5,000", source: "Animals-10 (Kaggle)", licence: "UNVERIFIED per image (listing: GPL-2.0)" },
];

const PIPELINE_STEPS = [
  {
    n: "01",
    title: "Local ingest",
    body: "Dropped or pasted images decode into ImageBitmap objects and store as Blobs in Dexie IndexedDB — never sent to a server.",
  },
  {
    n: "02",
    title: "Domain routing",
    body: "A Web Worker runs SigLIP-B/16 with explicit prompt templates and rejects images outside roads, crops, fruits, and animals.",
  },
  {
    n: "03",
    title: "Separated scoring",
    body: "SigLIP sigmoid similarities, ViT-1K softmax probabilities, and DETR COCO-80 box scores stay on distinct scales.",
  },
  {
    n: "04",
    title: "Real explanation",
    body: "Click any label for a progressive 4×4 worker occlusion map or open Loupe for pixel readouts, masking brush, and stress dials.",
  },
  {
    n: "05",
    title: "Human review",
    body: "Flagged images order first in Review. Mark corrections with red pencil marks and export CSV or JSON for retraining.",
  },
];

export function ProjectMonograph({ baselines }: { baselines: ShortcutBaselines | null }) {
  const roadsLoco = baselines?.domains.roads?.leave_one_country_out_majority;

  return (
    <>
      {/* Band 4: What we built & what we're trying to do */}
      <section id="audit" className="border-b border-[var(--line)]">
        <div className="mx-auto max-w-[1440px] px-5 py-14 md:px-8 space-y-14">
          {/* Mission / Approach */}
          <div className="grid grid-cols-1 gap-8 lg:grid-cols-12 items-start">
            <div className="lg:col-span-5 space-y-3">
              <div className="text-[0.75rem] text-[var(--graphite)]">01 · Purpose</div>
              <h2
                className="display-heading font-semibold text-[var(--paper)]"
                style={{ fontSize: "clamp(1.75rem, 1.2rem + 2vw, 3rem)" }}
              >
                What we built, and why it refuses to bluff.
              </h2>
            </div>
            <div className="lg:col-span-7 grid grid-cols-1 sm:grid-cols-3 gap-6 text-[0.8125rem]">
              <div className="border-t border-[var(--line)] pt-3 space-y-1.5">
                <h3 className="font-medium text-[var(--paper)]">Honest scales</h3>
                <p className="text-[var(--graphite)] editorial-prose">
                  Independent SigLIP sigmoid scores are never shown as percentages or compared against ViT softmax probabilities.
                </p>
              </div>
              <div className="border-t border-[var(--line)] pt-3 space-y-1.5">
                <h3 className="font-medium text-[var(--paper)]">Leak-free audit</h3>
                <p className="text-[var(--graphite)] editorial-prose">
                  All 10,499 images are hashed, group-split globally per domain, and tested against non-semantic shortcut baselines.
                </p>
              </div>
              <div className="border-t border-[var(--line)] pt-3 space-y-1.5">
                <h3 className="font-medium text-[var(--paper)]">Zero backend</h3>
                <p className="text-[var(--graphite)] editorial-prose">
                  Inference, pixel histograms, occlusion tests, and review history run entirely in your browser with strict CSP headers.
                </p>
              </div>
            </div>
          </div>

          {/* Pipeline 01 -> 05 */}
          <div id="architecture" className="space-y-4">
            <div className="text-[0.75rem] text-[var(--graphite)]">02 · Pipeline architecture</div>
            <ol className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 border-t border-l border-[var(--line)]">
              {PIPELINE_STEPS.map((step) => (
                <li
                  key={step.n}
                  className="border-r border-b border-[var(--line)] bg-[var(--panel)] p-4 space-y-2"
                >
                  <span className="block text-[0.75rem] text-[var(--graphite)] tabular-nums">{step.n}</span>
                  <h3 className="text-[0.875rem] font-medium text-[var(--paper)]">{step.title}</h3>
                  <p className="text-[0.75rem] text-[var(--graphite)]">{step.body}</p>
                </li>
              ))}
            </ol>
          </div>

          {/* Real Dataset & Shortcut Audit */}
          <div className="space-y-6">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <div className="space-y-1">
                <div className="text-[0.75rem] text-[var(--graphite)]">03 · Measured dataset audit (10,499 images)</div>
                <h3 className="text-[1.25rem] font-semibold text-[var(--paper)]">
                  Trivial shortcuts already beat chance on the raw splits
                </h3>
              </div>
              {baselines && (
                <span className="text-[0.75rem] text-[var(--graphite)] tabular-nums">
                  manifest {baselines.manifest_sha256.slice(0, 12)} · seed {baselines.seed}
                </span>
              )}
            </div>

            {baselines ? (
              <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
                <div className="lg:col-span-7 table-wrapper" tabIndex={0} role="region" aria-label="Shortcut baseline results">
                  <table className="w-full text-left text-[0.8125rem] border-collapse">
                    <caption className="visually-hidden">
                      Test-split accuracy of metadata, image size, and mean RGB shortcut baselines with 95% bootstrap confidence intervals
                    </caption>
                    <thead className="border-b border-[var(--line)] text-[var(--graphite)]">
                      <tr>
                        <th scope="col" className="py-2 pr-4 font-medium">Domain</th>
                        <th scope="col" className="py-2 pr-4 font-medium text-right">Chance</th>
                        <th scope="col" className="py-2 pr-4 font-medium text-right">Metadata</th>
                        <th scope="col" className="py-2 pr-4 font-medium text-right">Image size</th>
                        <th scope="col" className="py-2 font-medium text-right">Mean RGB</th>
                      </tr>
                    </thead>
                    <tbody className="tabular-nums">
                      {Object.entries(baselines.domains).map(([domain, stats]) => (
                        <tr key={domain} className="border-b border-[var(--line)]/60">
                          <th scope="row" className="py-2.5 pr-4 font-medium text-[var(--paper)] capitalize">{domain}</th>
                          <td className="py-2.5 pr-4 text-right text-[var(--graphite)]">{(stats.chance_accuracy * 100).toFixed(1)}%</td>
                          <td className="py-2.5 pr-4 text-right">
                            <span className={stats.metadata_only.accuracy - stats.chance_accuracy > 0.2 ? "text-[var(--safelight)]" : ""}>
                              {(stats.metadata_only.accuracy * 100).toFixed(1)}%
                            </span>
                            <span className="block text-[0.6875rem] text-[var(--graphite)]">
                              {(stats.metadata_only.ci95[0] * 100).toFixed(0)}–{(stats.metadata_only.ci95[1] * 100).toFixed(0)}%
                            </span>
                          </td>
                          <td className="py-2.5 pr-4 text-right">
                            {(stats.image_size_only.accuracy * 100).toFixed(1)}%
                            <span className="block text-[0.6875rem] text-[var(--graphite)]">
                              {(stats.image_size_only.ci95[0] * 100).toFixed(0)}–{(stats.image_size_only.ci95[1] * 100).toFixed(0)}%
                            </span>
                          </td>
                          <td className="py-2.5 text-right">
                            <span className={stats.mean_rgb_only.accuracy - stats.chance_accuracy > 0.2 ? "text-[var(--safelight)]" : ""}>
                              {(stats.mean_rgb_only.accuracy * 100).toFixed(1)}%
                            </span>
                            <span className="block text-[0.6875rem] text-[var(--graphite)]">
                              {(stats.mean_rgb_only.ci95[0] * 100).toFixed(0)}–{(stats.mean_rgb_only.ci95[1] * 100).toFixed(0)}%
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <p className="mt-2 text-[0.75rem] text-[var(--graphite)]">
                    Computed by <code>scripts/shortcut_baselines.py</code>. Amber marks shortcuts more than 20 points above chance. On Crops, in-sample species correlation is 72.0% while held-out lab-session groups leave non-overlapping species.
                  </p>
                </div>

                <div className="lg:col-span-5 table-wrapper" tabIndex={0} role="region" aria-label="Dataset licence audit">
                  <table className="w-full text-left text-[0.75rem] border-collapse">
                    <caption className="visually-hidden">Verified upstream dataset licences and counts</caption>
                    <thead className="border-b border-[var(--line)] text-[var(--graphite)]">
                      <tr>
                        <th scope="col" className="py-2 pr-3 font-medium">Subset</th>
                        <th scope="col" className="py-2 pr-3 font-medium text-right">n</th>
                        <th scope="col" className="py-2 font-medium">Licence</th>
                      </tr>
                    </thead>
                    <tbody>
                      {LICENCES.map((row) => (
                        <tr key={row.domain} className="border-b border-[var(--line)]/60">
                          <th scope="row" className="py-2 pr-3 font-medium text-[var(--paper)]">{row.domain}</th>
                          <td className="py-2 pr-3 text-right tabular-nums text-[var(--graphite)]">{row.images}</td>
                          <td className={`py-2 ${row.licence.startsWith("UNVERIFIED") ? "text-[var(--safelight)]" : "text-[var(--graphite)]"}`}>
                            {row.licence}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {roadsLoco && (
                    <p className="mt-3 text-[0.75rem] text-[var(--graphite)]">
                      Roads leave-one-country-out majority accuracy drops to <span className="text-[var(--safelight)] tabular-nums">0.0%</span> on China_Drone, China_MotorBike, and United_States because those sources have zero Normal_Roads photos.
                    </p>
                  )}
                </div>
              </div>
            ) : (
              <p className="text-[0.8125rem] text-[var(--graphite)]">
                Loading <code>/metrics/shortcut_baselines.json</code>…
              </p>
            )}
          </div>

          {/* Transparent Status Ledger */}
          <div className="space-y-4">
            <div className="text-[0.75rem] text-[var(--graphite)]">04 · Honest roadmap status</div>
            <div className="grid grid-cols-1 md:grid-cols-2 border border-[var(--line)]">
              <div className="p-5 space-y-2.5 border-b md:border-b-0 md:border-r border-[var(--line)] bg-[var(--panel)]">
                <h3 className="text-[0.875rem] font-medium text-[var(--paper)]">Working today in this app</h3>
                <ul className="space-y-1.5 text-[0.8125rem] text-[var(--graphite)] list-disc pl-4">
                  <li>Real Web Worker inference: SigLIP-B/16, ViT-B/16, DETR-ResNet-50 (WebGPU with WASM fallback)</li>
                  <li>Canvas pixel telemetry, 24-bin luminance histogram, and progressive 4×4 occlusion sensitivity</li>
                  <li>Full-screen Loupe with zoom, masking brush, Space compare, and stress dials</li>
                  <li>Light Table grouping, synchronized Lineup, Evaluation Lab, and keyboard Review queue + CSV/JSON export</li>
                  <li>Leak-free <code>data/manifest.csv</code> (train=7,400 / val=1,542 / test=1,557), 39 passing Python tests</li>
                </ul>
              </div>
              <div className="p-5 space-y-2.5 bg-[var(--well)]">
                <h3 className="text-[0.875rem] font-medium text-[var(--safelight)]">Still pending (not claimed)</h3>
                <ul className="space-y-1.5 text-[0.8125rem] text-[var(--graphite)] list-disc pl-4">
                  <li>GPU training from <code>configs/*.json</code> to ship calibrated domain ONNX models (<code>web/public/models/</code> is empty)</li>
                  <li>Python-vs-browser probability parity check (&le; 0.01) once ONNX bundles exist</li>
                  <li>Field test sets (≥50 licensed or self-taken photos per domain, never trained on)</li>
                  <li>Resolving or replacing the 496 unverified fruit photos and Animals-10 per-image rights</li>
                  <li>Playwright E2E, axe accessibility checks, and 60 fps profiling in Chromium</li>
                </ul>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Band 5: Hosting & Adding an LLM Agent Safely */}
      <section id="hosting" className="border-b border-[var(--line)] bg-[var(--panel)]">
        <div className="mx-auto max-w-[1440px] px-5 py-14 md:px-8 space-y-8">
          <div className="space-y-2">
            <div className="text-[0.75rem] text-[var(--graphite)]">05 · Deployment &amp; agent hook</div>
            <h2
              className="display-heading font-semibold text-[var(--paper)]"
              style={{ fontSize: "clamp(1.6rem, 1.1rem + 1.8vw, 2.5rem)" }}
            >
              How to host Aperture (free, zero backend)
            </h2>
          </div>

          <div className="grid grid-cols-1 gap-6 md:grid-cols-3 text-[0.8125rem]">
            <div className="border border-[var(--line)] bg-[var(--well)] p-4 space-y-2">
              <h3 className="font-medium text-[var(--paper)]">Vercel (fastest)</h3>
              <p className="text-[var(--graphite)]">
                Import <code>chetx27/sic-project</code>, set <strong>Root Directory</strong> to <code>web</code>, keep Framework as Next.js, and deploy. CSP headers in <code>next.config.ts</code> apply automatically.
              </p>
              <pre className="overflow-x-auto border border-[var(--line)] bg-[var(--panel)] p-2.5 text-[0.75rem] text-[var(--paper)]">
                <code>{`Build: npm run build\nRoot:  web`}</code>
              </pre>
            </div>

            <div className="border border-[var(--line)] bg-[var(--well)] p-4 space-y-2">
              <h3 className="font-medium text-[var(--paper)]">Cloudflare Pages / Static</h3>
              <p className="text-[var(--graphite)]">
                Zero server routes remain, so you can export static files by adding <code>output: &apos;export&apos;</code> in <code>next.config.ts</code> and copying headers into <code>web/public/_headers</code>.
              </p>
              <pre className="overflow-x-auto border border-[var(--line)] bg-[var(--panel)] p-2.5 text-[0.75rem] text-[var(--paper)]">
                <code>{`cd web && npm ci\nnpm run build -> out/`}</code>
              </pre>
            </div>

            <div className="border border-[var(--line)] bg-[var(--well)] p-4 space-y-2">
              <h3 className="font-medium text-[var(--paper)]">Adding a real LLM agent later</h3>
              <p className="text-[var(--graphite)]">
                Never put API keys in browser code. Add one serverless endpoint (Vercel Function or Cloudflare Worker) that accepts the structured <code>PrintRecord</code> JSON evidence and calls your provider key server-side.
              </p>
              <pre className="overflow-x-auto border border-[var(--line)] bg-[var(--panel)] p-2.5 text-[0.75rem] text-[var(--paper)]">
                <code>{`POST /api/explain\n{ routing, domainOutput, vitOutput }`}</code>
              </pre>
            </div>
          </div>

          <p className="text-[0.75rem] text-[var(--graphite)]">
            Note: Model weights (~165–375 MB each) are fetched directly by each visitor&apos;s browser from Hugging Face CDN and cached locally — your host only serves the static web bundle (~297 KB gz initial JS).
          </p>
        </div>
      </section>

      {/* Footer */}
      <footer className="mx-auto max-w-[1440px] px-5 py-8 md:px-8 flex flex-wrap items-center justify-between gap-4 text-[0.75rem] text-[var(--graphite)]">
        <div>
          <span className="text-[var(--paper)] font-medium">Aperture</span> · Automated outputs for roads and crops are not professional inspections or diagnoses.
        </div>
        <div className="tabular-nums">
          GitHub: chetx27/sic-project · Local-first Web Worker inference
        </div>
      </footer>
    </>
  );
}
