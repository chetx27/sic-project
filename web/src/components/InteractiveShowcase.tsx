"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { ArrowRight, Bot, Cpu, Layers, ScanEye } from "lucide-react";
import { computeSaliencyHeatmap } from "@/lib/saliency";

type TabKey = "inspector" | "pipeline" | "agent";

const SCENES = [
  {
    key: "roads",
    label: "Road defect",
    src: "/samples/roads_pothole.jpg",
    verdict: "Pothole cavity",
    meta: "SigLIP-B/16 · Severity: High (P1)",
    bars: [
      { label: "Potholes", pct: 94 },
      { label: "Cracks", pct: 4 },
      { label: "Normal road", pct: 2 },
    ],
  },
  {
    key: "fruits",
    label: "Produce",
    src: "/samples/fruits_apple.jpg",
    verdict: "Orchard fruit",
    meta: "ViT-1K + SigLIP consensus",
    bars: [
      { label: "Apple", pct: 91 },
      { label: "Pear", pct: 5 },
      { label: "Peach", pct: 3 },
    ],
  },
  {
    key: "crops",
    label: "Plant leaf",
    src: "/samples/crops_diseased.jpg",
    verdict: "Foliar blight",
    meta: "SigLIP-B/16 · Review in 24–72h",
    bars: [
      { label: "Early blight", pct: 86 },
      { label: "Late blight", pct: 10 },
      { label: "Healthy leaf", pct: 4 },
    ],
  },
  {
    key: "animals",
    label: "Wildlife",
    src: "/samples/animals_dog.jpg",
    verdict: "Domestic dog",
    meta: "ViT-1K + SigLIP consensus",
    bars: [
      { label: "Dog", pct: 97 },
      { label: "Wolf", pct: 2 },
      { label: "Fox", pct: 1 },
    ],
  },
] as const;

const STAGES = [
  {
    id: "siglip",
    name: "SigLIP-B/16",
    role: "Zero-shot Router",
    detail: "Google's sigmoid-loss vision-language model (16×16 patches — 4× finer spatial grid than CLIP-B/32). Routes domains and scores 90+ morphology-aware fruit, crop, wildlife, and road prompts.",
    metric: "16px patches",
  },
  {
    id: "vit",
    name: "ViT-B/16-1K",
    role: "Fine-Grained Classifier",
    detail: "Recognizes 1,000 exact real-world ImageNet classes directly — separating strawberries, raspberries, dog breeds, vehicles, dishes, and everyday objects with zero bucket forcing.",
    metric: "1,000 classes",
  },
  {
    id: "detr",
    name: "DETR-ResNet-50",
    role: "Object Detector",
    detail: "End-to-end transformer detector that draws bounding boxes around individual items inside complex scenes and boosts spatial attention mapping.",
    metric: "Multi-box",
  },
  {
    id: "agent",
    name: "Interactive Agent",
    role: "Reasoning & Actions",
    detail: "Synthesizes consensus predictions, storage/repair/treatment guidance, follow-up Q&A, and Markdown/PDF reports. Optionally upgrades to Gemini Vision when you add a key.",
    metric: "Offline + Live",
  },
] as const;

const AGENT_DEMOS = [
  {
    q: "How should I store fresh strawberries?",
    a: "Keep strawberries unwashed in a breathable container lined with a dry paper towel at 0–2 °C. Wash right before eating to avoid moisture rot — typical shelf life is 3–5 days chilled. (~32 kcal, 59 mg vitamin C per 100 g.)",
  },
  {
    q: "Is a deep pothole urgent to repair?",
    a: "Yes — P1 priority. Deep asphalt cavities risk tire damage and let water undercut the base layer. Recommended fix: saw-cut loose edges, tack coat, fill with hot-mix asphalt, and compact flush with the lane.",
  },
  {
    q: "Organic fix for early leaf blight?",
    a: "Prune lower spotted leaves with sanitized shears, stop overhead watering, and improve airflow around the canopy. Once confirmed for your plant species, apply cold-pressed neem oil or a labeled copper fungicide in the early morning.",
  },
  {
    q: "Why did you replace GPT-2 captions?",
    a: "Small GPT-2 captioners hallucinate generic objects (like calling a strawberry an orange). Aperture now relies on consensus from SigLIP-B/16, ViT-1K, and DETR — and supports live multimodal Gemini Vision in Settings.",
  },
] as const;

export function InteractiveShowcase() {
  const [tab, setTab] = useState<TabKey>("inspector");
  const [sceneIdx, setSceneIdx] = useState(0);
  const [splitPct, setSplitPct] = useState(50);
  const [dragging, setDragging] = useState(false);
  const [heatmaps, setHeatmaps] = useState<Record<string, string>>({});
  const [stageIdx, setStageIdx] = useState(0);
  const [demoIdx, setDemoIdx] = useState(0);
  const wipeRef = useRef<HTMLDivElement>(null);

  const scene = SCENES[sceneIdx];
  const activeHeat = heatmaps[scene.key];

  // Compute real client-side attention map for the interactive playground frame
  useEffect(() => {
    if (heatmaps[scene.key]) return;
    let alive = true;
    computeSaliencyHeatmap(scene.src)
      .then((url) => {
        if (alive && url) {
          setHeatmaps((prev) => ({ ...prev, [scene.key]: url }));
        }
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [scene.key, scene.src, heatmaps]);

  const moveCurtain = (clientX: number) => {
    const r = wipeRef.current?.getBoundingClientRect();
    if (!r || r.width === 0) return;
    setSplitPct(Math.max(4, Math.min(96, ((clientX - r.left) / r.width) * 100)));
  };

  return (
    <section aria-label="Interactive showcase" className="rounded-2xl border border-[var(--line)] bg-[var(--surface)] overflow-hidden">
      {/* Clean Tab Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--line)] px-4 sm:px-6">
        <div className="flex items-center gap-6" role="tablist" aria-label="Interactive modes">
          {(
            [
              { id: "inspector", label: "Live Inspector", icon: ScanEye },
              { id: "pipeline", label: "Model Stack", icon: Layers },
              { id: "agent", label: "Agent Sandbox", icon: Bot },
            ] as const
          ).map(({ id, label, icon: Icon }) => {
            const active = tab === id;
            return (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setTab(id)}
                className={`relative flex items-center gap-2 py-3.5 text-xs sm:text-[13px] transition-colors ${
                  active ? "text-[var(--ink)] font-medium" : "text-[var(--muted)] hover:text-[var(--ink)]"
                }`}
              >
                <Icon className={`h-3.5 w-3.5 ${active ? "text-[var(--signal)]" : ""}`} aria-hidden="true" />
                {label}
                {active && (
                  <motion.span
                    layoutId="showcaseTabUnderline"
                    className="absolute inset-x-0 bottom-0 h-[2px] bg-[var(--signal)] shadow-[0_0_8px_rgba(52,211,153,0.6)]"
                  />
                )}
              </button>
            );
          })}
        </div>

        <Link
          href={`/studio?sample=${scene.key}`}
          className="hidden sm:inline-flex items-center gap-1.5 text-xs font-medium text-[var(--signal)] hover:underline py-2"
        >
          Open in Analyzer <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
        </Link>
      </div>

      {/* Tab Body */}
      <div className="p-4 sm:p-6 min-h-[340px]">
        <AnimatePresence mode="wait">
          {tab === "inspector" && (
            <motion.div
              key="inspector"
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.2 }}
              className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center"
            >
              {/* Tactile Interactive Curtain Canvas */}
              <div className="lg:col-span-7">
                <div className="relative overflow-hidden rounded-xl border border-[var(--line)] bg-[#060808] p-3 flex justify-center">
                  <div
                    ref={wipeRef}
                    onPointerDown={(e) => {
                      setDragging(true);
                      e.currentTarget.setPointerCapture(e.pointerId);
                      moveCurtain(e.clientX);
                    }}
                    onPointerMove={(e) => {
                      if (dragging) moveCurtain(e.clientX);
                    }}
                    onPointerUp={() => setDragging(false)}
                    onPointerCancel={() => setDragging(false)}
                    className="relative inline-block cursor-ew-resize select-none overflow-hidden rounded-lg"
                  >
                    <img
                      src={scene.src}
                      alt={scene.label}
                      draggable={false}
                      className="block max-h-[290px] w-auto max-w-full"
                    />
                    {activeHeat && (
                      <div
                        className="pointer-events-none absolute inset-0 overflow-hidden"
                        style={{ clipPath: `inset(0 0 0 ${splitPct}%)` }}
                      >
                        <img
                          src={activeHeat}
                          alt="Attention map preview"
                          draggable={false}
                          className="h-full w-full"
                        />
                      </div>
                    )}
                    <div
                      className="pointer-events-none absolute inset-y-0 w-[1.5px] bg-emerald-400 shadow-[0_0_12px_rgba(52,211,153,0.9)]"
                      style={{ left: `${splitPct}%` }}
                    >
                      <span className="absolute top-1/2 left-1/2 flex h-7 w-7 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-emerald-300 bg-black/85 text-[10px] text-emerald-300">
                        ⇆
                      </span>
                    </div>
                  </div>
                </div>
                <p className="mt-2 text-center text-[11px] text-[var(--muted)]">
                  Drag across the frame to compare original pixels against spatial attention
                </p>
              </div>

              {/* Right Interactive Scene Selector & Readout */}
              <div className="lg:col-span-5 space-y-5">
                <div className="flex flex-wrap gap-1.5">
                  {SCENES.map((s, idx) => (
                    <button
                      key={s.key}
                      type="button"
                      onClick={() => setSceneIdx(idx)}
                      className={`rounded-lg border px-2.5 py-1 text-xs transition-colors ${
                        idx === sceneIdx
                          ? "border-emerald-500/60 bg-emerald-500/15 text-[var(--signal)] font-medium"
                          : "border-[var(--line)] text-[var(--muted)] hover:text-[var(--ink)]"
                      }`}
                    >
                      {s.label}
                    </button>
                  ))}
                </div>

                <div className="border-t border-[var(--line)] pt-4 space-y-3">
                  <div>
                    <div className="text-[11px] font-mono text-[var(--signal)]">{scene.meta}</div>
                    <div className="mt-1 text-xl font-semibold tracking-tight">{scene.verdict}</div>
                  </div>
                  <div className="space-y-2">
                    {scene.bars.map((b, i) => (
                      <div key={b.label} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span className={i === 0 ? "text-[var(--ink)] font-medium" : "text-[var(--muted)]"}>
                            {b.label}
                          </span>
                          <span className="font-mono tabular-nums text-[var(--muted)]">{b.pct}%</span>
                        </div>
                        <div className="h-1 w-full rounded-full bg-[var(--subtle)] overflow-hidden">
                          <motion.div
                            key={`${scene.key}-${b.label}`}
                            initial={{ width: 0 }}
                            animate={{ width: `${b.pct}%` }}
                            transition={{ duration: 0.45 }}
                            className="h-full rounded-full bg-[var(--bar)]"
                            style={{ opacity: i === 0 ? 1 : 0.35 }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <Link
                  href={`/studio?sample=${scene.key}`}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--primary)] px-4 py-2 text-xs font-semibold text-[var(--primary-ink)] hover:brightness-110 transition"
                >
                  Run real scan on this photo <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                </Link>
              </div>
            </motion.div>
          )}

          {tab === "pipeline" && (
            <motion.div
              key="pipeline"
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.2 }}
              className="space-y-6"
            >
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                {STAGES.map((st, idx) => {
                  const active = idx === stageIdx;
                  return (
                    <button
                      key={st.id}
                      type="button"
                      onClick={() => setStageIdx(idx)}
                      className={`text-left rounded-xl border p-4 transition-all ${
                        active
                          ? "border-emerald-500/60 bg-emerald-500/10"
                          : "border-[var(--line)] bg-[var(--bg)]/60 hover:border-emerald-500/35"
                      }`}
                    >
                      <div className="flex items-center justify-between text-[11px] font-mono text-[var(--signal)]">
                        <span>0{idx + 1}</span>
                        <span>{st.metric}</span>
                      </div>
                      <div className="mt-2 text-sm font-semibold text-[var(--ink)]">{st.name}</div>
                      <div className="text-xs text-[var(--muted)]">{st.role}</div>
                    </button>
                  );
                })}
              </div>

              <div className="rounded-xl border border-[var(--line)] bg-[var(--bg)]/70 p-5 flex items-start gap-3">
                <Cpu className="h-5 w-5 text-[var(--signal)] shrink-0 mt-0.5" aria-hidden="true" />
                <div className="space-y-1">
                  <div className="text-sm font-semibold text-[var(--ink)]">
                    {STAGES[stageIdx].name} — {STAGES[stageIdx].role}
                  </div>
                  <p className="text-xs leading-relaxed text-[var(--muted)] max-w-3xl">
                    {STAGES[stageIdx].detail}
                  </p>
                </div>
              </div>
            </motion.div>
          )}

          {tab === "agent" && (
            <motion.div
              key="agent"
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.2 }}
              className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start"
            >
              <div className="lg:col-span-5 space-y-2">
                <div className="text-xs text-[var(--muted)] mb-2">Click a question to preview the Agent</div>
                {AGENT_DEMOS.map((d, idx) => (
                  <button
                    key={d.q}
                    type="button"
                    onClick={() => setDemoIdx(idx)}
                    className={`w-full text-left rounded-xl border px-3.5 py-2.5 text-xs transition-colors ${
                      idx === demoIdx
                        ? "border-emerald-500/55 bg-emerald-500/10 text-[var(--ink)] font-medium"
                        : "border-[var(--line)] bg-[var(--bg)]/50 text-[var(--muted)] hover:text-[var(--ink)]"
                    }`}
                  >
                    {d.q}
                  </button>
                ))}
              </div>
              <div className="lg:col-span-7 rounded-xl border border-[var(--line)] bg-[var(--bg)]/70 p-5 space-y-4">
                <div className="flex items-center gap-2 text-xs text-[var(--signal)] font-medium">
                  <Bot className="h-4 w-4" aria-hidden="true" />
                  Aperture Agent
                </div>
                <div className="rounded-lg bg-emerald-500/12 border border-emerald-500/25 px-3.5 py-2 text-xs text-[var(--ink)]">
                  {AGENT_DEMOS[demoIdx].q}
                </div>
                <p className="text-xs sm:text-[13px] leading-relaxed text-[var(--ink)]/90">
                  {AGENT_DEMOS[demoIdx].a}
                </p>
                <div className="pt-2 border-t border-[var(--line)] flex items-center justify-between text-[11px] text-[var(--muted)]">
                  <span>Offline guidance + optional Gemini Vision</span>
                  <Link href="/settings" className="text-[var(--signal)] hover:underline">
                    Configure API key
                  </Link>
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </section>
  );
}
