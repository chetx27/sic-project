"use client";

import dynamic from "next/dynamic";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";
import { SiteShell } from "@/features/shell/SiteShell";
import { ProjectMonograph } from "@/features/showcase/ProjectMonograph";

const EvaluationLab = dynamic(() => import("@/features/eval/EvaluationLab").then((m) => m.EvaluationLab), {
  ssr: false,
});

export default function AuditPage() {
  const baselines = useWorkbenchStore((s) => s.shortcutBaselines);

  return (
    <SiteShell>
      {() => (
        <div>
          <section className="border-b border-[var(--line)] bg-[var(--panel)]">
            <div className="mx-auto max-w-[1440px] px-5 py-10 md:px-10 space-y-6">
              <div className="space-y-1">
                <p className="text-[0.875rem] text-[var(--graphite)]">Measured metrics &amp; bias</p>
                <h1 className="text-[2.25rem] font-semibold tracking-tight text-[var(--paper)]">
                  Evaluation lab, dataset audit &amp; hosting
                </h1>
                <p className="editorial-prose text-[1rem] text-[var(--graphite)]">
                  Inspect real shortcut baselines measured on 10,499 images, import evaluated model JSON artifacts, and see how to deploy Aperture for free.
                </p>
              </div>
              <div className="border border-[var(--line)] rounded-[2px] bg-[var(--surround)] overflow-hidden">
                <EvaluationLab />
              </div>
            </div>
          </section>
          <ProjectMonograph baselines={baselines} />
        </div>
      )}
    </SiteShell>
  );
}
