"use client";

import dynamic from "next/dynamic";
import { useEffect, useState } from "react";
import { computePixelStats, type PixelStats } from "@/domain/pixelStats";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";
import { SiteShell } from "@/features/shell/SiteShell";
import { EvidenceGuidePanel } from "@/features/showcase/EvidenceGuidePanel";

const LineupPanel = dynamic(() => import("@/features/lineup/LineupPanel").then((m) => m.LineupPanel), {
  ssr: false,
});

export default function ComparePage() {
  const prints = useWorkbenchStore((s) => s.prints);
  const objectUrls = useWorkbenchStore((s) => s.objectUrls);
  const selectedIds = useWorkbenchStore((s) => s.selectedIds);
  const baselines = useWorkbenchStore((s) => s.shortcutBaselines);

  const activePrint = prints.find((p) => p.id === selectedIds[0]) ?? prints[0] ?? null;
  const activeUrl = activePrint ? (objectUrls[activePrint.id] ?? activePrint.sampleUrl ?? null) : null;
  const [pixels, setPixels] = useState<PixelStats | null>(null);

  useEffect(() => {
    if (!activeUrl) return;
    let alive = true;
    computePixelStats(activeUrl)
      .then((st) => {
        if (alive) setPixels(st);
      })
      .catch(() => {
        if (alive) setPixels(null);
      });
    return () => {
      alive = false;
    };
  }, [activeUrl]);

  return (
    <SiteShell>
      {() => (
        <div>
          <div className="mx-auto max-w-[1440px] px-5 pt-10 pb-8 md:px-10 space-y-6">
            <div className="space-y-1">
              <p className="text-[0.875rem] text-[var(--graphite)]">Synchronized comparison</p>
              <h1 className="text-[2.25rem] font-semibold tracking-tight text-[var(--paper)]">
                Model lineup: SigLIP vs ViT vs DETR
              </h1>
              <p className="editorial-prose text-[1rem] text-[var(--graphite)]">
                Drag or zoom any image column to pan all three together. Scores remain on their original scales and are never averaged.
              </p>
            </div>
            <div className="border border-[var(--line)] rounded-[2px] bg-[var(--panel)] min-h-[480px] overflow-hidden">
              <LineupPanel />
            </div>
          </div>

          <EvidenceGuidePanel print={activePrint} pixels={pixels} baselines={baselines} />
        </div>
      )}
    </SiteShell>
  );
}
