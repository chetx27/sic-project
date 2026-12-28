"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import { ArrowRight, Camera, Upload } from "lucide-react";
import { InteractiveShowcase } from "@/components/InteractiveShowcase";
import { loadHistory } from "@/lib/storage";
import type { ScanRecord } from "@/lib/types";

const COVERAGE_TAGS = [
  "Strawberries & 30+ Fruits",
  "38+ Wildlife & Pets",
  "Crop Blight & Leaf Health",
  "Potholes & Road Damage",
  "Food & Drinks",
  "Vehicles",
  "Electronics",
  "Architecture",
  "Everyday Objects",
];

export default function HomePage() {
  const router = useRouter();
  const fileRef = useRef<HTMLInputElement>(null);
  const [dragActive, setDragActive] = useState(false);
  const [recent, setRecent] = useState<ScanRecord[]>([]);

  useEffect(() => {
    setRecent(loadHistory().slice(0, 4));
  }, []);

  const launchFile = (file: File | undefined) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        sessionStorage.setItem(
          "aperture_pending_image",
          JSON.stringify({ src: reader.result, name: file.name })
        );
        router.push("/studio?pending=1");
      }
    };
    reader.readAsDataURL(file);
  };

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const f = item.getAsFile();
          if (f) launchFile(f);
          break;
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  });

  return (
    <div className="hero-glow">
      <div className="mx-auto max-w-5xl px-4 py-12 sm:px-6 sm:py-16 space-y-12">
        {/* Hero */}
        <section>
          <motion.div
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.35 }}
            className="max-w-2xl"
          >
            <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-emerald-500/25 bg-emerald-500/10 px-3 py-1 text-[11px] font-medium text-[var(--signal)]">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" aria-hidden="true" />
              SigLIP-B/16 · ViT-1K · DETR · Interactive Agent
            </div>
            <h1 className="text-3xl font-semibold tracking-tight sm:text-5xl leading-[1.08]">
              Identify, inspect, and ask anything you see.
            </h1>
            <p className="mt-4 text-[15px] leading-relaxed text-[var(--muted)] max-w-xl">
              High-precision visual recognition powered by Google SigLIP, a 1,000-class Vision Transformer,
              object detection, and an interactive agent right beside every scan.
            </p>
            <div className="mt-6 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                className="inline-flex items-center gap-2 rounded-xl bg-[var(--primary)] px-4 py-2.5 text-sm font-semibold text-[var(--primary-ink)] shadow-lg shadow-emerald-500/15 hover:brightness-110 transition"
              >
                <Upload className="h-4 w-4" aria-hidden="true" />
                Analyze an image
              </button>
              <Link
                href="/studio?camera=1"
                className="inline-flex items-center gap-2 rounded-xl border border-[var(--line)] bg-[var(--surface)] px-4 py-2.5 text-sm font-medium hover:border-emerald-500/40 transition"
              >
                <Camera className="h-4 w-4 text-[var(--signal)]" aria-hidden="true" />
                Live camera
              </Link>
              <Link
                href="/arena"
                className="inline-flex items-center gap-1.5 px-2 py-2 text-sm text-[var(--muted)] hover:text-[var(--ink)] transition"
              >
                Compare models <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </Link>
            </div>
          </motion.div>

          {/* Direct Interactive Dropzone */}
          <motion.div
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4, delay: 0.05 }}
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              launchFile(e.dataTransfer.files?.[0]);
            }}
            onClick={() => fileRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                fileRef.current?.click();
              }
            }}
            aria-label="Drop or select an image to analyze"
            className={`relative mt-9 flex min-h-[168px] cursor-pointer flex-col items-center justify-center overflow-hidden rounded-2xl border border-dashed px-6 py-8 text-center transition-all ${
              dragActive
                ? "border-emerald-400 bg-emerald-500/10 shadow-[0_0_40px_rgba(16,185,129,0.16)]"
                : "border-[var(--line)] bg-[var(--surface)] hover:border-emerald-500/45"
            }`}
          >
            {dragActive && <div className="scan-beam" />}
            <input
              ref={fileRef}
              type="file"
              accept="image/*"
              onChange={(e) => launchFile(e.target.files?.[0])}
              className="hidden"
            />
            <span className="flex h-10 w-10 items-center justify-center rounded-xl border border-emerald-500/30 bg-emerald-500/10 text-[var(--signal)]">
              <Upload className="h-4 w-4" aria-hidden="true" />
            </span>
            <p className="mt-3 text-sm font-medium text-[var(--ink)]">
              Drop an image, click to browse, or press Cmd/Ctrl+V to paste
            </p>
            <p className="mt-1 text-xs text-[var(--muted)]">
              Processed locally with live emerald scan sweep · optional Gemini Vision in Settings
            </p>
          </motion.div>
        </section>

        {/* High-End Interactive Playground (replaces old static sample row) */}
        <InteractiveShowcase />

        {/* Broad Coverage Bar */}
        <section className="flex flex-wrap items-center gap-2 border-t border-[var(--line)] pt-8">
          <span className="text-xs font-medium text-[var(--muted)] mr-2">Covers:</span>
          {COVERAGE_TAGS.map((tag) => (
            <Link
              key={tag}
              href="/studio"
              className="rounded-full border border-[var(--line)] bg-[var(--surface)] px-3 py-1 text-[11px] text-[var(--muted)] hover:border-emerald-500/45 hover:text-[var(--ink)] transition-colors"
            >
              {tag}
            </Link>
          ))}
        </section>

        {recent.length > 0 && (
          <section className="border-t border-[var(--line)] pt-8">
            <div className="mb-3 flex items-center justify-between text-xs">
              <h2 className="font-medium text-[var(--ink)]">Recent scans</h2>
              <Link href="/history" className="text-[var(--signal)] hover:underline">
                Open archive
              </Link>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              {recent.map((r) => (
                <Link
                  key={r.id}
                  href="/history"
                  className="group flex items-center gap-3 rounded-xl border border-[var(--line)] bg-[var(--surface)] p-2 hover:border-emerald-500/45 transition-colors"
                >
                  <img
                    src={r.thumbnailDataUrl}
                    alt={r.fileName}
                    className="h-11 w-11 rounded-lg object-cover bg-[var(--subtle)] shrink-0"
                  />
                  <div className="min-w-0">
                    <div className="truncate text-xs font-medium text-[var(--ink)]">
                      {r.primaryResult.label.replaceAll("_", " ")}
                    </div>
                    <div className="font-mono text-[11px] tabular-nums text-[var(--signal)]">
                      {(r.primaryResult.confidence * 100).toFixed(0)}%
                    </div>
                  </div>
                </Link>
              ))}
            </div>
          </section>
        )}
      </div>
    </div>
  );
}
