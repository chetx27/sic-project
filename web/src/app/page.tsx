"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { Upload } from "lucide-react";
import { DEFAULT_DOMAINS, MEASURED_DATASET_STATS } from "@/lib/constants";

export default function HomePage() {
  const router = useRouter();
  const fileRef = useRef<HTMLInputElement>(null);
  const [dragActive, setDragActive] = useState(false);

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
    <div className="mx-auto max-w-4xl px-4 py-12 sm:px-6 space-y-10">
      <section className="space-y-3">
        <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">
          Visual inspection workbench
        </h1>
        <p className="text-sm leading-relaxed text-[var(--muted)] max-w-2xl">
          Inspect images with browser-local vision models. Core domains are roads, crops, fruits,
          and animals. Images outside these domains are flagged rather than assigned an answer.
        </p>
        <p className="text-xs text-[var(--safelight)]">
          No trained or calibrated domain classifiers are committed yet. Current browser runs use
          pretrained zero-shot SigLIP similarity scores and ImageNet-1K ViT softmax scores separately.
        </p>
      </section>

      <div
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
        aria-label="Drop or select an image to inspect"
        className={`flex min-h-[200px] cursor-pointer flex-col items-center justify-center rounded-[2px] border border-dashed px-6 py-10 text-center ${
          dragActive
            ? "border-[var(--ink)] bg-[var(--well)]"
            : "border-[var(--line)] bg-[var(--surface)] hover:border-[var(--ink)]/50"
        }`}
      >
        <input
          ref={fileRef}
          type="file"
          accept="image/*"
          onChange={(e) => launchFile(e.target.files?.[0])}
          className="hidden"
        />
        <Upload className="h-5 w-5 text-[var(--muted)]" aria-hidden="true" />
        <p className="mt-3 text-sm font-medium">Drop an image, select a file, or paste</p>
        <p className="mt-1 text-xs text-[var(--muted)]">
          Images are processed locally in this browser.
        </p>
      </div>

      <section className="space-y-3 border-t border-[var(--line)] pt-6">
        <div className="flex items-center justify-between text-xs text-[var(--muted)]">
          <span>Sample photographs from dataset/raw ({MEASURED_DATASET_STATS.totalRawImages.toLocaleString()} images, 19 classes)</span>
          <Link href="/analytics" className="underline hover:text-[var(--ink)]">
            View dataset audit
          </Link>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          {DEFAULT_DOMAINS.map((domain) => (
            <Link
              key={domain.key}
              href={`/studio?sample=${domain.key}`}
              className="block rounded-[2px] border border-[var(--line)] bg-[var(--surface)] overflow-hidden hover:border-[var(--ink)]/60"
            >
              {domain.sampleUrl && (
                <img
                  src={domain.sampleUrl}
                  alt={`${domain.label} sample`}
                  className="aspect-[4/3] w-full object-cover bg-[var(--well)]"
                />
              )}
              <div className="flex items-center justify-between px-2.5 py-2 text-xs">
                <span>{domain.label}</span>
                <span className="text-[var(--muted)] tabular-nums">{domain.classes.length}</span>
              </div>
            </Link>
          ))}
        </div>
      </section>
    </div>
  );
}
