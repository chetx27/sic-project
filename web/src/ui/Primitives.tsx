"use client";

import type { ButtonHTMLAttributes, HTMLAttributes, ReactNode } from "react";

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "default" | "paper" | "pencil" | "ghost";
  size?: "sm" | "md";
}

export function Button({
  variant = "default",
  size = "md",
  className = "",
  ...rest
}: ButtonProps) {
  const base =
    "inline-flex items-center justify-center gap-1.5 rounded-[2px] border text-[13px] transition-colors disabled:opacity-40 whitespace-nowrap select-none";
  const sz = size === "sm" ? "h-7 px-2.5 text-[12px]" : "h-8 px-3 min-h-[32px]";
  const v =
    variant === "paper"
      ? "border-[var(--paper)] bg-[var(--paper)] text-[var(--well)] font-medium hover:opacity-90"
      : variant === "pencil"
      ? "border-[var(--pencil)] bg-transparent text-[var(--pencil)] hover:bg-[var(--pencil)] hover:text-[var(--paper)]"
      : variant === "ghost"
      ? "border-transparent bg-transparent text-[var(--graphite)] hover:text-[var(--paper)] hover:bg-[var(--well)]"
      : "border-[var(--line)] bg-[var(--panel)] text-[var(--paper)] hover:border-[var(--paper)]/50";
  return <button className={`${base} ${sz} ${v} ${className}`} {...rest} />;
}

export function Panel({
  className = "",
  ...rest
}: HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={`rounded-[2px] border border-[var(--line)] bg-[var(--panel)] ${className}`}
      {...rest}
    />
  );
}

export function StateMark({
  state,
}: {
  state: "accepted" | "unsure" | "outside_domain" | "failed" | "idle" | "queued" | "running";
}) {
  if (state === "accepted") {
    return (
      <span className="inline-flex items-center gap-2 text-[0.875rem] font-medium text-[var(--paper)]">
        <span className="h-2.5 w-2.5 border border-[var(--paper)] bg-[var(--paper)]" aria-hidden="true" />
        Accepted
      </span>
    );
  }
  if (state === "unsure") {
    return (
      <span className="inline-flex items-center gap-2 text-[0.875rem] font-medium text-[var(--safelight)]">
        <span className="h-2.5 w-2.5 rotate-45 border-2 border-[var(--safelight)]" aria-hidden="true" />
        Unsure
      </span>
    );
  }
  if (state === "outside_domain") {
    return (
      <span className="inline-flex items-center gap-2 text-[0.875rem] font-medium text-[var(--safelight)]">
        <span className="h-2.5 w-2.5 border-2 border-dashed border-[var(--safelight)]" aria-hidden="true" />
        Outside trained domains
      </span>
    );
  }
  if (state === "failed") {
    return (
      <span className="inline-flex items-center gap-2 text-[0.875rem] font-medium text-[var(--pencil)]">
        <span className="h-2.5 w-2.5 bg-[var(--pencil)]" aria-hidden="true" />
        Failed
      </span>
    );
  }
  if (state === "running") {
    return (
      <span className="inline-flex items-center gap-2 text-[0.875rem] text-[var(--paper)]">
        <span className="h-2.5 w-2.5 border-2 border-[var(--pencil)]" aria-hidden="true" />
        Running inference…
      </span>
    );
  }
  if (state === "queued") {
    return (
      <span className="inline-flex items-center gap-2 text-[0.875rem] text-[var(--graphite)]">
        Queued
      </span>
    );
  }
  return <span className="text-[0.875rem] text-[var(--graphite)]">Ready to inspect</span>;
}

export function KeyHint({ children }: { children: ReactNode }) {
  return (
    <kbd className="inline-flex h-5 min-w-[20px] items-center justify-center rounded-[2px] border border-[var(--line)] bg-[var(--well)] px-1 text-[11px] text-[var(--graphite)]">
      {children}
    </kbd>
  );
}
