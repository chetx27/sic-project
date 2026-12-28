"use client";

import { useState } from "react";
import { ArrowUp, Bot, Check, ChevronDown, Download, Loader2 } from "lucide-react";
import { askAgentLLM, formatReportMarkdown } from "@/lib/agentEngine";
import { exportTextDownload } from "@/lib/storage";
import type {
  AgentReport,
  AgentTraceStep,
  AppSettings,
  ChatMessage,
  DetectedObject,
  InferenceEngineResult,
  RoutingResult,
} from "@/lib/types";

interface AgentCopilotDrawerProps {
  fileName: string;
  routing: RoutingResult;
  primary: InferenceEngineResult;
  detections?: DetectedObject[];
  caption?: string;
  trace: AgentTraceStep[];
  report: AgentReport;
  settings: AppSettings;
}

const SEVERITY_DOT: Record<string, string> = {
  High: "bg-rose-400",
  Critical: "bg-red-500",
  Moderate: "bg-amber-400",
  Healthy: "bg-emerald-400",
  Low: "bg-sky-400",
  Info: "bg-emerald-400",
};

export function AgentCopilotDrawer({
  fileName,
  routing,
  primary,
  detections,
  caption,
  trace,
  report,
  settings,
}: AgentCopilotDrawerProps) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);

  const handleAsk = async (text: string) => {
    const q = text.trim();
    if (!q || busy) return;
    setDraft("");
    setMessages((prev) => [
      ...prev,
      {
        id: `u-${Date.now()}`,
        role: "user",
        content: q,
        timestamp: new Date().toLocaleTimeString(),
      },
    ]);
    setBusy(true);
    try {
      const { reply } = await askAgentLLM(
        q,
        { routing, primary, detections, caption },
        report,
        settings
      );
      setMessages((prev) => [
        ...prev,
        {
          id: `a-${Date.now() + 1}`,
          role: "assistant",
          content: reply,
          timestamp: new Date().toLocaleTimeString(),
        },
      ]);
    } finally {
      setBusy(false);
    }
  };

  const quickPrompts = Array.from(
    new Set([...report.followUpSuggestions, "Summarize my archive"])
  ).slice(0, 3);

  return (
    <div className="rounded-2xl border border-[var(--line)] bg-[var(--surface)] overflow-hidden">
      {/* Agent Header */}
      <div className="flex items-center justify-between border-b border-[var(--line)] px-4 py-3">
        <div className="flex items-center gap-2">
          <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-emerald-500/15 text-[var(--signal)] border border-emerald-500/30">
            <Bot className="h-4 w-4" aria-hidden="true" />
          </span>
          <div>
            <div className="text-xs font-semibold text-[var(--ink)]">{report.agentName}</div>
            <div className="flex items-center gap-1.5 text-[10px] text-[var(--muted)]">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  SEVERITY_DOT[report.severity ?? "Info"] ?? "bg-emerald-400"
                }`}
                aria-hidden="true"
              />
              {settings.llmProvider !== "local" && settings.llmApiKey
                ? `Live (${settings.llmProvider})`
                : "Interactive Agent"}
            </div>
          </div>
        </div>
        <div className="flex items-center gap-2 text-[11px] text-[var(--muted)] no-print">
          <button
            type="button"
            onClick={() =>
              exportTextDownload(
                `aperture-report-${routing.category}.md`,
                formatReportMarkdown(fileName, routing, primary, report)
              )
            }
            className="inline-flex items-center gap-1 hover:text-[var(--signal)] transition-colors"
            aria-label="Export Markdown report"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            MD
          </button>
          <button
            type="button"
            onClick={() => window.print()}
            className="hover:text-[var(--signal)] transition-colors"
          >
            PDF
          </button>
        </div>
      </div>

      <div className="p-4 space-y-4">
        {/* Agent Summary & Recommendations */}
        <div className="space-y-2.5 text-xs leading-relaxed">
          <p className="text-[var(--ink)]/95">{report.summary}</p>
          <ul className="space-y-1.5 text-[var(--muted)] list-disc pl-4">
            {report.recommendations.map((rec, i) => (
              <li key={i}>{rec}</li>
            ))}
          </ul>
          <dl className="grid grid-cols-2 gap-2 pt-1">
            {Object.entries(report.structuredFields).map(([k, v]) => (
              <div
                key={k}
                className="rounded-lg border border-[var(--line)] bg-[var(--bg)]/60 px-2.5 py-1.5"
              >
                <dt className="text-[10px] text-[var(--muted)]">{k}</dt>
                <dd className="text-[11px] font-medium text-[var(--ink)] truncate">{v}</dd>
              </div>
            ))}
          </dl>
        </div>

        {/* Always-Visible Interactive Agent Chat */}
        <div className="border-t border-[var(--line)] pt-3.5 space-y-2.5 no-print">
          <div className="flex flex-wrap gap-1.5">
            {quickPrompts.map((prompt) => (
              <button
                key={prompt}
                type="button"
                onClick={() => handleAsk(prompt)}
                className="rounded-full border border-[var(--line)] bg-[var(--bg)]/60 px-2.5 py-1 text-[11px] text-[var(--muted)] hover:border-emerald-500/50 hover:text-[var(--signal)] transition-colors"
              >
                {prompt}
              </button>
            ))}
          </div>

          {messages.length > 0 && (
            <div className="max-h-48 space-y-2 overflow-y-auto pr-1">
              {messages.map((m) => (
                <div
                  key={m.id}
                  className={`rounded-xl px-3 py-2 text-xs leading-relaxed whitespace-pre-wrap ${
                    m.role === "user"
                      ? "ml-6 bg-emerald-500/15 border border-emerald-500/30 text-[var(--ink)]"
                      : "mr-4 bg-[var(--subtle)] border border-[var(--line)] text-[var(--ink)]/90"
                  }`}
                >
                  {m.content}
                </div>
              ))}
              {busy && (
                <div className="mr-4 inline-flex items-center gap-2 rounded-xl border border-[var(--line)] bg-[var(--subtle)] px-3 py-2 text-xs text-[var(--muted)]">
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--signal)]" aria-hidden="true" />
                  Thinking...
                </div>
              )}
            </div>
          )}

          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleAsk(draft);
            }}
            className="flex items-center gap-2 rounded-xl border border-[var(--line)] bg-[var(--bg)] px-3 py-1.5 focus-within:border-emerald-500/60 transition-colors"
          >
            <label htmlFor="followup-input" className="visually-hidden">
              Ask the agent
            </label>
            <input
              id="followup-input"
              type="text"
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              placeholder="Ask the agent anything about this image..."
              className="flex-1 bg-transparent text-xs text-[var(--ink)] placeholder:text-[var(--muted)] focus:outline-none"
            />
            <button
              type="submit"
              disabled={busy || !draft.trim()}
              aria-label="Send message"
              className="inline-flex h-7 w-7 items-center justify-center rounded-lg bg-[var(--primary)] text-[var(--primary-ink)] disabled:opacity-30 hover:brightness-110 transition"
            >
              {busy ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
              ) : (
                <ArrowUp className="h-3.5 w-3.5" aria-hidden="true" />
              )}
            </button>
          </form>
        </div>

        {/* Collapsible Agent Step Trace */}
        <details className="group border-t border-[var(--line)] pt-3">
          <summary className="flex cursor-pointer items-center justify-between text-[11px] font-medium text-[var(--muted)] hover:text-[var(--ink)]">
            <span>Execution steps ({trace.length})</span>
            <ChevronDown className="h-3.5 w-3.5 transition-transform group-open:rotate-180" aria-hidden="true" />
          </summary>
          <ol className="mt-2.5 space-y-1.5 text-[11px]">
            {trace.map((step) => (
              <li key={step.id} className="flex items-start justify-between gap-2">
                <div className="flex items-start gap-2 min-w-0">
                  <Check className="mt-0.5 h-3 w-3 shrink-0 text-[var(--signal)]" aria-hidden="true" />
                  <div className="min-w-0">
                    <span className="font-mono text-[var(--ink)]">{step.tool}</span>
                    <p className="text-[var(--muted)] truncate">{step.detail}</p>
                  </div>
                </div>
                {typeof step.durationMs === "number" && (
                  <span className="font-mono tabular-nums text-[var(--muted)] shrink-0">
                    {step.durationMs}ms
                  </span>
                )}
              </li>
            ))}
          </ol>
        </details>
      </div>
    </div>
  );
}
