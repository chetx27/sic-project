"use client";

import { useEffect, useRef, useState } from "react";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";
import { KeyHint } from "@/ui/Primitives";

interface CommandAction {
  id: string;
  label: string;
  hint?: string;
  run: () => void;
}

export function CommandMenu({
  onOpenFiles,
  onToggleTheme,
}: {
  onOpenFiles: () => void;
  onToggleTheme: () => void;
}) {
  const open = useWorkbenchStore((s) => s.commandOpen);
  const setOpen = useWorkbenchStore((s) => s.setCommandOpen);
  const shortcutsOpen = useWorkbenchStore((s) => s.shortcutsOpen);
  const setShortcutsOpen = useWorkbenchStore((s) => s.setShortcutsOpen);
  const setMode = useWorkbenchStore((s) => s.setMode);
  const setGroupBy = useWorkbenchStore((s) => s.setGroupBy);
  const undo = useWorkbenchStore((s) => s.undo);
  const redo = useWorkbenchStore((s) => s.redo);

  const cmdRef = useRef<HTMLDialogElement>(null);
  const keyRef = useRef<HTMLDialogElement>(null);
  const [query, setQuery] = useState("");

  useEffect(() => {
    if (open && !cmdRef.current?.open) cmdRef.current?.showModal();
    if (!open && cmdRef.current?.open) cmdRef.current?.close();
    if (open) setQuery("");
  }, [open]);

  useEffect(() => {
    if (shortcutsOpen && !keyRef.current?.open) keyRef.current?.showModal();
    if (!shortcutsOpen && keyRef.current?.open) keyRef.current?.close();
  }, [shortcutsOpen]);

  const actions: CommandAction[] = [
    { id: "open", label: "Add images or folder", run: onOpenFiles },
    { id: "inspect", label: "Switch to Inspect (Table)", hint: "1", run: () => setMode("inspect") },
    { id: "lineup", label: "Switch to Lineup", hint: "2", run: () => setMode("lineup") },
    { id: "eval", label: "Switch to Evaluation lab", hint: "3", run: () => setMode("eval") },
    { id: "review", label: "Switch to Review queue", hint: "4", run: () => setMode("review") },
    { id: "g-domain", label: "Group by domain", run: () => setGroupBy("domain") },
    { id: "g-label", label: "Group by predicted class", run: () => setGroupBy("label") },
    { id: "g-state", label: "Group by state", run: () => setGroupBy("state") },
    { id: "g-score", label: "Group by score band", run: () => setGroupBy("score") },
    { id: "undo", label: "Undo last correction", hint: "U", run: undo },
    { id: "redo", label: "Redo correction", run: redo },
    { id: "theme", label: "Toggle neutral dark/light theme", run: onToggleTheme },
    { id: "keys", label: "Show keyboard shortcuts", hint: "?", run: () => setShortcutsOpen(true) },
  ];

  const filtered = actions.filter((a) =>
    a.label.toLowerCase().includes(query.trim().toLowerCase())
  );

  return (
    <>
      <dialog
        ref={cmdRef}
        aria-label="Command menu"
        onClose={() => setOpen(false)}
        className="m-auto w-full max-w-md rounded-[6px] border border-[var(--line)] bg-[var(--panel)] p-3 text-[var(--paper)]"
      >
        <input
          type="search"
          autoFocus
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Type a command..."
          aria-label="Filter commands"
          className="w-full rounded-[2px] border border-[var(--line)] bg-[var(--well)] px-3 py-2 text-[13px] text-[var(--paper)] mb-2"
        />
        <ul className="max-h-72 overflow-y-auto divide-y divide-[var(--line)]/50">
          {filtered.map((a) => (
            <li key={a.id}>
              <button
                type="button"
                onClick={() => {
                  setOpen(false);
                  a.run();
                }}
                className="flex w-full items-center justify-between px-2.5 py-2 text-left text-[13px] hover:bg-[var(--surround)]"
              >
                <span>{a.label}</span>
                {a.hint && <KeyHint>{a.hint}</KeyHint>}
              </button>
            </li>
          ))}
        </ul>
      </dialog>

      <dialog
        ref={keyRef}
        aria-label="Keyboard shortcuts"
        onClose={() => setShortcutsOpen(false)}
        className="m-auto w-full max-w-sm rounded-[6px] border border-[var(--line)] bg-[var(--panel)] p-4 text-[var(--paper)]"
      >
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-[13px] font-semibold">Keyboard shortcuts</h2>
          <button
            type="button"
            onClick={() => setShortcutsOpen(false)}
            className="text-[12px] text-[var(--graphite)] hover:text-[var(--paper)]"
          >
            Close
          </button>
        </div>
        <dl className="space-y-2 text-[12px]">
          {[
            ["Ctrl/Cmd+K", "Command menu"],
            ["?", "Shortcuts"],
            ["1 / 2 / 3 / 4", "Inspect / Lineup / Eval / Review"],
            ["Enter", "Open selected print in loupe"],
            ["Space (hold)", "Hold to compare bare original"],
            ["A / C / R", "Accept / Correct / Reject in Review"],
            ["U", "Undo correction"],
            ["Arrow keys", "Move between prints"],
            ["Escape", "Close loupe or dialog"],
          ].map(([k, desc]) => (
            <div key={k} className="flex items-center justify-between gap-4">
              <dt className="text-[var(--graphite)]">{desc}</dt>
              <dd><KeyHint>{k}</KeyHint></dd>
            </div>
          ))}
        </dl>
      </dialog>
    </>
  );
}
