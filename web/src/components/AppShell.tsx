"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { Menu, Moon, Settings2, Sun, X } from "lucide-react";
import { applyTheme, loadSettings, saveSettings } from "@/lib/storage";

const NAV_ITEMS = [
  { href: "/studio", label: "Analyze" },
  { href: "/arena", label: "Compare" },
  { href: "/analytics", label: "Metrics" },
  { href: "/history", label: "Archive" },
] as const;

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const drawerRef = useRef<HTMLDialogElement>(null);
  const [theme, setTheme] = useState<"dark" | "light">("dark");

  useEffect(() => {
    const current = loadSettings().theme;
    if (current === "system") {
      setTheme(window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    } else {
      setTheme(current);
    }
  }, []);

  const toggleTheme = () => {
    const next = theme === "dark" ? "light" : "dark";
    setTheme(next);
    const settings = loadSettings();
    saveSettings({ ...settings, theme: next });
    applyTheme(next);
  };

  return (
    <div className="min-h-dvh flex flex-col">
      <a
        href="#main-content"
        className="visually-hidden fixed left-3 top-3 z-50 rounded-md bg-[var(--primary)] px-3 py-1.5 text-xs font-medium text-[var(--primary-ink)]"
      >
        Skip to content
      </a>

      <header className="sticky top-0 z-40 border-b border-[var(--line)] bg-[var(--bg)]/85 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-4 sm:px-6">
          <Link href="/" className="flex items-center gap-2.5 text-[var(--ink)] group">
            <span className="relative flex items-center justify-center text-[var(--signal)]">
              <svg
                width="20"
                height="20"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.75"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <circle cx="12" cy="12" r="9" />
                <circle cx="12" cy="12" r="3" />
                <line x1="12" y1="3" x2="14.5" y2="9.5" />
                <line x1="20.2" y1="15.5" x2="14.6" y2="13.5" />
                <line x1="3.8" y1="15.5" x2="9.4" y2="13.5" />
              </svg>
            </span>
            <span className="text-[15px] font-semibold tracking-tight">Aperture</span>
          </Link>

          <nav aria-label="Primary" className="hidden md:flex items-center gap-7">
            {NAV_ITEMS.map(({ href, label }) => {
              const active = pathname.startsWith(href);
              return (
                <Link
                  key={href}
                  href={href}
                  aria-current={active ? "page" : undefined}
                  className={`relative py-4 text-[13px] transition-colors ${
                    active
                      ? "text-[var(--ink)] font-medium"
                      : "text-[var(--muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  {label}
                  {active && (
                    <span
                      aria-hidden="true"
                      className="absolute inset-x-0 bottom-0 h-[2px] rounded-full bg-[var(--signal)] shadow-[0_0_8px_rgba(52,211,153,0.65)]"
                    />
                  )}
                </Link>
              );
            })}
          </nav>

          <div className="flex items-center gap-1.5">
            <Link
              href="/settings"
              aria-label="Settings"
              aria-current={pathname.startsWith("/settings") ? "page" : undefined}
              className={`inline-flex h-8 w-8 items-center justify-center rounded-md transition-colors ${
                pathname.startsWith("/settings")
                  ? "text-[var(--signal)] bg-[var(--subtle)]"
                  : "text-[var(--muted)] hover:text-[var(--ink)] hover:bg-[var(--subtle)]"
              }`}
            >
              <Settings2 className="h-[15px] w-[15px]" aria-hidden="true" />
            </Link>
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
              className="inline-flex h-8 w-8 items-center justify-center rounded-md text-[var(--muted)] hover:text-[var(--ink)] hover:bg-[var(--subtle)] transition-colors"
            >
              {theme === "dark" ? (
                <Sun className="h-[15px] w-[15px]" aria-hidden="true" />
              ) : (
                <Moon className="h-[15px] w-[15px]" aria-hidden="true" />
              )}
            </button>
            <button
              type="button"
              onClick={() => drawerRef.current?.showModal()}
              aria-label="Open menu"
              className="inline-flex h-8 w-8 items-center justify-center rounded-md text-[var(--muted)] hover:text-[var(--ink)] md:hidden"
            >
              <Menu className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        </div>
      </header>

      <dialog
        ref={drawerRef}
        aria-label="Menu"
        onClick={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          if (
            e.clientX < rect.left ||
            e.clientX > rect.right ||
            e.clientY < rect.top ||
            e.clientY > rect.bottom
          ) {
            e.currentTarget.close();
          }
        }}
        className="ml-auto mr-0 my-0 h-dvh max-h-none w-64 max-w-[82vw] border-l border-[var(--line)] bg-[var(--surface)] p-5 text-[var(--ink)]"
      >
        <div className="mb-6 flex items-center justify-between">
          <span className="text-sm font-semibold">Aperture</span>
          <button
            type="button"
            autoFocus
            onClick={() => drawerRef.current?.close()}
            aria-label="Close menu"
            className="inline-flex h-8 w-8 items-center justify-center rounded-md text-[var(--muted)] hover:text-[var(--ink)]"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
        <nav aria-label="Mobile" className="flex flex-col gap-1">
          {[
            { href: "/", label: "Home" },
            ...NAV_ITEMS,
            { href: "/settings", label: "Settings" },
          ].map(({ href, label }) => {
            const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
            return (
              <Link
                key={href}
                href={href}
                aria-current={active ? "page" : undefined}
                onClick={() => drawerRef.current?.close()}
                className={`rounded-md px-3 py-2 text-sm transition-colors ${
                  active
                    ? "bg-[var(--subtle)] text-[var(--signal)] font-medium"
                    : "text-[var(--muted)] hover:text-[var(--ink)]"
                }`}
              >
                {label}
              </Link>
            );
          })}
        </nav>
      </dialog>

      <main id="main-content" className="flex-1">
        {children}
      </main>

      <footer className="border-t border-[var(--line)] py-6 mt-16 no-print">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 sm:px-6 text-xs text-[var(--muted)]">
          <span className="inline-flex items-center gap-2">
            <span className="h-1.5 w-1.5 rounded-full bg-[var(--signal)]" aria-hidden="true" />
            Aperture
          </span>
          <span>Local inference · Private by default</span>
        </div>
      </footer>
    </div>
  );
}
