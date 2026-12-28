"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { Menu, Moon, Settings2, Sun, X } from "lucide-react";
import { applyTheme, loadSettings, saveSettings } from "@/lib/storage";

const NAV_ITEMS = [
  { href: "/studio", label: "Inspect" },
  { href: "/arena", label: "Lineup" },
  { href: "/analytics", label: "Evaluation" },
  { href: "/history", label: "Review" },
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
        className="visually-hidden fixed left-3 top-3 z-50 rounded-[2px] bg-[var(--ink)] px-3 py-1.5 text-xs font-medium text-[var(--bg)]"
      >
        Skip to content
      </a>

      <header className="sticky top-0 z-40 border-b border-[var(--line)] bg-[var(--bg)]">
        <div className="mx-auto flex h-12 max-w-6xl items-center justify-between px-4 sm:px-6">
          <Link href="/" className="text-sm font-semibold tracking-tight text-[var(--ink)]">
            Aperture
          </Link>

          <nav aria-label="Primary" className="hidden md:flex items-center gap-6">
            {NAV_ITEMS.map(({ href, label }) => {
              const active = pathname.startsWith(href);
              return (
                <Link
                  key={href}
                  href={href}
                  aria-current={active ? "page" : undefined}
                  className={`py-3 text-[13px] border-b-2 transition-colors ${
                    active
                      ? "border-[var(--ink)] text-[var(--ink)] font-medium"
                      : "border-transparent text-[var(--muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  {label}
                </Link>
              );
            })}
          </nav>

          <div className="flex items-center gap-1">
            <Link
              href="/settings"
              aria-label="Settings"
              aria-current={pathname.startsWith("/settings") ? "page" : undefined}
              className={`inline-flex h-8 w-8 items-center justify-center rounded-[2px] ${
                pathname.startsWith("/settings")
                  ? "text-[var(--ink)] bg-[var(--surface)]"
                  : "text-[var(--muted)] hover:text-[var(--ink)]"
              }`}
            >
              <Settings2 className="h-4 w-4" aria-hidden="true" />
            </Link>
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
              className="inline-flex h-8 w-8 items-center justify-center rounded-[2px] text-[var(--muted)] hover:text-[var(--ink)]"
            >
              {theme === "dark" ? (
                <Sun className="h-4 w-4" aria-hidden="true" />
              ) : (
                <Moon className="h-4 w-4" aria-hidden="true" />
              )}
            </button>
            <button
              type="button"
              onClick={() => drawerRef.current?.showModal()}
              aria-label="Open menu"
              className="inline-flex h-8 w-8 items-center justify-center rounded-[2px] text-[var(--muted)] hover:text-[var(--ink)] md:hidden"
            >
              <Menu className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        </div>
      </header>

      <dialog
        ref={drawerRef}
        aria-label="Menu"
        className="ml-auto mr-0 my-0 h-dvh max-h-none w-64 max-w-[82vw] border-l border-[var(--line)] bg-[var(--surface)] p-5 text-[var(--ink)]"
      >
        <div className="mb-6 flex items-center justify-between">
          <span className="text-sm font-semibold">Aperture</span>
          <button
            type="button"
            autoFocus
            onClick={() => drawerRef.current?.close()}
            aria-label="Close menu"
            className="inline-flex h-8 w-8 items-center justify-center rounded-[2px] text-[var(--muted)] hover:text-[var(--ink)]"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
        <nav aria-label="Mobile" className="flex flex-col gap-1">
          {[{ href: "/", label: "Home" }, ...NAV_ITEMS, { href: "/settings", label: "Settings" }].map(
            ({ href, label }) => {
              const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
              return (
                <Link
                  key={href}
                  href={href}
                  aria-current={active ? "page" : undefined}
                  onClick={() => drawerRef.current?.close()}
                  className={`rounded-[2px] px-3 py-2 text-sm ${
                    active ? "bg-[var(--well)] text-[var(--ink)] font-medium" : "text-[var(--muted)]"
                  }`}
                >
                  {label}
                </Link>
              );
            }
          )}
        </nav>
      </dialog>

      <main id="main-content" className="flex-1">
        {children}
      </main>

      <footer className="border-t border-[var(--line)] py-4 mt-12">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 sm:px-6 text-xs text-[var(--muted)]">
          <span>Aperture</span>
          <span>Browser-local inference</span>
        </div>
      </footer>
    </div>
  );
}
