"use client";

import { useEffect, useState } from "react";
import { DEFAULT_SETTINGS } from "@/lib/constants";
import { loadSettings, saveSettings } from "@/lib/storage";
import type { AppSettings } from "@/lib/types";

export default function SettingsPage() {
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [saved, setSaved] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    try {
      setSettings(loadSettings());
    } catch (err) {
      setErrorMsg(`Could not load settings: ${(err as Error).message}`);
    }
  }, []);

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    try {
      saveSettings(settings);
      setSaved(true);
      setTimeout(() => setSaved(false), 2000);
    } catch (err) {
      setErrorMsg(`Could not save settings: ${(err as Error).message}`);
    }
  };

  return (
    <div className="mx-auto max-w-2xl px-4 py-8 sm:px-6 space-y-8">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">Settings</h1>
        <p className="mt-1 text-sm text-[var(--muted)]">
          Browser-local routing thresholds and display preferences. External LLM API key relays have been removed.
        </p>
      </div>

      {errorMsg && (
        <p role="alert" className="rounded-[2px] border border-[var(--pencil)] bg-[var(--surface)] px-4 py-3 text-xs">
          {errorMsg}
        </p>
      )}

      <form onSubmit={handleSave} className="space-y-6">
        <section className="grid grid-cols-1 sm:grid-cols-3 gap-4 border-t border-[var(--line)] pt-5 text-xs">
          <h2 className="font-medium">Appearance</h2>
          <div className="sm:col-span-2">
            <label htmlFor="pref-theme" className="visually-hidden">Theme</label>
            <select
              id="pref-theme"
              value={settings.theme}
              onChange={(e) => setSettings({ ...settings, theme: e.target.value as AppSettings["theme"] })}
              className="w-full max-w-xs rounded-[2px] border border-[var(--line)] bg-[var(--surface)] px-3 py-2 text-xs"
            >
              <option value="dark">Dark neutral</option>
              <option value="light">Light neutral</option>
              <option value="system">System</option>
            </select>
          </div>
        </section>

        <section className="grid grid-cols-1 sm:grid-cols-3 gap-4 border-t border-[var(--line)] pt-5 text-xs">
          <div>
            <h2 className="font-medium">Routing gate</h2>
            <p className="mt-1 text-[11px] text-[var(--muted)]">
              Thresholds operate on SigLIP sigmoid similarity scores.
            </p>
          </div>
          <div className="sm:col-span-2 space-y-4">
            <div>
              <label htmlFor="min-sim" className="flex justify-between mb-1">
                <span className="text-[var(--muted)]">Minimum similarity</span>
                <span className="tabular-nums">{settings.minSimilarity.toFixed(2)}</span>
              </label>
              <input
                id="min-sim"
                type="range"
                min={0.05}
                max={0.85}
                step={0.05}
                value={settings.minSimilarity}
                onChange={(e) => setSettings({ ...settings, minSimilarity: Number(e.target.value) })}
                className="w-full"
              />
            </div>
            <div>
              <label htmlFor="min-margin" className="flex justify-between mb-1">
                <span className="text-[var(--muted)]">Minimum margin between top 2 domains</span>
                <span className="tabular-nums">{settings.minMargin.toFixed(2)}</span>
              </label>
              <input
                id="min-margin"
                type="range"
                min={0}
                max={0.4}
                step={0.02}
                value={settings.minMargin}
                onChange={(e) => setSettings({ ...settings, minMargin: Number(e.target.value) })}
                className="w-full"
              />
            </div>
            <div className="space-y-2 text-[var(--muted)]">
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={settings.preferWebGPU}
                  onChange={(e) => setSettings({ ...settings, preferWebGPU: e.target.checked })}
                />
                Prefer WebGPU when supported (falls back to WASM inside the same model)
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={settings.autoRunDetr}
                  onChange={(e) => setSettings({ ...settings, autoRunDetr: e.target.checked })}
                />
                Run DETR object detection
              </label>
            </div>
          </div>
        </section>

        <section className="grid grid-cols-1 sm:grid-cols-3 gap-4 border-t border-[var(--line)] pt-5 text-xs">
          <h2 className="font-medium">Custom models</h2>
          <p className="sm:col-span-2 text-[var(--muted)] leading-relaxed">
            No trained domain classifiers are shipped yet (`models/classifiers/*.keras` are 0-byte placeholders).
            ONNX export, calibration, parity testing, and browser bundle loading are planned in Phase 3.
          </p>
        </section>

        <div className="flex items-center justify-end gap-4 border-t border-[var(--line)] pt-5 text-xs">
          {saved && <span className="text-[var(--muted)]">Saved</span>}
          <button
            type="submit"
            className="rounded-[2px] bg-[var(--ink)] px-4 py-2 font-medium text-[var(--bg)]"
          >
            Save
          </button>
        </div>
      </form>
    </div>
  );
}
