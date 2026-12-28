"use client";

import { useEffect, useRef, useState } from "react";
import { Upload } from "lucide-react";
import { DEFAULT_SETTINGS, LLM_PROVIDER_DEFAULTS } from "@/lib/constants";
import { loadSettings, saveSettings } from "@/lib/storage";
import {
  listLoadedTfjsCategories,
  loadTfjsFromUploadedFiles,
  probeHostedTfjsModels,
} from "@/lib/tfjsBridge";
import type { AppSettings, LLMProvider } from "@/lib/types";

export default function SettingsPage() {
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [saved, setSaved] = useState(false);
  const [tfjsStatus, setTfjsStatus] = useState<Record<string, boolean>>({});
  const [uploadCat, setUploadCat] = useState("roads");
  const [uploadMsg, setUploadMsg] = useState<string | null>(null);
  const modelFilesRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    setSettings(loadSettings());
    probeHostedTfjsModels().then(setTfjsStatus);
  }, []);

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    saveSettings(settings);
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  const handleModelUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploadMsg(null);
    try {
      const res = await loadTfjsFromUploadedFiles(uploadCat, files);
      setUploadMsg(`Loaded ${uploadCat} (${res.classNames.length} classes).`);
      setTfjsStatus((prev) => ({ ...prev, [uploadCat]: true }));
    } catch (err) {
      setUploadMsg(`Error: ${(err as Error).message}`);
    }
  };

  const memoryModels = listLoadedTfjsCategories();

  return (
    <div className="mx-auto max-w-2xl px-4 py-10 sm:px-6 space-y-12">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">Settings</h1>
        <p className="mt-1 text-sm text-[var(--muted)]">
          Preferences and keys stay in your browser.
        </p>
      </div>

      <form onSubmit={handleSave} className="space-y-8">
        {/* Appearance */}
        <section className="grid grid-cols-1 sm:grid-cols-3 gap-4 border-t border-[var(--line)] pt-6">
          <div>
            <h2 className="text-xs font-medium text-[var(--ink)]">Appearance</h2>
          </div>
          <div className="sm:col-span-2 space-y-3 text-xs">
            <label htmlFor="pref-theme" className="visually-hidden">
              Theme
            </label>
            <select
              id="pref-theme"
              value={settings.theme}
              onChange={(e) =>
                setSettings({ ...settings, theme: e.target.value as AppSettings["theme"] })
              }
              className="w-full max-w-xs rounded-lg border border-[var(--line)] bg-[var(--surface)] px-3 py-2 text-xs"
            >
              <option value="dark">Dark</option>
              <option value="light">Light</option>
              <option value="system">System</option>
            </select>
          </div>
        </section>

        {/* Routing & Inference */}
        <section className="grid grid-cols-1 sm:grid-cols-3 gap-4 border-t border-[var(--line)] pt-6">
          <div>
            <h2 className="text-xs font-medium text-[var(--ink)]">Routing</h2>
            <p className="mt-1 text-[11px] text-[var(--muted)]">Thresholds and toggles</p>
          </div>
          <div className="sm:col-span-2 space-y-4 text-xs">
            <div>
              <label htmlFor="min-conf" className="flex justify-between mb-1.5">
                <span className="text-[var(--muted)]">Minimum confidence</span>
                <span className="font-mono tabular-nums">{Math.round(settings.minConfidence * 100)}%</span>
              </label>
              <input
                id="min-conf"
                type="range"
                min={0.1}
                max={0.85}
                step={0.05}
                value={settings.minConfidence}
                onChange={(e) => setSettings({ ...settings, minConfidence: Number(e.target.value) })}
                className="clean-range w-full"
              />
            </div>
            <div>
              <label htmlFor="min-margin" className="flex justify-between mb-1.5">
                <span className="text-[var(--muted)]">Ambiguity margin</span>
                <span className="font-mono tabular-nums">{Math.round(settings.minMargin * 100)}%</span>
              </label>
              <input
                id="min-margin"
                type="range"
                min={0}
                max={0.4}
                step={0.02}
                value={settings.minMargin}
                onChange={(e) => setSettings({ ...settings, minMargin: Number(e.target.value) })}
                className="clean-range w-full"
              />
            </div>
            <div className="space-y-2 pt-1 text-[var(--muted)]">
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={settings.preferWebGPU}
                  onChange={(e) => setSettings({ ...settings, preferWebGPU: e.target.checked })}
                />
                Use WebGPU acceleration when available
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={settings.autoRunDetr}
                  onChange={(e) => setSettings({ ...settings, autoRunDetr: e.target.checked })}
                />
                Detect object bounding boxes
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={settings.autoComputeHeatmap}
                  onChange={(e) => setSettings({ ...settings, autoComputeHeatmap: e.target.checked })}
                />
                Compute attention heatmap overlay
              </label>
            </div>
          </div>
        </section>

        {/* Optional Assistant Provider */}
        <section className="grid grid-cols-1 sm:grid-cols-3 gap-4 border-t border-[var(--line)] pt-6">
          <div>
            <h2 className="text-xs font-medium text-[var(--ink)]">Assistant</h2>
            <p className="mt-1 text-[11px] text-[var(--muted)]">Optional language model</p>
          </div>
          <div className="sm:col-span-2 space-y-3 text-xs">
            <select
              aria-label="Provider"
              value={settings.llmProvider}
              onChange={(e) => setSettings({ ...settings, llmProvider: e.target.value as LLMProvider })}
              className="w-full rounded-lg border border-[var(--line)] bg-[var(--surface)] px-3 py-2 text-xs"
            >
              {(Object.keys(LLM_PROVIDER_DEFAULTS) as LLMProvider[]).map((k) => (
                <option key={k} value={k}>
                  {LLM_PROVIDER_DEFAULTS[k].label}
                </option>
              ))}
            </select>
            <p className="text-[11px] text-[var(--muted)]">
              {LLM_PROVIDER_DEFAULTS[settings.llmProvider].hint}
            </p>
            {settings.llmProvider !== "local" && (
              <>
                <input
                  value={settings.llmModel}
                  onChange={(e) => setSettings({ ...settings, llmModel: e.target.value })}
                  placeholder={LLM_PROVIDER_DEFAULTS[settings.llmProvider].defaultModel}
                  aria-label="Model ID"
                  className="w-full rounded-lg border border-[var(--line)] bg-[var(--surface)] px-3 py-2 text-xs font-mono"
                />
                <input
                  type="password"
                  value={settings.llmApiKey}
                  onChange={(e) => setSettings({ ...settings, llmApiKey: e.target.value })}
                  placeholder="API key"
                  aria-label="API key"
                  className="w-full rounded-lg border border-[var(--line)] bg-[var(--surface)] px-3 py-2 text-xs font-mono"
                />
              </>
            )}
          </div>
        </section>

        <div className="flex items-center justify-end gap-4 border-t border-[var(--line)] pt-5 text-xs">
          {saved && <span className="text-[var(--muted)]">Saved</span>}
          <button
            type="submit"
            className="rounded-lg bg-[var(--primary)] px-4 py-2 font-medium text-[var(--primary-ink)]"
          >
            Save changes
          </button>
        </div>
      </form>

      {/* Custom Trained Models */}
      <section className="grid grid-cols-1 sm:grid-cols-3 gap-4 border-t border-[var(--line)] pt-6">
        <div>
          <h2 className="text-xs font-medium text-[var(--ink)]">Custom models</h2>
          <p className="mt-1 text-[11px] text-[var(--muted)]">
            Load exported TF.js weights trained in Colab.
          </p>
        </div>
        <div className="sm:col-span-2 space-y-4 text-xs">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            {["animals", "crops", "fruits", "roads"].map((cat) => {
              const ready = Boolean(tfjsStatus[cat] || memoryModels.includes(cat));
              return (
                <div
                  key={cat}
                  className="rounded-lg border border-[var(--line)] bg-[var(--surface)] px-3 py-2"
                >
                  <div className="font-medium capitalize">{cat}</div>
                  <div className="text-[11px] text-[var(--muted)]">
                    {ready ? "Loaded" : "Default"}
                  </div>
                </div>
              );
            })}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Category"
              value={uploadCat}
              onChange={(e) => setUploadCat(e.target.value)}
              className="rounded-lg border border-[var(--line)] bg-[var(--surface)] px-3 py-1.5 text-xs capitalize"
            >
              <option value="animals">animals</option>
              <option value="crops">crops</option>
              <option value="fruits">fruits</option>
              <option value="roads">roads</option>
            </select>
            <input
              ref={modelFilesRef}
              type="file"
              multiple
              accept=".json,.bin"
              onChange={(e) => handleModelUpload(e.target.files)}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => modelFilesRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--line)] px-3 py-1.5 font-medium hover:border-[var(--ink)]/40"
            >
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
              Upload model.json + shards + labels.json
            </button>
          </div>
          {uploadMsg && (
            <p role="status" className={uploadMsg.startsWith("Error:") ? "text-rose-400" : "text-[var(--muted)]"}>
              {uploadMsg}
            </p>
          )}
        </div>
      </section>
    </div>
  );
}
