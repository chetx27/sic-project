"""Evidence Assistant for FieldLens.

Two strictly honest modes:
  1. Local deterministic mode (default, zero API key): answers questions directly
     from the real active ClassificationResult, Grad-CAM hotspot stats,
     data/trained_model_metrics.json, and data/shortcut_baselines.json.
  2. Optional live LLM mode (bring-your-own API key in sidebar/session only):
     forwards the structured JSON evidence to Gemini, OpenAI, or Groq over HTTPS.
     Never hardcodes or stores keys; surfaces API errors transparently.
"""

from __future__ import annotations

import json
from typing import List, Optional, Tuple

from engine import ClassificationResult


def _build_local_answer(
    question: str,
    result: Optional[ClassificationResult],
    trained_metrics: Optional[dict],
    shortcut_metrics: Optional[dict],
) -> str:
    q = question.lower().strip()

    if any(k in q for k in ("deploy", "host", "streamlit", "cloud", "share")):
        return (
            "**How to host on Streamlit Community Cloud (free):**\n"
            "1. Push `chetx27/sic-project` (`main`) to GitHub.\n"
            "2. Open `share.streamlit.io` → **New app**.\n"
            "3. Choose repository `chetx27/sic-project`, branch `main`, main file **`app.py`**.\n"
            "4. Click **Deploy**. Note: Streamlit Cloud runs CPU-only, so pick `ConvNeXt-Small` or `EfficientNetV2-S` in the sidebar for snappier runs."
        )

    if any(k in q for k in ("shortcut", "bias", "dataset", "leak", "loco", "country", "norway")):
        if not shortcut_metrics:
            return "No `data/shortcut_baselines.json` file was found locally. Run `.venv/bin/python scripts/shortcut_baselines.py` to generate it."
        lines = ["**Measured dataset shortcuts (`data/manifest.csv`, 10,499 images):**"]
        for dom, st in shortcut_metrics["domains"].items():
            lines.append(
                f"- **{dom.title()}** (chance `{st['chance_accuracy']*100:.1f}%`): "
                f"metadata `{st['metadata_only']['accuracy']*100:.1f}%`, "
                f"image size `{st['image_size_only']['accuracy']*100:.1f}%`, "
                f"mean RGB `{st['mean_rgb_only']['accuracy']*100:.1f}%`"
            )
        if trained_metrics and "roads" in trained_metrics.get("domains", {}):
            loco = trained_metrics["domains"]["roads"].get("leave_one_country_out", {})
            if loco:
                low_c = min(loco.items(), key=lambda kv: kv[1]["accuracy"])
                hi_c = max(loco.items(), key=lambda kv: kv[1]["accuracy"])
                lines.append(
                    f"\n**Roads leave-one-country-out:** best `{hi_c[0]}` (`{hi_c[1]['accuracy']*100:.1f}%`), "
                    f"worst `{low_c[0]}` (`{low_c[1]['accuracy']*100:.1f}%`)."
                )
        return "\n".join(lines)

    if not result:
        return (
            "No image has been analyzed in this session yet. Upload a photo or click one of the "
            "**Quick Samples** (`Mango`, `Apple`, `Pothole`, `Diseased Crop`, `Dog`) in the **Studio** tab, "
            "then ask me why the model predicted it, where Grad-CAM focused, or whether you should trust it."
        )

    timm_top_str = (
        f"`{result.timm_top5[0].label}` (`{result.timm_top5[0].percentage:.1f}%`, entropy `{result.timm_entropy_norm:.2f}`)"
        if result.timm_top5
        else "unavailable"
    )
    clip_top_str = (
        f"`{result.clip_top5[0].label}` (`{result.clip_top5[0].percentage:.1f}%`, entropy `{result.clip_entropy_norm:.2f}`)"
        if result.clip_top5
        else "unavailable"
    )

    if any(k in q for k in ("grad-cam", "gradcam", "heatmap", "where", "look", "focus", "region", "pixel")):
        if result.gradcam_error:
            return f"{result.cam_method} failed on this run: `{result.gradcam_error}`."
        cs = result.cam_stats
        if not cs:
            return "Attribution overlay is currently turned off in the sidebar. Enable **Attribution overlay** and re-run."
        tgt = result.cam_target_label or (result.timm_top5[0].label if result.timm_top5 else "top class")
        return (
            f"**{result.cam_method} attribution** (targeting `timm` class **`{tgt}`** on `{result.backbone_id}` — "
            f"shows model activation, not proof of causal understanding):\n"
            f"- Peak activation: **{cs['peak_quadrant']}** (`x={cs['peak_x_pct']:.0f}%`, `y={cs['peak_y_pct']:.0f}%`)\n"
            f"- Top-25% focus area: **{cs['focus_area_pct']:.1f}%** of the 384×384 frame\n"
            f"- Center vs border energy ratio: **{cs['center_vs_border_ratio']:.2f}×** "
            f"({'subject-centered' if cs['center_vs_border_ratio'] >= 1.1 else 'watch for background cues'})"
        )

    if any(k in q for k in ("compare", "disagree", "agree", "three", "3 model", "difference", "scale")):
        probe_str = (
            f"**Trained Probe ({result.trained_domain}):** `{result.trained_top5[0].label}` (`{result.trained_top5[0].percentage:.1f}%`, OOD dist `{result.trained_ood_distance:.3f}`)"
            if result.trained_top5
            else "**Trained Probe:** inactive (switch OpenCLIP to `ViT-B-32` in the sidebar to run `.npz` probes)"
        )
        dis_line = f"\n\n**Disagreement flag:** {result.disagreement_note}" if result.disagreement_note else ""
        return (
            "**Model comparison (kept on separate honest scales):**\n"
            f"- {probe_str}\n"
            f"- **Open-World VLM ({result.clip_model_id}):** {clip_top_str}\n"
            f"- **`timm` ImageNet-1K ({result.backbone_id}):** {timm_top_str}{dis_line}\n\n"
            "Note: ImageNet-1K omits classes like `mango` and crop diseases, so disagreement on those images is expected."
        )

    if any(k in q for k in ("trust", "reliable", "confidence", "uncertain", "entropy", "safe")):
        lines = [
            f"**Reliability assessment for `{result.primary_label}` (`{result.primary_confidence*100:.1f}%`, outcome `{result.outcome_code}`):**",
            f"- Uncertainty flag: **{'YES — verify alternatives' if result.is_uncertain else 'No (clear peak among active labels)'}**",
            f"- Lineage: **{result.lineage_text or 'N/A'}**",
            f"- Normalized entropy: **`{result.clip_entropy_norm:.2f}`** (`0.0` = sharp single peak, `1.0` = flat guess)",
        ]
        if result.disagreement_note:
            lines.append(f"- **Disagreement alert:** {result.disagreement_note}")
        if result.detector_status:
            lines.append(f"- **Object detection status:** {result.detector_status}")
        if result.trained_domain and trained_metrics:
            dm = trained_metrics.get("domains", {}).get(result.trained_domain)
            if dm:
                lines.append(
                    f"- Held-out `{result.trained_domain}` probe test accuracy: **`{dm['test_accuracy']*100:.1f}%`** "
                    f"(calibrated ECE `{dm['ece_calibrated']:.4f}`)"
                )
        if result.trained_is_ood:
            lines.append(
                f"- **Out-of-distribution alert:** cosine distance `{result.trained_ood_distance:.3f}` exceeds the 99th-percentile training bound."
            )
        if result.trained_warning:
            lines.append(f"- **Dataset caveat:** {result.trained_warning}")
        return "\n".join(lines)

    if any(k in q for k in ("why", "apple", "mango", "wrong", "mistake", "explain")):
        alt_text = ", ".join(f"`{p.label}` ({p.percentage:.1f}%)" for p in result.clip_top5[:3]) or "none"
        extra = ""
        if result.trained_top5:
            extra = (
                f"\n- Meanwhile the calibrated **`{result.trained_domain}` trained probe** scored "
                f"**`{result.trained_top5[0].label}`** (`{result.trained_top5[0].percentage:.1f}%`, OOD dist `{result.trained_ood_distance:.3f}`)."
            )
        return (
            f"**Why `{result.primary_label}` won ({result.primary_confidence*100:.1f}%, outcome `{result.outcome_code}`):**\n"
            f"- Lineage: **{result.lineage_text or 'N/A'}**\n"
            f"- Top Open-World candidates: {alt_text}.{extra}\n"
            f"- **`timm` ImageNet-1K** top label was {timm_top_str} — "
            "remember ImageNet-1K omits classes such as plain `mango` and crop diseases.\n"
            "- Tip: if a real-world object looks ambiguous, switch the sidebar model to **`SigLIP 2 Base`** or add custom cues."
        )

    if "json" in q:
        return f"```json\n{json.dumps(result.to_json_dict(), indent=2)}\n```"

    return (
        f"Current verdict: **`{result.primary_label}`** (`{result.primary_confidence*100:.1f}%`, outcome `{result.outcome_code}`, "
        f"via `{result.primary_source}`, `timm` {timm_top_str}, total `{result.latency.total_ms:.0f} ms`).\n\n"
        f"{(result.lineage_text + chr(10) + chr(10)) if result.lineage_text else ''}"
        "Try asking: *Why this label?*, *Where is Grad-CAM looking?*, *Can I trust this?*, "
        "*Compare all 3 models*, *What dataset shortcuts apply?*, or *How do I deploy this?*"
    )


def _call_external_llm(
    provider: str,
    api_key: str,
    question: str,
    result: Optional[ClassificationResult],
    trained_metrics: Optional[dict],
) -> Tuple[str, Optional[str]]:
    system_prompt = (
        "You are a factual computer vision inspection assistant inside FieldLens. "
        "Answer strictly from the supplied JSON evidence. Never invent metrics, percentages, "
        "or diagnoses. Keep answers concise, structured, and honest about uncertainty and dataset shortcuts."
    )
    evidence = {
        "active_classification": result.to_json_dict() if result else None,
        "trained_model_summary": (
            {
                d: {
                    "test_accuracy": v["test_accuracy"],
                    "macro_f1": v["test_macro_f1"],
                    "ece_calibrated": v["ece_calibrated"],
                }
                for d, v in trained_metrics.get("domains", {}).items()
            }
            if trained_metrics
            else None
        ),
    }
    user_content = f"Question: {question}\n\nEvidence JSON:\n{json.dumps(evidence, indent=2)}"

    try:
        import requests

        if provider == "Gemini":
            url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
            resp = requests.post(
                url,
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json={
                    "system_instruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"parts": [{"text": user_content}]}],
                },
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return text, None

        if provider == "Groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            model = "llama-3.3-70b-versatile"
        else:
            url = "https://api.openai.com/v1/chat/completions"
            model = "gpt-4o-mini"

        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "temperature": 0.2,
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"], None
    except Exception as exc:
        return "", f"{provider} API error: {exc}"


def answer_question(
    question: str,
    result: Optional[ClassificationResult],
    trained_metrics: Optional[dict],
    shortcut_metrics: Optional[dict],
    llm_provider: str = "Local (No API Key)",
    api_key: str = "",
) -> Tuple[str, str]:
    """Return (answer_markdown, mode_badge)."""
    if llm_provider != "Local (No API Key)" and api_key.strip():
        text, err = _call_external_llm(llm_provider, api_key.strip(), question, result, trained_metrics)
        if not err and text:
            return text, f"Live LLM · {llm_provider}"
        fallback = _build_local_answer(question, result, trained_metrics, shortcut_metrics)
        return f"⚠ *{err}*\n\n**Local evidence fallback:**\n\n{fallback}", "Local Evidence Fallback"
    return (
        _build_local_answer(question, result, trained_metrics, shortcut_metrics),
        "Local Evidence Assistant (Deterministic)",
    )


def get_quick_prompts() -> List[str]:
    return [
        "Why did it predict this label?",
        "Where is Grad-CAM looking?",
        "Can I trust this prediction?",
        "Compare all 3 models",
        "What dataset shortcuts apply?",
        "How do I deploy this?",
    ]
