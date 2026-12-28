"""Aperture Vision — Pure-Python Streamlit Studio.

Models load lazily ONLY after the user uploads an image, captures from webcam,
or explicitly clicks a sample button.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
from PIL import Image

from agent import answer_question, get_quick_prompts
from engine import (
    BACKBONE_CHOICES,
    COLORMAPS,
    DOMAIN_LABELS,
    OPENCLIP_CHOICES,
    ClassificationResult,
    classify_image,
    device_label,
    get_best_device,
    load_openclip_bundle,
    load_timm_bundle,
    load_trained_probes,
)
from styles import CUSTOM_CSS

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = PROJECT_ROOT / "samples"
SHORTCUT_JSON = PROJECT_ROOT / "data" / "shortcut_baselines.json"
TRAINED_METRICS_JSON = PROJECT_ROOT / "data" / "trained_model_metrics.json"
COMPARISON_JSON = PROJECT_ROOT / "data" / "model_comparison.json"

SAMPLE_GALLERY: List[Tuple[str, Path]] = [
    ("Mango", SAMPLES_DIR / "mango.jpg"),
    ("Apple", SAMPLES_DIR / "apple.jpg"),
    ("Pothole", SAMPLES_DIR / "pothole.jpg"),
    ("Diseased Crop", SAMPLES_DIR / "diseased_crop.jpg"),
    ("Dog", SAMPLES_DIR / "dog.jpg"),
]

DOMAIN_SHOWCASE: List[Tuple[str, str, str, str]] = [
    ("animals", "Animals", "10 species · Animals-10", "samples/classes/animals/Dog.jpg"),
    ("fruits", "Fruits", "4 classes · 75.2% 100×100", "samples/classes/fruits/Mango.jpg"),
    ("crops", "Crops", "2 classes · PlantVillage lab", "samples/classes/crops/Diseased.jpg"),
    ("roads", "Roads", "3 classes · RDD2022", "samples/classes/roads/Potholes.jpg"),
]

st.set_page_config(page_title="Aperture Vision", layout="wide", initial_sidebar_state="expanded")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def cached_timm(model_name: str, device: str):
    return load_timm_bundle(model_name, device)


@st.cache_resource(show_spinner=False)
def cached_openclip(model_name: str, pretrained: str, device: str):
    return load_openclip_bundle(model_name, pretrained, device)


@st.cache_resource(show_spinner=False)
def cached_probes():
    return load_trained_probes()


def load_json(path: Path) -> Optional[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def render_bars(items, fill_class: str) -> str:
    return "".join(
        f'<div class="s-row">'
        f'<div class="s-head"><span>{p.label}</span><span class="s-pct">{p.percentage:.1f}%</span></div>'
        f'<div class="s-track"><div class="{fill_class}" style="width:{max(1.5, min(100.0, p.percentage)):.1f}%"></div></div>'
        f"</div>"
        for p in items
    )


def render_luminance_histogram_svg(rgb_u8: np.ndarray) -> str:
    """Compute real 24-bin luminance histogram directly from preprocessed RGB pixels."""
    arr = rgb_u8.astype(np.float32)
    lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    hist, _ = np.histogram(lum, bins=24, range=(0.0, 256.0))
    mx = max(1, int(hist.max()))
    rects = []
    for i, val in enumerate(hist):
        h = max(2.0, (float(val) / mx) * 44.0)
        rects.append(f'<rect x="{i * 10 + 1}" y="{48 - h:.1f}" width="8" height="{h:.1f}" rx="1.5" fill="#67E8F9" fill-opacity="0.78"/>')
    mean_l = int(round(float(lum.mean())))
    rms_c = int(round(float(lum.std())))
    return (
        f'<div class="hist-box">'
        f'<div style="display:flex;justify-content:space-between;font-size:0.74rem;color:#94A3B8;margin-bottom:0.35rem;font-variant-numeric:tabular-nums;">'
        f'<span>LUMINANCE HISTOGRAM (24 BINS)</span>'
        f'<span>Mean {mean_l}/255 · Contrast {rms_c}</span></div>'
        f'<svg viewBox="0 0 240 50" style="width:100%;height:50px;display:block;" role="img" aria-label="Luminance histogram">'
        f'{"".join(rects)}</svg></div>'
    )


def render_ready_landing(trained_metrics: Optional[dict]) -> Optional[Tuple[str, str]]:
    """Rich landing overview shown before any image is uploaded (zero model loading)."""
    st.markdown("#### Try a real sample (loads model on click)")
    cols = st.columns(len(SAMPLE_GALLERY), gap="small")
    clicked: Optional[Tuple[str, str]] = None
    for i, (lbl, path) in enumerate(SAMPLE_GALLERY):
        with cols[i]:
            if path.exists():
                st.image(str(path), use_container_width=True)
            if st.button(f"Run {lbl}", key=f"qs_{lbl}", use_container_width=True):
                clicked = (lbl, str(path))

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### Trained Domains & Held-Out Accuracy")
    d_cols = st.columns(4, gap="medium")
    for idx, (key, title, subtitle, img_rel) in enumerate(DOMAIN_SHOWCASE):
        with d_cols[idx]:
            img_path = PROJECT_ROOT / img_rel
            if img_path.exists():
                st.image(str(img_path), use_container_width=True)
            acc_str = "—"
            meta = subtitle
            pill_cls = "pill-info"
            pill_txt = "Ready"
            if trained_metrics and key in trained_metrics.get("domains", {}):
                dm = trained_metrics["domains"][key]
                acc_str = f"{dm['test_accuracy'] * 100:.1f}%"
                meta = f"{subtitle}<br/>Winner: <code>{dm.get('winner', dm.get('model_kind', 'probe'))}</code> · ECE {dm['ece_calibrated']:.4f}"
                if key in ("roads", "crops"):
                    pill_cls = "pill-warn"
                    pill_txt = "Shortcut risk"
                else:
                    pill_cls = "pill-ok"
                    pill_txt = "Strong split"
            st.markdown(
                f'<div class="domain-card" style="margin-top:0.5rem;">'
                f'<div class="domain-acc">{acc_str}</div>'
                f'<div class="domain-name">{title}</div>'
                f'<div class="domain-meta">{meta}</div>'
                f'<span class="{pill_cls}" style="margin-top:0.6rem;">{pill_txt}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:1.25rem;'></div>", unsafe_allow_html=True)
    a1, a2, a3 = st.columns(3, gap="medium")
    cards = [
        ("01 · FUSION", "Dual-Backbone Scoring", "Combines OpenCLIP ViT-B-32 semantics (512-d) with ConvNeXt-Base spatial textures (1024-d) and selects each domain's winner by validation macro-F1."),
        ("02 · ATTRIBUTION", "True Grad-CAM Maps", "Real gradient-weighted activation overlays on ConvNeXt's final convolutional stage, complete with peak quadrant and center/border energy ratio."),
        ("03 · CALIBRATION", "Honest Uncertainty", "Post-hoc temperature scaling, 99th-percentile cosine OOD checks, and explicit shortcut caveats for roads and crops. Nothing runs until you upload."),
    ]
    for col, (num, title, desc) in zip((a1, a2, a3), cards):
        col.markdown(
            f'<div class="step-card">'
            f'<div class="step-num">{num}</div>'
            f'<div class="step-title">{title}</div>'
            f'<p class="step-desc">{desc}</p>'
            f"</div>",
            unsafe_allow_html=True,
        )
    return clicked


def render_studio_result(
    filename: str,
    result: ClassificationResult,
    overlay,
    cropped_rgb: np.ndarray,
    trained_metrics: Optional[dict],
    shortcut_metrics: Optional[dict],
    llm_provider: str,
    api_key: str,
) -> None:
    col_stage, col_deck = st.columns([1.2, 1.0], gap="large")

    with col_stage:
        if overlay is not None:
            view = st.radio(
                f"View {filename}",
                ["Side by Side", "Grad-CAM", "Input RGB"],
                horizontal=True,
                key=f"view_{filename}_{result.backbone_id}_{result.clip_model_id}",
                label_visibility="collapsed",
            )
            if view == "Side by Side":
                c1, c2 = st.columns(2, gap="small")
                c1.image(cropped_rgb, caption="Input RGB (center-cropped)", use_container_width=True)
                c2.image(overlay, caption=f"Grad-CAM ({result.timm_top5[0].label})", use_container_width=True)
            elif view == "Grad-CAM":
                st.image(overlay, caption=f"Grad-CAM · {result.timm_top5[0].label}", use_container_width=True)
            else:
                st.image(cropped_rgb, caption="Preprocessed RGB input", use_container_width=True)
        else:
            st.image(cropped_rgb, caption="Preprocessed RGB input", use_container_width=True)
            if result.gradcam_error:
                st.warning(f"Grad-CAM unavailable: {result.gradcam_error}")

        cam_note = ""
        if result.cam_stats:
            cs = result.cam_stats
            cam_note = (
                f" · Peak **{cs['peak_quadrant']}** (`x={cs['peak_x_pct']:.0f}%, y={cs['peak_y_pct']:.0f}%`), "
                f"center/border **{cs['center_vs_border_ratio']:.2f}×**"
            )
        st.caption(f"{result.image_width}×{result.image_height} px · {result.input_mode} → RGB{cam_note}")

        lat = result.latency
        st.markdown(
            f'<div class="kpi-grid">'
            f'<div class="kpi"><div class="kpi-k">Preprocess</div><div class="kpi-v">{lat.preprocess_ms:.0f} ms</div></div>'
            f'<div class="kpi"><div class="kpi-k">timm pass</div><div class="kpi-v">{lat.timm_forward_ms:.0f} ms</div></div>'
            f'<div class="kpi"><div class="kpi-k">OpenCLIP</div><div class="kpi-v">{lat.clip_forward_ms:.0f} ms</div></div>'
            f'<div class="kpi"><div class="kpi-k">Grad-CAM</div><div class="kpi-v">{lat.gradcam_ms:.0f} ms</div></div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.markdown(render_luminance_histogram_svg(cropped_rgb), unsafe_allow_html=True)

    with col_deck:
        badge = (
            '<span class="pill-warn">⚠ Uncertain (&lt; 60%)</span>'
            if result.is_uncertain
            else '<span class="pill-ok">✓ High-confidence match</span>'
        )
        ood_pill = (
            f'<span class="pill-warn">OOD dist {result.trained_ood_distance:.3f}</span>'
            if result.trained_is_ood and result.trained_ood_distance is not None
            else ""
        )
        st.markdown(
            f'<div class="card-elevated">'
            f'<div class="eyebrow">{result.primary_source} · {result.domain_mode}</div>'
            f'<div class="verdict">{result.primary_label.title()}</div>'
            f'<div class="meta-line">{result.primary_confidence*100:.1f}% · Entropy {result.clip_entropy_norm:.2f} · Total {result.latency.total_ms:.0f} ms</div>'
            f"{badge}{ood_pill}"
            f"</div>",
            unsafe_allow_html=True,
        )

        if result.reference_image_path:
            ref_path = PROJECT_ROOT / result.reference_image_path
            if ref_path.exists():
                r1, r2 = st.columns([0.26, 0.74], vertical_alignment="center")
                r1.image(str(ref_path), use_container_width=True)
                r2.caption(f"Matched real dataset reference (`{result.reference_image_path}`).")

        panels = ["OpenCLIP Zero-Shot", "ImageNet-1K"]
        if result.trained_top5:
            panels.insert(0, "Trained Model")
        chosen = st.radio(
            f"Model panel {filename}",
            panels,
            horizontal=True,
            key=f"panel_{filename}_{result.backbone_id}_{result.clip_model_id}",
            label_visibility="collapsed",
        )

        if chosen == "Trained Model" and result.trained_top5:
            win_tag = ""
            if trained_metrics and result.trained_domain in trained_metrics.get("domains", {}):
                dm = trained_metrics["domains"][result.trained_domain]
                win_tag = f" · {dm.get('winner', dm.get('model_kind', 'probe'))}"
            warn = f'<div class="pill-warn">{result.trained_warning}</div>' if result.trained_warning else ""
            st.markdown(
                f'<div class="card">'
                f'<div class="eyebrow">Calibrated {result.trained_domain}{win_tag} · OOD dist {result.trained_ood_distance:.3f}</div>'
                f'{render_bars(result.trained_top5, "s-fill-probe")}{warn}'
                f"</div>",
                unsafe_allow_html=True,
            )
        elif chosen == "OpenCLIP Zero-Shot":
            st.markdown(
                f'<div class="card">'
                f'<div class="eyebrow">OpenCLIP · {result.clip_model_id}</div>'
                f'{render_bars(result.clip_top5, "s-fill-clip")}'
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="card">'
                f'<div class="eyebrow">{result.backbone_id} (separate scale; omits mango)</div>'
                f'{render_bars(result.timm_top5, "s-fill-timm")}'
                f"</div>",
                unsafe_allow_html=True,
            )

        st.caption("Ask Evidence Assistant:")
        qcols = st.columns(3)
        inline_q: Optional[str] = None
        for idx, q in enumerate(["Why this label?", "Where is Grad-CAM?", "Can I trust it?"]):
            if qcols[idx].button(q, key=f"iq_{filename}_{idx}", use_container_width=True):
                inline_q = q
        if inline_q:
            ans, lbadge = answer_question(inline_q, result, trained_metrics, shortcut_metrics, llm_provider, api_key)
            st.session_state["last_inline"] = (inline_q, ans, lbadge)
        if st.session_state.get("last_inline"):
            lq, lans, lbadge = st.session_state["last_inline"]
            st.markdown(f"**{lq}** · `{lbadge}`\n\n{lans}")

    with st.expander(f"Diagnostic JSON report — {filename}"):
        payload = json.dumps(result.to_json_dict(), indent=2)
        st.code(payload, language="json")
        st.download_button(
            "Download diagnostic JSON",
            data=payload,
            file_name=f"{Path(filename).stem}_report.json",
            mime="application/json",
            key=f"dl_{filename}_{result.latency.total_ms}",
        )


def render_audit_tab(
    trained_metrics: Optional[dict],
    comparison_metrics: Optional[dict],
    shortcut_metrics: Optional[dict],
) -> None:
    if trained_metrics:
        d = trained_metrics["domains"]
        r = trained_metrics.get("router", {})
        st.markdown(
            f'<div class="kpi-grid-5">'
            f'<div class="kpi"><div class="kpi-k">Dataset</div><div class="kpi-v">10,499</div></div>'
            f'<div class="kpi"><div class="kpi-k">Router</div><div class="kpi-v">{r.get("test_accuracy", 0)*100:.1f}%</div></div>'
            f'<div class="kpi"><div class="kpi-k">Animals</div><div class="kpi-v">{d["animals"]["test_accuracy"]*100:.1f}%</div></div>'
            f'<div class="kpi"><div class="kpi-k">Fruits</div><div class="kpi-v">{d["fruits"]["test_accuracy"]*100:.1f}%</div></div>'
            f'<div class="kpi"><div class="kpi-k">Roads</div><div class="kpi-v">{d["roads"]["test_accuracy"]*100:.1f}%</div></div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown("#### Winning Trained Models vs Shortcut Baselines")
        rows_html = []
        for dom, stats in d.items():
            sb = stats.get("shortcut_baselines", {})
            best_sc = max(sb.get("metadata_only", 0.0), sb.get("image_size_only", 0.0), sb.get("mean_rgb_only", 0.0))
            ci = stats["test_accuracy_ci95"]
            winner = stats.get("winner", stats.get("model_kind", "linear"))
            rows_html.append(
                f"<tr><td><strong>{dom.title()}</strong></td>"
                f"<td><code>{winner}</code></td>"
                f"<td class='num'>{stats['test_accuracy']*100:.1f}% ({ci[0]*100:.1f}–{ci[1]*100:.1f}%)</td>"
                f"<td class='num'>{stats['test_macro_f1']*100:.1f}%</td>"
                f"<td class='num'>{stats['ece_raw']:.4f} → {stats['ece_calibrated']:.4f}</td>"
                f"<td class='num'>{best_sc*100:.1f}%</td></tr>"
            )
        st.markdown(
            f'<div class="card" style="overflow-x:auto;"><table class="ap-table">'
            f"<thead><tr><th>Domain</th><th>Winner</th><th class='num'>Test Acc (95% CI)</th>"
            f"<th class='num'>Macro F1</th><th class='num'>ECE (Raw → Cal)</th>"
            f"<th class='num'>Best Shortcut</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table></div>",
            unsafe_allow_html=True,
        )

    if comparison_metrics:
        st.markdown("#### 5-Model Benchmark, Confusion Matrix & Per-Class Breakdown")
        pick_dom = st.selectbox("Inspect domain", list(comparison_metrics["domains"].keys()), index=0)
        winner_key = trained_metrics["domains"][pick_dom].get("winner") if trained_metrics else None
        c_rows = []
        for mname, mv in comparison_metrics["domains"][pick_dom].items():
            cls = " class='winner-row'" if mname == winner_key else ""
            c_rows.append(
                f"<tr{cls}><td><code>{mname}</code>{' ★' if mname == winner_key else ''}</td>"
                f"<td><span class='inline-bar-bg'><span class='inline-bar-fg' style='width:{mv['test_accuracy']*100:.1f}%'></span></span>"
                f"{mv['test_accuracy']*100:.1f}%</td>"
                f"<td class='num'>{mv['val_macro_f1']*100:.1f}%</td>"
                f"<td class='num'>{mv['test_macro_f1']*100:.1f}%</td>"
                f"<td class='num'>{mv['ece_calibrated']:.4f}</td>"
                f"<td class='num'>{mv.get('brier', 0):.4f}</td></tr>"
            )
        st.markdown(
            f'<div class="card" style="overflow-x:auto;"><table class="ap-table">'
            f"<thead><tr><th>Candidate</th><th>Test Accuracy</th><th class='num'>Val F1</th>"
            f"<th class='num'>Test F1</th><th class='num'>ECE (Cal)</th><th class='num'>Brier</th></tr></thead>"
            f"<tbody>{''.join(c_rows)}</tbody></table></div>",
            unsafe_allow_html=True,
        )

        if trained_metrics and pick_dom in trained_metrics["domains"]:
            dm = trained_metrics["domains"][pick_dom]
            classes = dm.get("classes", [])
            cm = dm.get("confusion_matrix", [])
            if classes and cm:
                row_max = max(1, max(max(row) for row in cm))
                header = "".join(f"<th class='cm-cell'>{c.replace('_', ' ')}</th>" for c in classes)
                body_rows = []
                for r_idx, row in enumerate(cm):
                    cells = "".join(
                        f"<td class='cm-cell' style='background:rgba(34,211,238,{0.06 + 0.58 * (val / row_max):.2f});'>{val}</td>"
                        for val in row
                    )
                    body_rows.append(f"<tr><th scope='row'>{classes[r_idx].replace('_', ' ')}</th>{cells}</tr>")
                st.markdown(
                    f'<div class="card" style="overflow-x:auto;"><div class="eyebrow">Confusion Matrix · {pick_dom} ({winner_key})</div>'
                    f'<table class="ap-table"><thead><tr><th>Actual \\ Pred</th>{header}</tr></thead>'
                    f"<tbody>{''.join(body_rows)}</tbody></table></div>",
                    unsafe_allow_html=True,
                )

            per_cls = dm.get("per_class", [])
            if per_cls:
                p_rows = "".join(
                    f"<tr><td>{p['class_name'].replace('_', ' ')}</td>"
                    f"<td class='num'>{p['precision']*100:.1f}%</td>"
                    f"<td class='num'>{p['recall']*100:.1f}%</td>"
                    f"<td class='num'>{p['f1']*100:.1f}%</td>"
                    f"<td class='num'>{p['support']}</td></tr>"
                    for p in per_cls
                )
                st.markdown(
                    f'<div class="card" style="overflow-x:auto;"><div class="eyebrow">Per-Class Test Metrics · {pick_dom}</div>'
                    f'<table class="ap-table"><thead><tr><th>Class</th><th class="num">Precision</th>'
                    f'<th class="num">Recall</th><th class="num">F1</th><th class="num">Support</th></tr></thead>'
                    f"<tbody>{p_rows}</tbody></table></div>",
                    unsafe_allow_html=True,
                )

    if trained_metrics:
        shared = trained_metrics["domains"].get("crops", {}).get("shared_species_eval")
        if shared and shared.get("accuracy") is not None:
            st.caption(
                f"Crops shared-species control ({', '.join(shared['shared_species'])}): "
                f"accuracy **{shared['accuracy']*100:.1f}%**, macro F1 **{shared['macro_f1']*100:.1f}%**."
            )
        loco = trained_metrics["domains"].get("roads", {}).get("leave_one_country_out")
        if loco:
            st.markdown("#### Roads Leave-One-Country-Out Generalization")
            l_rows = "".join(
                f"<tr><td>{c}</td>"
                f"<td><span class='inline-bar-bg'><span class='inline-bar-fg' style='width:{info['accuracy']*100:.1f}%'></span></span>"
                f"{info['accuracy']*100:.1f}%</td>"
                f"<td class='num'>{info['n_test']}</td></tr>"
                for c, info in loco.items()
            )
            st.markdown(
                f'<div class="card" style="overflow-x:auto;"><table class="ap-table">'
                f"<thead><tr><th>Held-out Source</th><th>Accuracy</th><th class='num'>n</th></tr></thead>"
                f"<tbody>{l_rows}</tbody></table></div>",
                unsafe_allow_html=True,
            )

    if shortcut_metrics:
        st.markdown("#### Mandatory Shortcut Baselines")
        s_rows = "".join(
            f"<tr><td><strong>{dom.title()}</strong></td>"
            f"<td class='num'>{v['chance_accuracy']*100:.1f}%</td>"
            f"<td class='num'>{v['metadata_only']['accuracy']*100:.1f}%</td>"
            f"<td class='num'>{v['image_size_only']['accuracy']*100:.1f}%</td>"
            f"<td class='num'>{v['mean_rgb_only']['accuracy']*100:.1f}%</td></tr>"
            for dom, v in shortcut_metrics["domains"].items()
        )
        st.markdown(
            f'<div class="card" style="overflow-x:auto;"><table class="ap-table">'
            f"<thead><tr><th>Domain</th><th class='num'>Chance</th><th class='num'>Metadata</th>"
            f"<th class='num'>Image Size</th><th class='num'>Mean RGB</th></tr></thead>"
            f"<tbody>{s_rows}</tbody></table></div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="card">'
        '<div class="eyebrow">Free Hosting · Streamlit Community Cloud</div>'
        "<p style='margin:0.2rem 0 0 0;color:#CBD5E1;font-size:0.9rem;'>"
        "Open <strong>share.streamlit.io</strong> → New app → repo <code>chetx27/sic-project</code>, "
        "branch <code>main</code>, main file <code>app.py</code> → <strong>Deploy</strong>.</p></div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    device = get_best_device()
    dev_text = device_label(device)
    trained_metrics = load_json(TRAINED_METRICS_JSON)
    comparison_metrics = load_json(COMPARISON_JSON)
    shortcut_metrics = load_json(SHORTCUT_JSON)

    # IMPORTANT: Never auto-load or auto-run models until the user uploads/clicks!
    if "selected_sample" not in st.session_state:
        st.session_state["selected_sample"] = None
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "active_result" not in st.session_state:
        st.session_state["active_result"] = None

    with st.sidebar:
        st.markdown("### Models")
        clip_label = st.selectbox("OpenCLIP Zero-Shot", list(OPENCLIP_CHOICES.keys()), index=0)
        clip_model_name, clip_pretrained = OPENCLIP_CHOICES[clip_label]
        backbone_label = st.selectbox("Grad-CAM Backbone", list(BACKBONE_CHOICES.keys()), index=0)
        backbone_id, input_size = BACKBONE_CHOICES[backbone_label]
        domain_mode = st.selectbox("Label Scope", list(DOMAIN_LABELS.keys()), index=0)
        custom_raw = st.text_input("Custom Labels", placeholder="dragonfruit, avocado, kiwi")
        custom_labels = [x.strip() for x in custom_raw.split(",") if x.strip()]

        st.markdown("### Explainability")
        enable_gradcam = st.toggle("Grad-CAM overlay", value=True)
        colormap_name = st.selectbox("Colormap", list(COLORMAPS.keys()), index=0)
        cam_alpha = st.slider("Opacity", 0.10, 0.85, 0.45, 0.05)

        st.markdown("### Evidence Assistant")
        llm_provider = st.selectbox("Assistant Mode", ["Local (No API Key)", "Gemini", "OpenAI", "Groq"], index=0)
        api_key = ""
        if llm_provider != "Local (No API Key)":
            api_key = st.text_input(f"{llm_provider} API Key (session only)", type="password")

        st.markdown("---")
        st.caption("Models load only when you upload an image or click a sample. Roads & crops outputs are automated estimates.")

    probe_count = len(list((PROJECT_ROOT / "models" / "classifiers").glob("*.npz")))
    model_state_chip = "Idle · waiting for image" if st.session_state["active_result"] is None else "Model ready"
    st.markdown(
        f'<div class="studio-hero">'
        f'<div class="brand-row">'
        f'<div class="brand-mark">A</div>'
        f'<div><h1 class="studio-title">Aperture Vision</h1>'
        f'<p class="studio-sub">PyTorch ConvNeXt · OpenCLIP · Fusion MLP/Linear · Grad-CAM · Evidence Assistant</p></div>'
        f"</div>"
        f'<div class="chip-row">'
        f'<span class="chip chip-live">● {dev_text}</span>'
        f'<span class="chip">{probe_count} trained models</span>'
        f'<span class="chip">{model_state_chip}</span>'
        f"</div></div>",
        unsafe_allow_html=True,
    )

    tab_studio, tab_agent, tab_audit, tab_batch = st.tabs(
        ["Studio", "Evidence Assistant", "Model Audit", "Batch"]
    )

    with tab_studio:
        up_col, cam_col = st.columns([1.55, 0.45], vertical_alignment="center")
        with up_col:
            uploaded = st.file_uploader(
                "Drop an image to inspect (JPEG, PNG, WEBP, BMP)",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
                label_visibility="collapsed",
            )
        with cam_col:
            use_cam = st.toggle("Webcam capture", value=False)
            cam_photo = st.camera_input("Camera", label_visibility="collapsed") if use_cam else None

        active_name: Optional[str] = None
        active_bytes: Optional[bytes] = None
        if uploaded is not None:
            active_name = uploaded.name
            active_bytes = uploaded.getvalue()
        elif cam_photo is not None:
            active_name = "webcam_capture.jpg"
            active_bytes = cam_photo.getvalue()
        elif st.session_state.get("selected_sample"):
            sl, sp = st.session_state["selected_sample"]
            p = Path(sp)
            if p.exists():
                active_name = f"{sl.lower().replace(' ', '_')}{p.suffix}"
                active_bytes = p.read_bytes()

        if active_bytes is None or active_name is None:
            clicked = render_ready_landing(trained_metrics)
            if clicked:
                st.session_state["selected_sample"] = clicked
                st.session_state["last_inline"] = None
                st.rerun()
        else:
            top_bar_l, top_bar_r = st.columns([3.0, 1.0], vertical_alignment="center")
            top_bar_l.markdown(f"#### Active image: `{active_name}`")
            if st.session_state.get("selected_sample") and uploaded is None and cam_photo is None:
                if top_bar_r.button("← Back to samples", key="clear_sample", use_container_width=True):
                    st.session_state["selected_sample"] = None
                    st.session_state["cached_run"] = None
                    st.session_state["last_inline"] = None
                    st.session_state["active_result"] = None
                    st.rerun()

            run_key = (
                active_name, len(active_bytes), backbone_id, clip_model_name,
                domain_mode, custom_raw, enable_gradcam, colormap_name, cam_alpha,
            )
            cached_run = st.session_state.get("cached_run")
            if cached_run and cached_run[0] == run_key:
                _, result, overlay, cropped = cached_run
            else:
                with st.spinner("Loading models & analyzing image…"):
                    timm_b = cached_timm(backbone_id, device)
                    clip_b = cached_openclip(clip_model_name, clip_pretrained, device)
                    probes = cached_probes()
                    result, overlay, cropped = classify_image(
                        image=Image.open(io.BytesIO(active_bytes)),
                        timm_bundle=timm_b,
                        clip_bundle=clip_b,
                        backbone_id=backbone_id,
                        input_size=input_size,
                        domain_mode=domain_mode,
                        custom_labels=custom_labels,
                        device=device,
                        enable_gradcam=enable_gradcam,
                        colormap_name=colormap_name,
                        cam_alpha=cam_alpha,
                        clip_model_label=f"{clip_model_name}/{clip_pretrained}",
                        trained_probes=probes,
                    )
                st.session_state["cached_run"] = (run_key, result, overlay, cropped)
            st.session_state["active_result"] = result
            render_studio_result(
                active_name, result, overlay, cropped, trained_metrics, shortcut_metrics, llm_provider, api_key
            )

    with tab_agent:
        active_res: Optional[ClassificationResult] = st.session_state.get("active_result")
        st.caption(
            f"Live LLM via **{llm_provider}** (grounded in JSON evidence)"
            if llm_provider != "Local (No API Key)" and api_key.strip()
            else "Local deterministic assistant — answers from active predictions, Grad-CAM stats, and audit metrics."
        )
        qp_cols = st.columns(3)
        chosen_prompt: Optional[str] = None
        for idx, q in enumerate(get_quick_prompts()):
            if qp_cols[idx % 3].button(q, key=f"qp_{idx}", use_container_width=True):
                chosen_prompt = q
        if st.session_state["chat_history"] and st.button("Clear chat", key="clear_chat"):
            st.session_state["chat_history"] = []
            st.rerun()
        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("badge"):
                    st.caption(msg["badge"])
        typed = st.chat_input("Ask about predictions, Grad-CAM, trust, shortcuts, or hosting…")
        user_prompt = typed or chosen_prompt
        if user_prompt:
            st.session_state["chat_history"].append({"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)
            ans, badge = answer_question(user_prompt, active_res, trained_metrics, shortcut_metrics, llm_provider, api_key)
            st.session_state["chat_history"].append({"role": "assistant", "content": ans, "badge": badge})
            with st.chat_message("assistant"):
                st.markdown(ans)
                st.caption(badge)

    with tab_audit:
        render_audit_tab(trained_metrics, comparison_metrics, shortcut_metrics)

    with tab_batch:
        batch_files = st.file_uploader(
            "Upload multiple images for batch scoring",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            accept_multiple_files=True,
            key="batch_uploader",
        )
        if batch_files:
            timm_b = cached_timm(backbone_id, device)
            clip_b = cached_openclip(clip_model_name, clip_pretrained, device)
            probes = cached_probes()
            rows: List[Dict[str, object]] = []
            prog = st.progress(0.0)
            for idx, uf in enumerate(batch_files):
                try:
                    r, _, _ = classify_image(
                        image=Image.open(io.BytesIO(uf.getvalue())),
                        timm_bundle=timm_b,
                        clip_bundle=clip_b,
                        backbone_id=backbone_id,
                        input_size=input_size,
                        domain_mode=domain_mode,
                        custom_labels=custom_labels,
                        device=device,
                        enable_gradcam=False,
                        clip_model_label=f"{clip_model_name}/{clip_pretrained}",
                        trained_probes=probes,
                    )
                    rows.append(
                        {
                            "file": uf.name,
                            "primary": r.primary_label,
                            "primary_pct": round(r.primary_confidence * 100, 1),
                            "openclip": r.clip_top5[0].label,
                            "ood_flag": r.trained_is_ood,
                            "uncertain": r.is_uncertain,
                            "latency_ms": r.latency.total_ms,
                        }
                    )
                except Exception as exc:
                    rows.append(
                        {
                            "file": uf.name,
                            "primary": f"ERROR: {exc}",
                            "primary_pct": 0.0,
                            "openclip": "-",
                            "ood_flag": False,
                            "uncertain": True,
                            "latency_ms": 0.0,
                        }
                    )
                prog.progress((idx + 1) / len(batch_files))

            avg_ms = sum(float(x["latency_ms"]) for x in rows) / max(1, len(rows))
            ood_n = sum(1 for x in rows if x["ood_flag"])
            unc_n = sum(1 for x in rows if x["uncertain"])
            st.markdown(
                f'<div class="kpi-grid">'
                f'<div class="kpi"><div class="kpi-k">Images</div><div class="kpi-v">{len(rows)}</div></div>'
                f'<div class="kpi"><div class="kpi-k">Avg Latency</div><div class="kpi-v">{avg_ms:.0f} ms</div></div>'
                f'<div class="kpi"><div class="kpi-k">Uncertain</div><div class="kpi-v">{unc_n}</div></div>'
                f'<div class="kpi"><div class="kpi-k">OOD Flagged</div><div class="kpi-v">{ood_n}</div></div>'
                f"</div>",
                unsafe_allow_html=True,
            )

            b_html = "".join(
                f"<tr><td>{r['file']}</td><td><strong>{r['primary']}</strong></td>"
                f"<td class='num'>{r['primary_pct']:.1f}%</td>"
                f"<td>{r['openclip']}</td><td class='num'>{r['latency_ms']:.0f} ms</td></tr>"
                for r in rows
            )
            st.markdown(
                f'<div class="card" style="overflow-x:auto;margin-top:1rem;"><table class="ap-table">'
                f"<thead><tr><th>File</th><th>Primary Verdict</th><th class='num'>Confidence</th>"
                f"<th>OpenCLIP</th><th class='num'>Latency</th></tr></thead>"
                f"<tbody>{b_html}</tbody></table></div>",
                unsafe_allow_html=True,
            )
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
            c1, c2 = st.columns(2)
            c1.download_button("Download CSV", buf.getvalue(), "aperture_batch.csv", "text/csv")
            c2.download_button("Download JSON", json.dumps(rows, indent=2), "aperture_batch.json", "application/json")
        else:
            st.info("Drop 2 or more images here to score them in batch and export CSV or JSON. Models stay idle until you upload.")


if __name__ == "__main__":
    main()
