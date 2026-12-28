"""Aperture Vision — Pure-Python Streamlit Studio.

Models load lazily ONLY after the user uploads an image, captures from webcam,
or explicitly clicks a sample button. All HTML interpolations escape user-supplied
strings with html.escape().
"""

from __future__ import annotations

import csv
import hashlib
import html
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
    CAM_METHODS,
    COLORMAPS,
    DOMAIN_LABELS,
    OPENCLIP_CHOICES,
    ClassificationResult,
    classify_image,
    device_label,
    get_best_device,
    load_openclip_bundle,
    load_retrieval_index,
    load_timm_bundle,
    load_trained_probes,
)
from history_store import (
    delete_prediction,
    export_history_csv,
    list_predictions,
    log_prediction,
    update_feedback,
)
from styles import CUSTOM_CSS

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = PROJECT_ROOT / "samples"
MANIFEST_SUMMARY_JSON = PROJECT_ROOT / "data" / "manifest_summary.json"
QUALITY_REPORT_JSON = PROJECT_ROOT / "data" / "dataset_quality_report.json"
SHORTCUT_JSON = PROJECT_ROOT / "data" / "shortcut_baselines.json"
TRAINED_METRICS_JSON = PROJECT_ROOT / "data" / "trained_model_metrics.json"
COMPARISON_JSON = PROJECT_ROOT / "data" / "model_comparison.json"
CNN_BENCHMARK_JSON = PROJECT_ROOT / "data" / "cnn_benchmark.json"
CONTACT_SHEET_IMG = SAMPLES_DIR / "dataset_contact_sheet.jpg"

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


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


@st.cache_resource(show_spinner=False)
def cached_timm(model_name: str, device: str):
    return load_timm_bundle(model_name, device)


@st.cache_resource(show_spinner=False)
def cached_openclip(model_name: str, pretrained: str, device: str):
    return load_openclip_bundle(model_name, pretrained, device)


@st.cache_resource(show_spinner=False)
def cached_probes():
    return load_trained_probes()


@st.cache_resource(show_spinner=False)
def cached_retrieval():
    return load_retrieval_index()


def load_json(path: Path) -> Optional[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def render_bars(items, fill_class: str) -> str:
    return "".join(
        f'<div class="s-row">'
        f'<div class="s-head"><span>{esc(p.label)}</span><span class="s-pct">{p.percentage:.1f}%</span></div>'
        f'<div class="s-track"><div class="{esc(fill_class)}" style="width:{max(1.5, min(100.0, p.percentage)):.1f}%"></div></div>'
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
        rects.append(
            f'<rect x="{i * 10 + 1}" y="{48 - h:.1f}" width="8" height="{h:.1f}" rx="1.5" fill="#67E8F9" fill-opacity="0.78"/>'
        )
    mean_l = int(round(float(lum.mean())))
    rms_c = int(round(float(lum.std())))
    return (
        f'<div class="hist-box">'
        f'<div class="chart-title"><span>Luminance Histogram (24 bins)</span>'
        f'<span>Mean {mean_l}/255 · Contrast {rms_c}</span></div>'
        f'<svg viewBox="0 0 240 50" style="width:100%;height:50px;display:block;" role="img" aria-label="Luminance histogram">'
        f'{"".join(rects)}</svg></div>'
    )


def render_reliability_svg(bins: List[Dict[str, float]], title: str) -> str:
    """Render a real calibration reliability diagram (accuracy vs avg confidence)."""
    if not bins:
        return ""
    w, h, pad = 260, 180, 28
    plot_w, plot_h = w - 2 * pad, h - 2 * pad
    elems = [
        f'<line x1="{pad}" y1="{h - pad}" x2="{w - pad}" y2="{pad}" stroke="#64748B" stroke-dasharray="4 3" stroke-width="1"/>'
    ]
    pts = []
    for b in bins:
        if b.get("count", 0) <= 0:
            continue
        cx = pad + float(b["avg_confidence"]) * plot_w
        cy = (h - pad) - float(b["accuracy"]) * plot_h
        r = min(7.0, max(2.8, 2.0 + (b["count"] ** 0.35)))
        elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#22D3EE" fill-opacity="0.88"/>')
        pts.append(f"{cx:.1f},{cy:.1f}")
    if len(pts) >= 2:
        elems.insert(1, f'<polyline fill="none" stroke="#67E8F9" stroke-width="1.6" points="{" ".join(pts)}"/>')
    return (
        f'<div class="chart-box">'
        f'<div class="chart-title"><span>{esc(title)}</span><span>Diagonal = ideal</span></div>'
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:190px;display:block;" role="img" aria-label="Reliability diagram">'
        f'<rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" fill="none" stroke="rgba(255,255,255,0.12)"/>'
        f'{"".join(elems)}'
        f'<text x="{w / 2}" y="{h - 6}" fill="#94A3B8" font-size="9" text-anchor="middle">Mean predicted confidence</text>'
        f'<text x="10" y="{h / 2}" fill="#94A3B8" font-size="9" text-anchor="middle" transform="rotate(-90 10 {h / 2})">Accuracy</text>'
        f"</svg></div>"
    )


def render_risk_coverage_svg(curve: List[Dict[str, float]], title: str) -> str:
    """Render a real risk-coverage curve (error rate vs coverage)."""
    if not curve:
        return ""
    w, h, pad = 260, 180, 28
    plot_w, plot_h = w - 2 * pad, h - 2 * pad
    max_err = max(0.05, max(float(p["error_rate"]) for p in curve))
    pts = []
    for p in curve:
        cx = pad + float(p["coverage"]) * plot_w
        cy = (h - pad) - (float(p["error_rate"]) / max_err) * plot_h
        pts.append(f"{cx:.1f},{cy:.1f}")
    return (
        f'<div class="chart-box">'
        f'<div class="chart-title"><span>{esc(title)}</span><span>Max err {max_err * 100:.1f}%</span></div>'
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:190px;display:block;" role="img" aria-label="Risk-coverage curve">'
        f'<rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" fill="none" stroke="rgba(255,255,255,0.12)"/>'
        f'<polyline fill="none" stroke="#F59E0B" stroke-width="2" points="{" ".join(pts)}"/>'
        f'<text x="{w / 2}" y="{h - 6}" fill="#94A3B8" font-size="9" text-anchor="middle">Coverage fraction</text>'
        f'<text x="10" y="{h / 2}" fill="#94A3B8" font-size="9" text-anchor="middle" transform="rotate(-90 10 {h / 2})">Error rate</text>'
        f"</svg></div>"
    )


def render_class_bar_svg(counts: Dict[str, int], title: str) -> str:
    """Render class-count bars directly from dataset quality report."""
    items = sorted(counts.items())
    if not items:
        return ""
    mx = max(1, max(v for _, v in items))
    row_h = 22
    h = len(items) * row_h + 10
    rows = []
    for i, (lbl, cnt) in enumerate(items):
        y = 6 + i * row_h
        bw = max(3.0, (cnt / mx) * 190.0)
        rows.append(
            f'<text x="0" y="{y + 13}" fill="#CBD5E1" font-size="10">{esc(lbl)}</text>'
            f'<rect x="115" y="{y + 3}" width="{bw:.1f}" height="12" rx="3" fill="#22D3EE" fill-opacity="0.82"/>'
            f'<text x="{122 + bw:.1f}" y="{y + 13}" fill="#94A3B8" font-size="10">{cnt}</text>'
        )
    return (
        f'<div class="chart-box">'
        f'<div class="chart-title"><span>{esc(title)}</span><span>Max {mx}</span></div>'
        f'<svg viewBox="0 0 360 {h}" style="width:100%;height:{min(320, h)}px;display:block;" role="img" aria-label="Class counts">'
        f'{"".join(rows)}</svg></div>'
    )


def render_ready_landing(trained_metrics: Optional[dict]) -> Optional[Tuple[str, str]]:
    """Rich landing overview shown before any image is uploaded (zero model loading)."""
    st.markdown("#### Try a real sample (loads model on click)")
    st.caption("Note: the 5 quick-preview JPEGs come from the repository's `train` split (see Dataset Explorer → Sample Provenance). Upload your own photo for true out-of-sample testing.")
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
            meta = esc(subtitle)
            pill_cls = "pill-info"
            pill_txt = "Ready"
            if trained_metrics and key in trained_metrics.get("domains", {}):
                dm = trained_metrics["domains"][key]
                acc_str = f"{dm['test_accuracy'] * 100:.1f}%"
                winner = esc(dm.get("winner", dm.get("model_kind", "probe")))
                meta = f"{esc(subtitle)}<br/>Winner: <code>{winner}</code> · ECE {dm['ece_calibrated']:.4f}"
                if key in ("roads", "crops"):
                    pill_cls = "pill-warn"
                    pill_txt = "Shortcut risk"
                else:
                    pill_cls = "pill-ok"
                    pill_txt = "Strong split"
            st.markdown(
                f'<div class="domain-card" style="margin-top:0.5rem;">'
                f'<div class="domain-acc">{esc(acc_str)}</div>'
                f'<div class="domain-name">{esc(title)}</div>'
                f'<div class="domain-meta">{meta}</div>'
                f'<span class="{pill_cls}" style="margin-top:0.6rem;">{esc(pill_txt)}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:1.25rem;'></div>", unsafe_allow_html=True)
    a1, a2, a3 = st.columns(3, gap="medium")
    cards = [
        ("01 · FUSION", "Dual-Backbone Scoring", "Combines OpenCLIP ViT-B-32 semantics (512-d) with ConvNeXt-Base textures (1024-d) and selects each domain's winner by validation macro-F1."),
        ("02 · ATTRIBUTION", "Grad-CAM & Grad-CAM++", "Real activation overlays on ConvNeXt's final convolutional stage with target-class picker and nearest training-split retrieval neighbors."),
        ("03 · GOVERNANCE", "Audited & Honest", "Temperature scaling, 99th-percentile cosine OOD checks, 5-CNN benchmark, perceptual duplicate audit, and explicit non-diagnostic caveats."),
    ]
    for col, (num, title, desc) in zip((a1, a2, a3), cards):
        col.markdown(
            f'<div class="step-card">'
            f'<div class="step-num">{esc(num)}</div>'
            f'<div class="step-title">{esc(title)}</div>'
            f'<p class="step-desc">{esc(desc)}</p>'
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
    cam_tgt = result.cam_target_label or result.timm_top5[0].label

    with col_stage:
        if overlay is not None:
            view = st.radio(
                f"View {filename}",
                ["Side by Side", f"{result.cam_method}", "Input RGB"],
                horizontal=True,
                key=f"view_{filename}_{result.backbone_id}_{result.cam_method}_{cam_tgt}",
                label_visibility="collapsed",
            )
            if view == "Side by Side":
                c1, c2 = st.columns(2, gap="small")
                c1.image(cropped_rgb, caption="Input RGB (center-cropped)", use_container_width=True)
                c2.image(overlay, caption=f"{result.cam_method} · {cam_tgt}", use_container_width=True)
            elif view == result.cam_method:
                st.image(overlay, caption=f"{result.cam_method} · {cam_tgt} (timm backbone activation)", use_container_width=True)
            else:
                st.image(cropped_rgb, caption="Preprocessed RGB input", use_container_width=True)
        else:
            st.image(cropped_rgb, caption="Preprocessed RGB input", use_container_width=True)
            if result.gradcam_error:
                st.warning(f"{result.cam_method} unavailable: {result.gradcam_error}")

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
            f'<div class="kpi"><div class="kpi-k">{esc(result.cam_method)}</div><div class="kpi-v">{lat.gradcam_ms:.0f} ms</div></div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.markdown(render_luminance_histogram_svg(cropped_rgb), unsafe_allow_html=True)

        if result.neighbors:
            st.markdown("##### Nearest Training Examples (OpenCLIP cosine · train split only)")
            n_cols = st.columns(min(5, len(result.neighbors)), gap="small")
            for idx, nb in enumerate(result.neighbors[:5]):
                with n_cols[idx]:
                    if nb.exists_locally:
                        st.image(str(PROJECT_ROOT / nb.path), use_container_width=True)
                    st.markdown(
                        f'<div class="neighbor-card">'
                        f'<span class="neighbor-sim">{nb.similarity:.3f}</span><br/>'
                        f'<strong>{esc(nb.label)}</strong><br/>'
                        f'<span style="color:#94A3B8;">{esc(nb.domain)} · {esc(nb.source)}</span>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )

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
            f'<div class="eyebrow">{esc(result.primary_source)} · {esc(result.domain_mode)}</div>'
            f'<div class="verdict">{esc(result.primary_label.title())}</div>'
            f'<div class="meta-line">{result.primary_confidence * 100:.1f}% · Entropy {result.clip_entropy_norm:.2f} · Total {result.latency.total_ms:.0f} ms</div>'
            f"{badge}{ood_pill}"
            f"</div>",
            unsafe_allow_html=True,
        )

        if st.button("Save run to History & Feedback queue", key=f"save_hist_{filename}_{result.image_sha256}", use_container_width=True):
            row_id = log_prediction(
                filename=filename,
                image_sha256=result.image_sha256 or "",
                primary_label=result.primary_label,
                primary_confidence=result.primary_confidence,
                primary_source=result.primary_source,
                clip_top1=result.clip_top5[0].label if result.clip_top5 else None,
                timm_top1=result.timm_top5[0].label if result.timm_top5 else None,
                trained_domain=result.trained_domain,
                ood_distance=result.trained_ood_distance,
                is_ood=result.trained_is_ood,
                is_uncertain=result.is_uncertain,
                latency_ms=result.latency.total_ms,
                backbone_id=result.backbone_id,
            )
            st.success(f"Saved as History #{row_id}. Review or correct it in the History & Batch tab.")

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
            warn = f'<div class="pill-warn">{esc(result.trained_warning)}</div>' if result.trained_warning else ""
            ood_txt = f"{result.trained_ood_distance:.3f}" if result.trained_ood_distance is not None else "n/a"
            st.markdown(
                f'<div class="card">'
                f'<div class="eyebrow">Calibrated {esc(result.trained_domain)}{esc(win_tag)} · OOD dist {esc(ood_txt)}</div>'
                f'{render_bars(result.trained_top5, "s-fill-probe")}{warn}'
                f"</div>",
                unsafe_allow_html=True,
            )
        elif chosen == "OpenCLIP Zero-Shot":
            st.markdown(
                f'<div class="card">'
                f'<div class="eyebrow">OpenCLIP · {esc(result.clip_model_id)}</div>'
                f'{render_bars(result.clip_top5, "s-fill-clip")}'
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="card">'
                f'<div class="eyebrow">{esc(result.backbone_id)} (separate scale; omits mango)</div>'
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
        inline_map: Dict[str, Tuple[str, str, str]] = st.session_state.setdefault("inline_by_image", {})
        img_key = result.image_sha256 or filename
        if inline_q:
            ans, lbadge = answer_question(inline_q, result, trained_metrics, shortcut_metrics, llm_provider, api_key)
            inline_map[img_key] = (inline_q, ans, lbadge)
        if img_key in inline_map:
            lq, lans, lbadge = inline_map[img_key]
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


def render_dataset_explorer_tab(quality: Optional[dict], manifest_summary: Optional[dict]) -> None:
    if not quality:
        st.warning("`data/dataset_quality_report.json` not found. Run `.venv/bin/python scripts/audit_dataset.py` to generate it.")
        return

    tot = quality["totals"]
    num_classes = sum(d["num_classes"] for d in quality["domains"].values())
    st.markdown(
        f'<div class="kpi-grid-5">'
        f'<div class="kpi"><div class="kpi-k">Images</div><div class="kpi-v">{tot["manifest_images"]:,}</div></div>'
        f'<div class="kpi"><div class="kpi-k">Classes</div><div class="kpi-v">{num_classes}</div></div>'
        f'<div class="kpi"><div class="kpi-k">Corrupt</div><div class="kpi-v">{tot["corrupted_or_missing"]}</div></div>'
        f'<div class="kpi"><div class="kpi-k">Cross-Split Near-Dup</div><div class="kpi-v">{tot["near_dup_cross_split"]}</div></div>'
        f'<div class="kpi"><div class="kpi-k">Under 128px</div><div class="kpi-v">{tot["small_images_under_128px"]}</div></div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    if tot["near_dup_cross_split"] > 0:
        st.markdown(
            f'<div class="note-banner"><strong>Perceptual Leakage Finding:</strong> '
            f'64-bit dHash (≤2 bits, RGB MAD ≤2.0) detected <strong>{tot["near_dup_cross_split"]} cross-split near-duplicate pairs</strong> '
            f'and <strong>{tot["near_dup_same_split"]} same-split pairs</strong> (0 cross-class, 0 exact SHA-256 duplicates). '
            f'See <code>DATASET_AUDIT.md</code> for remediation before citing final generalization accuracy.</div>',
            unsafe_allow_html=True,
        )

    dom_list = list(quality["domains"].keys())
    pick_dom = st.selectbox("Inspect domain quality", dom_list, index=0, key="de_dom")
    ds = quality["domains"][pick_dom]
    c1, c2 = st.columns([1.05, 0.95], gap="large")
    with c1:
        st.markdown(render_class_bar_svg(ds["class_counts"], f"Class Counts · {pick_dom.title()} (imbalance {ds['imbalance_ratio']}×)"), unsafe_allow_html=True)
    with c2:
        ws, hs, kb = ds["width_stats"], ds["height_stats"], ds["file_kb_stats"]
        st.markdown(
            f'<div class="card">'
            f'<div class="eyebrow">Dimensions & File Size · {esc(pick_dom)}</div>'
            f'<table class="ap-table"><thead><tr><th>Metric</th><th class="num">Min</th><th class="num">Median</th><th class="num">P95</th><th class="num">Max</th></tr></thead>'
            f"<tbody>"
            f'<tr><td>Width (px)</td><td class="num">{ws["min"]:.0f}</td><td class="num">{ws["p50"]:.0f}</td><td class="num">{ws["p95"]:.0f}</td><td class="num">{ws["max"]:.0f}</td></tr>'
            f'<tr><td>Height (px)</td><td class="num">{hs["min"]:.0f}</td><td class="num">{hs["p50"]:.0f}</td><td class="num">{hs["p95"]:.0f}</td><td class="num">{hs["max"]:.0f}</td></tr>'
            f'<tr><td>Size (KB)</td><td class="num">{kb["min"]:.1f}</td><td class="num">{kb["p50"]:.1f}</td><td class="num">{kb["p95"]:.1f}</td><td class="num">{kb["max"]:.1f}</td></tr>'
            f"</tbody></table></div>",
            unsafe_allow_html=True,
        )
        fmt_str = ", ".join(f"{k}: {v}" for k, v in quality["formats"].items())
        mode_str = ", ".join(f"{k}: {v}" for k, v in quality["color_modes"].items())
        st.caption(f"Formats across full dataset: `{fmt_str}` · Color modes: `{mode_str}` · Manifest SHA-256: `{quality['manifest_sha256'][:16]}…`")

    # Licences & Provenance
    lic_rows = "".join(
        f"<tr><td>{esc(lic)}</td><td class='num'>{cnt:,}</td></tr>"
        for lic, cnt in sorted(quality["licences"].items(), key=lambda kv: -kv[1])
    )
    st.markdown(
        f'<div class="card" style="overflow-x:auto;"><div class="eyebrow">Dataset Licences & Verification Status</div>'
        f'<table class="ap-table"><thead><tr><th>Licence Status</th><th class="num">Images</th></tr></thead>'
        f"<tbody>{lic_rows}</tbody></table></div>",
        unsafe_allow_html=True,
    )

    # Shortcut cross-tab table for active domain
    ct_map = {
        "roads": ("Roads Country × Class", quality["shortcuts_crosstabs"]["roads_country_by_class"]),
        "crops": ("Crops Species × Class", quality["shortcuts_crosstabs"]["crops_species_by_class"]),
        "animals": ("Animals Class × Origin Prefix", quality["shortcuts_crosstabs"]["animals_class_by_origin"]),
        "fruits": ("Fruits Class × Resolution Bucket", quality["shortcuts_crosstabs"]["fruits_class_by_size"]),
    }
    if pick_dom in ct_map:
        ct_title, ct_data = ct_map[pick_dom]
        all_cols = sorted({k for v in ct_data.values() for k in v.keys()})
        hdr = "".join(f"<th class='num'>{esc(col)}</th>" for col in all_cols)
        body = "".join(
            f"<tr><td>{esc(rk)}</td>" + "".join(f"<td class='num'>{rv.get(col, 0)}</td>" for col in all_cols) + "</tr>"
            for rk, rv in ct_data.items()
        )
        st.markdown(
            f'<div class="card" style="overflow-x:auto;"><div class="eyebrow">{esc(ct_title)}</div>'
            f'<table class="ap-table"><thead><tr><th>Group</th>{hdr}</tr></thead><tbody>{body}</tbody></table></div>',
            unsafe_allow_html=True,
        )

    # Sample provenance disclosure
    sp_list = quality.get("sample_provenance", [])
    if sp_list:
        sp_rows = "".join(
            f"<tr><td><code>{esc(s['sample_file'])}</code></td>"
            f"<td>{esc(s['matched_manifest_rows'][0]['path']) if s['matched_manifest_rows'] else 'external'}</td>"
            f"<td><code>{esc(s['matched_manifest_rows'][0]['split']) if s['matched_manifest_rows'] else '—'}</code></td></tr>"
            for s in sp_list
        )
        st.markdown(
            f'<div class="card" style="overflow-x:auto;"><div class="eyebrow">Quick-Sample Provenance Audit (all 5 match train split)</div>'
            f'<table class="ap-table"><thead><tr><th>Sample</th><th>Matched Raw File</th><th>Split</th></tr></thead>'
            f"<tbody>{sp_rows}</tbody></table></div>",
            unsafe_allow_html=True,
        )

    if CONTACT_SHEET_IMG.exists():
        st.markdown("#### Visual Contact Sheet (All 19 Classes)")
        st.image(str(CONTACT_SHEET_IMG), caption="Generated by scripts/audit_dataset.py from real class samples.", use_container_width=True)

    st.markdown("#### Reference Class Gallery (Filterable)")
    gal_dom = st.selectbox("Filter reference gallery", ["All"] + sorted(quality["domains"].keys()), index=0, key="gal_dom")
    ref_files = sorted((PROJECT_ROOT / "samples" / "classes").rglob("*.jpg"))
    if gal_dom != "All":
        ref_files = [p for p in ref_files if p.parent.name == gal_dom]
    g_cols = st.columns(5, gap="small")
    for idx, p in enumerate(ref_files):
        with g_cols[idx % 5]:
            st.image(str(p), caption=f"{p.parent.name} / {p.stem}", use_container_width=True)


def render_model_intelligence_tab(
    manifest_summary: Optional[dict],
    trained_metrics: Optional[dict],
    comparison_metrics: Optional[dict],
    shortcut_metrics: Optional[dict],
    cnn_benchmark: Optional[dict],
) -> None:
    total_imgs = f"{manifest_summary['total_images']:,}" if manifest_summary else "—"
    if trained_metrics:
        d = trained_metrics["domains"]
        r = trained_metrics.get("router", {})
        st.markdown(
            f'<div class="kpi-grid-5">'
            f'<div class="kpi"><div class="kpi-k">Dataset</div><div class="kpi-v">{esc(total_imgs)}</div></div>'
            f'<div class="kpi"><div class="kpi-k">Router</div><div class="kpi-v">{r.get("test_accuracy", 0) * 100:.1f}%</div></div>'
            f'<div class="kpi"><div class="kpi-k">Animals</div><div class="kpi-v">{d["animals"]["test_accuracy"] * 100:.1f}%</div></div>'
            f'<div class="kpi"><div class="kpi-k">Fruits</div><div class="kpi-v">{d["fruits"]["test_accuracy"] * 100:.1f}%</div></div>'
            f'<div class="kpi"><div class="kpi-k">Roads</div><div class="kpi-v">{d["roads"]["test_accuracy"] * 100:.1f}%</div></div>'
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
                f"<tr><td><strong>{esc(dom.title())}</strong></td>"
                f"<td><code>{esc(winner)}</code></td>"
                f"<td class='num'>{stats['test_accuracy'] * 100:.1f}% ({ci[0] * 100:.1f}–{ci[1] * 100:.1f}%)</td>"
                f"<td class='num'>{stats['test_macro_f1'] * 100:.1f}%</td>"
                f"<td class='num'>{stats['ece_raw']:.4f} → {stats['ece_calibrated']:.4f}</td>"
                f"<td class='num'>{best_sc * 100:.1f}%</td></tr>"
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
        st.markdown("#### Domain Arena, Calibration & Confusion Matrix")
        pick_dom = st.selectbox("Inspect domain", list(comparison_metrics["domains"].keys()), index=0, key="mi_dom")
        winner_key = trained_metrics["domains"][pick_dom].get("winner") if trained_metrics else None
        c_rows = []
        for mname, mv in comparison_metrics["domains"][pick_dom].items():
            cls = " class='winner-row'" if mname == winner_key else ""
            star = " ★" if mname == winner_key else ""
            c_rows.append(
                f"<tr{cls}><td><code>{esc(mname)}</code>{star}</td>"
                f"<td><span class='inline-bar-bg'><span class='inline-bar-fg' style='width:{mv['test_accuracy'] * 100:.1f}%'></span></span>"
                f"{mv['test_accuracy'] * 100:.1f}%</td>"
                f"<td class='num'>{mv['val_macro_f1'] * 100:.1f}%</td>"
                f"<td class='num'>{mv['test_macro_f1'] * 100:.1f}%</td>"
                f"<td class='num'>{mv['ece_calibrated']:.4f}</td>"
                f"<td class='num'>{mv.get('brier', 0):.4f}</td></tr>"
            )
        st.markdown(
            f'<div class="card" style="overflow-x:auto;"><div class="eyebrow">CLIP / ConvNeXt / Fusion Candidates · {esc(pick_dom)}</div>'
            f'<table class="ap-table"><thead><tr><th>Candidate</th><th>Test Accuracy</th><th class="num">Val F1</th>'
            f'<th class="num">Test F1</th><th class="num">ECE (Cal)</th><th class="num">Brier</th></tr></thead>'
            f"<tbody>{''.join(c_rows)}</tbody></table></div>",
            unsafe_allow_html=True,
        )

        if cnn_benchmark and pick_dom in cnn_benchmark.get("domains", {}):
            b_rows = []
            for bid, bv in cnn_benchmark["domains"][pick_dom].items():
                auc = f"{bv['roc_auc']:.4f}" if bv.get("roc_auc") is not None else "n/a"
                b_rows.append(
                    f"<tr><td><strong>{esc(bv['label'])}</strong><br/><span style='color:#94A3B8;font-size:0.75rem;'>{bv['params']/1e6:.1f}M · {bv['fp32_size_mb']:.1f} MB</span></td>"
                    f"<td><span class='inline-bar-bg'><span class='inline-bar-fg' style='width:{bv['test_accuracy'] * 100:.1f}%'></span></span>"
                    f"{bv['test_accuracy'] * 100:.1f}%</td>"
                    f"<td class='num'>{bv['test_macro_f1'] * 100:.1f}%</td>"
                    f"<td class='num'>{bv['weighted_f1'] * 100:.1f}%</td>"
                    f"<td class='num'>{esc(auc)}</td>"
                    f"<td class='num'>{bv['ece_calibrated']:.4f}</td>"
                    f"<td class='num'>{bv['device_latency_ms']:.1f} / {bv['cpu_latency_ms']:.1f} ms</td></tr>"
                )
            st.markdown(
                f'<div class="card" style="overflow-x:auto;"><div class="eyebrow">5-CNN Transfer Benchmark (PyTorch/timm frozen features · {esc(pick_dom)})</div>'
                f'<table class="ap-table"><thead><tr><th>Backbone</th><th>Test Acc</th><th class="num">Macro F1</th>'
                f'<th class="num">Wtd F1</th><th class="num">ROC-AUC</th><th class="num">ECE (Cal)</th>'
                f'<th class="num">{esc(cnn_benchmark.get("device_used","dev").upper())} / CPU</th></tr></thead>'
                f"<tbody>{''.join(b_rows)}</tbody></table></div>",
                unsafe_allow_html=True,
            )
        else:
            st.caption("Classic 5-CNN benchmark (`data/cnn_benchmark.json`) not generated yet. Run `.venv/bin/python scripts/benchmark_cnns.py`.")

        if trained_metrics and pick_dom in trained_metrics["domains"]:
            dm = trained_metrics["domains"][pick_dom]
            s1, s2 = st.columns(2, gap="medium")
            with s1:
                st.markdown(render_reliability_svg(dm.get("reliability_bins", []), f"Reliability Diagram · {pick_dom}"), unsafe_allow_html=True)
            with s2:
                st.markdown(render_risk_coverage_svg(dm.get("risk_coverage", []), f"Risk-Coverage Curve · {pick_dom}"), unsafe_allow_html=True)

            classes = dm.get("classes", [])
            cm = dm.get("confusion_matrix", [])
            if classes and cm:
                row_max = max(1, max(max(row) for row in cm))
                header = "".join(f"<th class='cm-cell'>{esc(c.replace('_', ' '))}</th>" for c in classes)
                body_rows = []
                for r_idx, row in enumerate(cm):
                    cells = "".join(
                        f"<td class='cm-cell' style='background:rgba(34,211,238,{0.06 + 0.58 * (val / row_max):.2f});'>{val}</td>"
                        for val in row
                    )
                    body_rows.append(f"<tr><th scope='row'>{esc(classes[r_idx].replace('_', ' '))}</th>{cells}</tr>")
                st.markdown(
                    f'<div class="card" style="overflow-x:auto;"><div class="eyebrow">Confusion Matrix · {esc(pick_dom)} ({esc(winner_key)})</div>'
                    f'<table class="ap-table"><thead><tr><th>Actual \\ Pred</th>{header}</tr></thead>'
                    f"<tbody>{''.join(body_rows)}</tbody></table></div>",
                    unsafe_allow_html=True,
                )

            per_cls = dm.get("per_class", [])
            if per_cls:
                p_rows = "".join(
                    f"<tr><td>{esc(p['class_name'].replace('_', ' '))}</td>"
                    f"<td class='num'>{p['precision'] * 100:.1f}%</td>"
                    f"<td class='num'>{p['recall'] * 100:.1f}%</td>"
                    f"<td class='num'>{p['f1'] * 100:.1f}%</td>"
                    f"<td class='num'>{p['support']}</td></tr>"
                    for p in per_cls
                )
                st.markdown(
                    f'<div class="card" style="overflow-x:auto;"><div class="eyebrow">Per-Class Test Metrics · {esc(pick_dom)}</div>'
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
                f"accuracy **{shared['accuracy'] * 100:.1f}%**, macro F1 **{shared['macro_f1'] * 100:.1f}%** "
                "(note: evaluated with linear head in winning feature space; see `MODEL_AUDIT.md`)."
            )
        loco = trained_metrics["domains"].get("roads", {}).get("leave_one_country_out")
        if loco:
            st.markdown("#### Roads Leave-One-Country-Out Generalization")
            l_rows = "".join(
                f"<tr><td>{esc(c)}</td>"
                f"<td><span class='inline-bar-bg'><span class='inline-bar-fg' style='width:{info['accuracy'] * 100:.1f}%'></span></span>"
                f"{info['accuracy'] * 100:.1f}%</td>"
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
            f"<tr><td><strong>{esc(dom.title())}</strong></td>"
            f"<td class='num'>{v['chance_accuracy'] * 100:.1f}%</td>"
            f"<td class='num'>{v['metadata_only']['accuracy'] * 100:.1f}%</td>"
            f"<td class='num'>{v['image_size_only']['accuracy'] * 100:.1f}%</td>"
            f"<td class='num'>{v['mean_rgb_only']['accuracy'] * 100:.1f}%</td></tr>"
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
        '<div class="eyebrow">Deployment Status & Free Hosting</div>'
        "<p style='margin:0.2rem 0 0 0;color:#CBD5E1;font-size:0.9rem;'>"
        "Local weights: <code>models/classifiers/*.npz</code> (~2.0 MB total) + <code>models/retrieval_index.npz</code> (train-only). "
        "Host free on <strong>share.streamlit.io</strong> → repo <code>chetx27/sic-project</code>, branch <code>main</code>, main file <code>app.py</code>. "
        "Roads damage location/extent requires object detection (RDD2022 XML boxes) — not simulated as classification.</p></div>",
        unsafe_allow_html=True,
    )


def render_history_and_batch_tab(
    backbone_id: str,
    input_size: int,
    clip_model_name: str,
    clip_pretrained: str,
    domain_mode: str,
    custom_labels: List[str],
    device: str,
) -> None:
    sub = st.radio("Workspace", ["Prediction History & Feedback", "Batch Scoring"], horizontal=True, label_visibility="collapsed")

    if sub == "Prediction History & Feedback":
        st.caption("Local SQLite log (`data/history.sqlite3`, gitignored). Human corrections are NEVER automatically ingested into training data.")
        f1, f2 = st.columns([2.0, 1.0])
        search = f1.text_input("Search filename, predicted label, or correction", placeholder="e.g. mango, pothole…")
        status_filter = f2.selectbox("Status filter", ["all", "unreviewed", "accepted", "corrected", "rejected", "retrain_candidate"])
        hist_rows = list_predictions(search=search, status_filter=status_filter)

        if not hist_rows:
            st.info("No saved predictions match yet. Analyze an image in **Studio** and click **Save run to History & Feedback queue**.")
        else:
            h_html = "".join(
                f"<tr><td>#{r['id']}</td><td>{esc(r['filename'])}</td>"
                f"<td><strong>{esc(r['primary_label'])}</strong> ({r['primary_confidence'] * 100:.1f}%)</td>"
                f"<td>{esc(r['human_label'] or '—')}</td>"
                f"<td><code>{esc(r['feedback_status'])}</code></td>"
                f"<td class='num'>{esc(str(r['created_at'])[:16].replace('T', ' '))}</td></tr>"
                for r in hist_rows
            )
            st.markdown(
                f'<div class="card" style="overflow-x:auto;"><table class="ap-table">'
                f"<thead><tr><th>ID</th><th>File</th><th>Model Verdict</th><th>Human Label</th><th>Status</th><th class='num'>UTC</th></tr></thead>"
                f"<tbody>{h_html}</tbody></table></div>",
                unsafe_allow_html=True,
            )

            c_dl1, c_dl2 = st.columns(2)
            c_dl1.download_button("Export filtered CSV", export_history_csv(hist_rows), "aperture_history.csv", "text/csv")
            c_dl2.download_button("Export filtered JSON", json.dumps(hist_rows, indent=2), "aperture_history.json", "application/json")

            st.markdown("##### Review or Correct a Record")
            pick_id = st.selectbox("Select record ID", [int(r["id"]) for r in hist_rows])
            selected = next(r for r in hist_rows if int(r["id"]) == pick_id)
            rc1, rc2, rc3 = st.columns(3)
            new_status = rc1.selectbox(
                "Feedback status",
                ["unreviewed", "accepted", "corrected", "rejected", "retrain_candidate"],
                index=["unreviewed", "accepted", "corrected", "rejected", "retrain_candidate"].index(str(selected["feedback_status"])),
            )
            new_label = rc2.text_input("Human-corrected label", value=str(selected["human_label"] or ""))
            new_notes = rc3.text_input("Notes", value=str(selected["notes"] or ""))
            b1, b2 = st.columns(2)
            if b1.button("Save feedback", use_container_width=True):
                update_feedback(pick_id, feedback_status=new_status, human_label=new_label, notes=new_notes)
                st.success(f"Updated record #{pick_id}.")
                st.rerun()
            if b2.button("Delete record", use_container_width=True):
                delete_prediction(pick_id)
                st.rerun()
        return

    # Batch scoring gated behind explicit button so sidebar changes never trigger eager runs
    batch_files = st.file_uploader(
        "Upload multiple images for batch scoring",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        accept_multiple_files=True,
        key="batch_uploader",
    )
    if not batch_files:
        st.info("Drop 2 or more images here, then click **Run batch scoring**. Models stay idle until you click Run.")
        return

    if st.button("Run batch scoring", type="primary", use_container_width=False):
        timm_b = cached_timm(backbone_id, device)
        clip_b = cached_openclip(clip_model_name, clip_pretrained, device)
        probes = cached_probes()
        rows: List[Dict[str, object]] = []
        prog = st.progress(0.0)
        for idx, uf in enumerate(batch_files):
            raw_bytes = uf.getvalue()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            try:
                r, _, _ = classify_image(
                    image=Image.open(io.BytesIO(raw_bytes)),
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
                    image_sha256=sha,
                )
                rows.append(
                    {
                        "file": uf.name,
                        "sha256": sha,
                        "primary": r.primary_label,
                        "primary_pct": round(r.primary_confidence * 100, 1),
                        "source": r.primary_source,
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
                        "sha256": sha,
                        "primary": f"ERROR: {exc}",
                        "primary_pct": 0.0,
                        "source": "error",
                        "openclip": "-",
                        "ood_flag": False,
                        "uncertain": True,
                        "latency_ms": 0.0,
                    }
                )
            prog.progress((idx + 1) / len(batch_files))
        st.session_state["last_batch_rows"] = rows

    rows = st.session_state.get("last_batch_rows")
    if rows:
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
            f"<tr><td>{esc(r['file'])}</td><td><strong>{esc(r['primary'])}</strong></td>"
            f"<td class='num'>{float(r['primary_pct']):.1f}%</td>"
            f"<td>{esc(r['openclip'])}</td><td class='num'>{float(r['latency_ms']):.0f} ms</td></tr>"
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
        c1, c2, c3 = st.columns(3)
        c1.download_button("Download CSV", buf.getvalue(), "aperture_batch.csv", "text/csv")
        c2.download_button("Download JSON", json.dumps(rows, indent=2), "aperture_batch.json", "application/json")
        if c3.button("Log batch to History", use_container_width=True):
            for r in rows:
                if r["source"] != "error":
                    log_prediction(
                        filename=str(r["file"]),
                        image_sha256=str(r["sha256"]),
                        primary_label=str(r["primary"]),
                        primary_confidence=float(r["primary_pct"]) / 100.0,
                        primary_source=str(r["source"]),
                        clip_top1=str(r["openclip"]),
                        is_ood=bool(r["ood_flag"]),
                        is_uncertain=bool(r["uncertain"]),
                        latency_ms=float(r["latency_ms"]),
                        backbone_id=backbone_id,
                    )
            st.success("Logged valid batch entries to History.")


def main() -> None:
    device = get_best_device()
    dev_text = device_label(device)
    manifest_summary = load_json(MANIFEST_SUMMARY_JSON)
    quality_report = load_json(QUALITY_REPORT_JSON)
    trained_metrics = load_json(TRAINED_METRICS_JSON)
    comparison_metrics = load_json(COMPARISON_JSON)
    shortcut_metrics = load_json(SHORTCUT_JSON)
    cnn_benchmark = load_json(CNN_BENCHMARK_JSON)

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
        backbone_label = st.selectbox("Attribution Backbone", list(BACKBONE_CHOICES.keys()), index=0)
        backbone_id, input_size = BACKBONE_CHOICES[backbone_label]
        domain_mode = st.selectbox("Label Scope", list(DOMAIN_LABELS.keys()), index=0)
        custom_raw = st.text_input("Custom Labels", placeholder="dragonfruit, avocado, kiwi")
        custom_labels = [x.strip() for x in custom_raw.split(",") if x.strip()]

        st.markdown("### Explainability")
        enable_gradcam = st.toggle("Attribution overlay", value=True)
        cam_method = st.radio("Method", list(CAM_METHODS), horizontal=True)
        cam_rank_label = st.selectbox("Target timm class rank", ["Top-1", "Top-2", "Top-3", "Top-4", "Top-5"], index=0)
        cam_target_rank = int(cam_rank_label.split("-")[1]) - 1
        colormap_name = st.selectbox("Colormap", list(COLORMAPS.keys()), index=0)
        cam_alpha = st.slider("Opacity", 0.10, 0.85, 0.45, 0.05)

        st.markdown("### Evidence Assistant")
        llm_provider = st.selectbox("Assistant Mode", ["Local (No API Key)", "Gemini", "OpenAI", "Groq"], index=0)
        api_key = ""
        if llm_provider != "Local (No API Key)":
            api_key = st.text_input(f"{llm_provider} API Key (session only)", type="password")

        st.markdown("---")
        st.caption("Models load only when you upload an image or click a sample. Roads & crops outputs are automated estimates, not professional diagnoses.")

    probe_count = len(list((PROJECT_ROOT / "models" / "classifiers").glob("*.npz")))
    model_state_chip = "Idle · waiting for image" if st.session_state["active_result"] is None else "Model ready"
    st.markdown(
        f'<div class="studio-hero">'
        f'<div class="brand-row">'
        f'<div class="brand-mark">A</div>'
        f'<div><h1 class="studio-title">Aperture Vision</h1>'
        f'<p class="studio-sub">PyTorch ConvNeXt · OpenCLIP · 5-CNN Benchmark · Grad-CAM++ · Retrieval · Feedback Log</p></div>'
        f"</div>"
        f'<div class="chip-row">'
        f'<span class="chip chip-live">● {esc(dev_text)}</span>'
        f'<span class="chip">{probe_count} trained models</span>'
        f'<span class="chip">{esc(model_state_chip)}</span>'
        f"</div></div>",
        unsafe_allow_html=True,
    )

    tab_studio, tab_data, tab_intel, tab_agent, tab_hist = st.tabs(
        ["Studio", "Dataset Explorer", "Model Intelligence", "Evidence Assistant", "History & Batch"]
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
                st.rerun()
        else:
            top_bar_l, top_bar_r = st.columns([3.0, 1.0], vertical_alignment="center")
            top_bar_l.markdown(f"#### Active image: `{active_name}`")
            if st.session_state.get("selected_sample") and uploaded is None and cam_photo is None:
                if top_bar_r.button("← Back to samples", key="clear_sample", use_container_width=True):
                    st.session_state["selected_sample"] = None
                    st.session_state["cached_run"] = None
                    st.session_state["active_result"] = None
                    st.rerun()

            img_sha = hashlib.sha256(active_bytes).hexdigest()
            run_key = (
                active_name, img_sha, backbone_id, clip_model_name,
                domain_mode, custom_raw, enable_gradcam, cam_method,
                cam_target_rank, colormap_name, cam_alpha,
            )
            cached_run = st.session_state.get("cached_run")
            if cached_run and cached_run[0] == run_key:
                _, result, overlay, cropped = cached_run
            else:
                with st.spinner("Loading models & analyzing image…"):
                    timm_b = cached_timm(backbone_id, device)
                    clip_b = cached_openclip(clip_model_name, clip_pretrained, device)
                    probes = cached_probes()
                    ret_b = cached_retrieval()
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
                        cam_method=cam_method,
                        cam_target_rank=cam_target_rank,
                        retrieval_bundle=ret_b,
                        image_sha256=img_sha,
                    )
                st.session_state["cached_run"] = (run_key, result, overlay, cropped)
            st.session_state["active_result"] = result
            render_studio_result(
                active_name, result, overlay, cropped, trained_metrics, shortcut_metrics, llm_provider, api_key
            )

    with tab_data:
        render_dataset_explorer_tab(quality_report, manifest_summary)

    with tab_intel:
        render_model_intelligence_tab(manifest_summary, trained_metrics, comparison_metrics, shortcut_metrics, cnn_benchmark)

    with tab_agent:
        active_res: Optional[ClassificationResult] = st.session_state.get("active_result")
        st.caption(
            f"Live LLM via **{llm_provider}** (grounded in JSON evidence)"
            if llm_provider != "Local (No API Key)" and api_key.strip()
            else "Local deterministic assistant — answers from active predictions, Grad-CAM/++ stats, and audit metrics."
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
        typed = st.chat_input("Ask about predictions, Grad-CAM++, trust, shortcuts, or hosting…")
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

    with tab_hist:
        render_history_and_batch_tab(backbone_id, input_size, clip_model_name, clip_pretrained, domain_mode, custom_labels, device)


if __name__ == "__main__":
    main()
