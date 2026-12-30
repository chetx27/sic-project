"""FieldLens — Visual Identifier & Inspection Studio.

Models load lazily ONLY after the user uploads an image, captures from webcam,
or clicks a sample button. All HTML interpolations escape dynamic strings with
html.escape(). Styled in Warm Editorial Light (paper canvas, charcoal ink,
terracotta & botanical sage accents).
"""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import io
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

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
    get_tracking_summary,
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

SAMPLE_GALLERY: List[Tuple[str, str, Path]] = [
    ("Mango", "Fruits · train", SAMPLES_DIR / "mango.jpg"),
    ("Apple", "Fruits · train", SAMPLES_DIR / "apple.jpg"),
    ("Pothole", "Roads · train", SAMPLES_DIR / "pothole.jpg"),
    ("Diseased Crop", "Crops · train", SAMPLES_DIR / "diseased_crop.jpg"),
    ("Dog", "Animals · train", SAMPLES_DIR / "dog.jpg"),
]

DOMAIN_SHOWCASE: List[Tuple[str, str, str, str]] = [
    ("animals", "Animals", "10 species · Animals-10", "samples/classes/animals/Dog.jpg"),
    ("fruits", "Fruits", "4 classes · 75.2% 100×100", "samples/classes/fruits/Mango.jpg"),
    ("crops", "Crops", "2 classes · PlantVillage lab", "samples/classes/crops/Diseased.jpg"),
    ("roads", "Roads", "3 classes · RDD2022", "samples/classes/roads/Potholes.jpg"),
]

DEFAULT_TRAINED_CLASSES: Dict[str, List[str]] = {
    "animals": ["Butterfly", "Cat", "Chicken", "Cow", "Dog", "Elephant", "Horse", "Sheep", "Spider", "Squirrel"],
    "fruits": ["Apple", "Banana", "Mango", "Orange"],
    "crops": ["Diseased", "Healthy"],
    "roads": ["Cracks", "Normal_Roads", "Potholes"],
}


def render_scope_disclaimer(trained_metrics: Optional[dict]) -> None:
    """Compact top notice distinguishing trained dataset classes from open-world objects."""
    domains_map: Dict[str, List[str]] = {}
    metrics_domains = (trained_metrics or {}).get("domains", {})
    for key in ("animals", "fruits", "crops", "roads"):
        cls_list = metrics_domains.get(key, {}).get("classes") or DEFAULT_TRAINED_CLASSES[key]
        domains_map[key] = [str(c) for c in cls_list]

    total_classes = sum(len(v) for v in domains_map.values())
    summary_counts = ", ".join(f"{dom.title()} ({len(clss)})" for dom, clss in domains_map.items())
    trained_rows = "".join(
        f"<div><strong>{esc(dom.title())}:</strong> {esc(', '.join(c.replace('_', ' ') for c in clss))}</div>"
        for dom, clss in domains_map.items()
    )
    st.markdown(
        '<div role="note" aria-label="What to upload and model scope" class="scope-strip">'
        "<details><summary>"
        '<span class="scope-tag">Upload Guide</span>'
        f"<span><strong>Best accuracy:</strong> {total_classes} trained classes ({esc(summary_counts)}). "
        "<strong>Everything else:</strong> answered by Open-World Zero-Shot (95+ labels · switch to SigLIP 2 for sharpest results).</span>"
        '<span class="scope-toggle">See exact list</span>'
        "</summary>"
        '<div class="scope-body">'
        f"<div>{trained_rows}</div>"
        "<div><strong>How predictions are labeled:</strong> photos matching the 19 classes above use our calibrated dataset heads "
        "(<em>Trained Dataset Match</em>). Unlisted objects — people, cars, food, rooms, exotic fruits, wildlife, documents — "
        "are labeled <em>Open-World Zero-Shot</em> so you always know which engine answered. "
        "Roads &amp; crops results are automated estimates, not professional inspections or diagnoses.</div>"
        "</div></details></div>",
        unsafe_allow_html=True,
    )

STATUS_COLORS: Dict[str, str] = {
    "unreviewed": "#8B8376",
    "accepted": "#2E6B56",
    "corrected": "#C25E3A",
    "rejected": "#A63A3A",
    "retrain_candidate": "#A86412",
}

st.set_page_config(page_title="FieldLens", layout="wide", initial_sidebar_state="expanded")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


@st.cache_data(show_spinner=False)
def thumb_data_uri(path_str: str, size: Tuple[int, int] = (400, 300)) -> str:
    """Create a lightweight cached JPEG data URI cropped cleanly for uniform CSS grids."""
    p = Path(path_str)
    if not p.exists():
        return ""
    with Image.open(p) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        fitted = ImageOps.fit(rgb, size, method=Image.BICUBIC)
        buf = io.BytesIO()
        fitted.save(buf, format="JPEG", quality=84)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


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
    arr = rgb_u8.astype(np.float32)
    lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    hist, _ = np.histogram(lum, bins=24, range=(0.0, 256.0))
    mx = max(1, int(hist.max()))
    rects = "".join(
        f'<rect x="{i * 10 + 1}" y="{48 - max(2.0, (float(v) / mx) * 44.0):.1f}" width="8" height="{max(2.0, (float(v) / mx) * 44.0):.1f}" rx="1.5" fill="#C25E3A" fill-opacity="0.82"/>'
        for i, v in enumerate(hist)
    )
    mean_l = int(round(float(lum.mean())))
    rms_c = int(round(float(lum.std())))
    return (
        f'<div class="chart-box">'
        f'<div class="chart-title"><span>Luminance Histogram</span><span>Mean {mean_l}/255 · Contrast {rms_c}</span></div>'
        f'<svg viewBox="0 0 240 50" style="width:100%;height:56px;display:block;" role="img" aria-label="Luminance histogram">{rects}</svg>'
        f"</div>"
    )


def render_status_bar_svg(status_counts: Dict[str, int], total: int) -> str:
    if total <= 0:
        return ""
    x = 0.0
    segs = []
    legend = []
    for key, label in [
        ("accepted", "Accepted"),
        ("corrected", "Corrected"),
        ("retrain_candidate", "Retrain"),
        ("rejected", "Rejected"),
        ("unreviewed", "Unreviewed"),
    ]:
        cnt = int(status_counts.get(key, 0))
        if cnt <= 0:
            continue
        w = (cnt / total) * 400.0
        col = STATUS_COLORS[key]
        segs.append(f'<rect x="{x:.1f}" y="2" width="{w:.1f}" height="14" fill="{col}"/>')
        legend.append(
            f'<span style="display:inline-flex;align-items:center;gap:0.3rem;margin-right:0.9rem;font-size:0.78rem;color:#3A3630;">'
            f'<span style="display:inline-block;inline-size:9px;block-size:9px;border-radius:2px;background:{col};"></span>'
            f"{esc(label)} ({cnt})</span>"
        )
        x += w
    return (
        f'<div class="chart-box">'
        f'<div class="chart-title"><span>Review Pipeline Status</span><span>{total} tracked</span></div>'
        f'<svg viewBox="0 0 400 18" style="width:100%;height:18px;border-radius:6px;overflow:hidden;display:block;" role="img" aria-label="Review status bar">{"".join(segs)}</svg>'
        f'<div style="margin-top:0.65rem;display:flex;flex-wrap:wrap;gap:0.2rem;">{"".join(legend)}</div>'
        f"</div>"
    )


def render_reliability_svg(bins: List[Dict[str, float]], title: str) -> str:
    if not bins:
        return ""
    w, h, pad = 260, 175, 28
    plot_w, plot_h = w - 2 * pad, h - 2 * pad
    elems = [
        f'<line x1="{pad}" y1="{h - pad}" x2="{w - pad}" y2="{pad}" stroke="#B8AE9D" stroke-dasharray="4 3" stroke-width="1"/>'
    ]
    pts = []
    for b in bins:
        if b.get("count", 0) <= 0:
            continue
        cx = pad + float(b["avg_confidence"]) * plot_w
        cy = (h - pad) - float(b["accuracy"]) * plot_h
        r = min(7.0, max(2.8, 2.0 + (b["count"] ** 0.35)))
        elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#2E6B56" fill-opacity="0.9"/>')
        pts.append(f"{cx:.1f},{cy:.1f}")
    if len(pts) >= 2:
        elems.insert(1, f'<polyline fill="none" stroke="#2E6B56" stroke-width="1.8" points="{" ".join(pts)}"/>')
    return (
        f'<div class="chart-box">'
        f'<div class="chart-title"><span>{esc(title)}</span><span>Diagonal = ideal</span></div>'
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:190px;display:block;" role="img" aria-label="Reliability diagram">'
        f'<rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#E4DDD1"/>'
        f'{"".join(elems)}'
        f'<text x="{w / 2}" y="{h - 6}" fill="#645E55" font-size="9" text-anchor="middle">Mean confidence</text>'
        f'<text x="10" y="{h / 2}" fill="#645E55" font-size="9" text-anchor="middle" transform="rotate(-90 10 {h / 2})">Accuracy</text>'
        f"</svg></div>"
    )


def render_risk_coverage_svg(curve: List[Dict[str, float]], title: str) -> str:
    if not curve:
        return ""
    w, h, pad = 260, 175, 28
    plot_w, plot_h = w - 2 * pad, h - 2 * pad
    max_err = max(0.05, max(float(p["error_rate"]) for p in curve))
    pts = [f'{pad + float(p["coverage"]) * plot_w:.1f},{(h - pad) - (float(p["error_rate"]) / max_err) * plot_h:.1f}' for p in curve]
    return (
        f'<div class="chart-box">'
        f'<div class="chart-title"><span>{esc(title)}</span><span>Max err {max_err * 100:.1f}%</span></div>'
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:190px;display:block;" role="img" aria-label="Risk-coverage curve">'
        f'<rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#E4DDD1"/>'
        f'<polyline fill="none" stroke="#C25E3A" stroke-width="2" points="{" ".join(pts)}"/>'
        f'<text x="{w / 2}" y="{h - 6}" fill="#645E55" font-size="9" text-anchor="middle">Coverage</text>'
        f'<text x="10" y="{h / 2}" fill="#645E55" font-size="9" text-anchor="middle" transform="rotate(-90 10 {h / 2})">Error rate</text>'
        f"</svg></div>"
    )


def render_bar_svg(counts: Dict[str, int], title: str) -> str:
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if not items:
        return ""
    mx = max(1, max(v for _, v in items))
    row_h = 24
    h = len(items) * row_h + 10
    rows = "".join(
        f'<text x="0" y="{6 + i * row_h + 14}" fill="#3A3630" font-size="10.5">{esc(lbl)}</text>'
        f'<rect x="120" y="{6 + i * row_h + 4}" width="{max(3.0, (cnt / mx) * 195.0):.1f}" height="12" rx="3" fill="#C25E3A" fill-opacity="0.86"/>'
        f'<text x="{127 + max(3.0, (cnt / mx) * 195.0):.1f}" y="{6 + i * row_h + 14}" fill="#645E55" font-size="10">{cnt}</text>'
        for i, (lbl, cnt) in enumerate(items)
    )
    return (
        f'<div class="chart-box">'
        f'<div class="chart-title"><span>{esc(title)}</span><span>Max {mx}</span></div>'
        f'<svg viewBox="0 0 365 {h}" style="width:100%;height:{min(290, h)}px;display:block;" role="img" aria-label="{esc(title)}">{rows}</svg>'
        f"</div>"
    )


def render_threshold_sim_svg(curve: List[Dict[str, float]], active_pt: Dict[str, float], title: str) -> str:
    """Interactive risk-coverage SVG highlighting the user-selected confidence threshold."""
    if not curve:
        return ""
    valid = [p for p in curve if int(p.get("count", 0)) > 0] or curve
    w, h, pad = 320, 175, 28
    plot_w, plot_h = w - 2 * pad, h - 2 * pad
    max_err = max(0.05, max(float(p["error_rate"]) for p in valid))
    pts = [
        f'{pad + float(p["coverage"]) * plot_w:.1f},{(h - pad) - (float(p["error_rate"]) / max_err) * plot_h:.1f}'
        for p in valid
    ]
    ax = pad + float(active_pt["coverage"]) * plot_w
    ay = (h - pad) - (float(active_pt["error_rate"]) / max_err) * plot_h
    return (
        f'<div class="chart-box">'
        f'<div class="chart-title"><span>{esc(title)}</span><span>Threshold {float(active_pt["threshold"]):.2f}</span></div>'
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:195px;display:block;" role="img" aria-label="Interactive risk-coverage curve">'
        f'<rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#E4DDD1"/>'
        f'<line x1="{ax:.1f}" y1="{pad}" x2="{ax:.1f}" y2="{h - pad}" stroke="#2E6B56" stroke-dasharray="3 3" stroke-opacity="0.7" stroke-width="1.2"/>'
        f'<polyline fill="none" stroke="#C25E3A" stroke-width="2.2" points="{" ".join(pts)}"/>'
        f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="5.5" fill="#2E6B56" stroke="#FFFFFF" stroke-width="1.8"/>'
        f'<text x="{w / 2}" y="{h - 6}" fill="#645E55" font-size="9" text-anchor="middle">Coverage (% images answered)</text>'
        f'<text x="10" y="{h / 2}" fill="#645E55" font-size="9" text-anchor="middle" transform="rotate(-90 10 {h / 2})">Error rate</text>'
        f"</svg></div>"
    )


def render_mystery_quiz(trained_metrics: Optional[dict]) -> Optional[Tuple[str, str]]:
    """Interactive spot-the-class quiz using real dataset preview images (zero model load)."""
    pool: List[Tuple[str, str, Path]] = []
    domains_data = (trained_metrics or {}).get("domains", {})
    for dom in ("animals", "fruits", "crops", "roads"):
        for cname in DEFAULT_TRAINED_CLASSES[dom]:
            p = PROJECT_ROOT / "samples" / "classes" / dom / f"{cname}.jpg"
            if p.exists():
                pool.append((dom, cname, p))
    if len(pool) < 4:
        return None

    if "quiz_round" not in st.session_state:
        st.session_state["quiz_round"] = 0
        st.session_state["quiz_score"] = 0
        st.session_state["quiz_total"] = 0
        st.session_state["quiz_answered"] = None

    rnd = int(st.session_state["quiz_round"])
    rng = random.Random(101 + rnd * 17)
    target_dom, target_cls, target_path = pool[rnd % len(pool)]
    distractors = [c for d, c, _ in pool if c != target_cls]
    options = sorted(rng.sample(distractors, 3) + [target_cls])

    f1_txt = "—"
    for pc in domains_data.get(target_dom, {}).get("per_class", []):
        if str(pc.get("class_name")) == target_cls:
            f1_txt = f"{float(pc['f1']) * 100:.0f}%"
            break

    st.markdown(
        '<div class="section-hd"><h4>Spot the Class</h4>'
        f'<span class="quiz-score">Score {st.session_state["quiz_score"]} / {st.session_state["quiz_total"]}</span></div>',
        unsafe_allow_html=True,
    )
    ql, qr = st.columns([0.95, 1.35], gap="large", vertical_alignment="center")
    with ql:
        st.image(str(target_path), caption=f"Mystery photo · {target_dom.title()} domain", width="stretch")
    inspect_click: Optional[Tuple[str, str]] = None
    with qr:
        st.markdown(
            '<div class="quiz-box">'
            '<div class="eyebrow">Quick Challenge · Beat the Classifier</div>'
            '<p style="margin:0 0 0.7rem 0;font-size:0.9rem;color:#3A3630;">'
            "Pick the label you think matches this photo before running the model.</p></div>",
            unsafe_allow_html=True,
        )
        ans = st.session_state.get("quiz_answered")
        opt_cols = st.columns(2, gap="small")
        for idx, opt in enumerate(options):
            label = opt.replace("_", " ")
            if opt_cols[idx % 2].button(label, key=f"quiz_opt_{rnd}_{opt}", width="stretch", disabled=ans is not None):
                st.session_state["quiz_answered"] = opt
                st.session_state["quiz_total"] += 1
                if opt == target_cls:
                    st.session_state["quiz_score"] += 1
                st.rerun()

        if ans is not None:
            clean_target = target_cls.replace("_", " ")
            if ans == target_cls:
                st.success(f"Spot on — **{clean_target}**. Model test F1 on this class is **{f1_txt}**.")
            else:
                st.warning(f"Close! It's **{clean_target}** (you picked {ans.replace('_', ' ')}). Model test F1 is **{f1_txt}**.")
            ac1, ac2 = st.columns(2, gap="small")
            if ac1.button("Next photo", key=f"quiz_next_{rnd}", width="stretch"):
                st.session_state["quiz_round"] = rnd + 1
                st.session_state["quiz_answered"] = None
                st.rerun()
            if ac2.button("Inspect with FieldLens", key=f"quiz_inspect_{rnd}", width="stretch"):
                inspect_click = (clean_target, str(target_path))
    return inspect_click


def render_ready_landing(trained_metrics: Optional[dict], track_summary: dict) -> Optional[Tuple[str, str]]:
    """Balanced studio landing with interactive explorer, threshold simulator, and samples below."""
    # 0. Clear visual "What to upload" two-card distinction (zero bloat)
    st.markdown(
        '<div class="grid-2">'
        '<div class="guide-card"><div class="guide-k guide-k-ok">Calibrated 19-Class Models</div>'
        '<p class="guide-text">Best precision for <strong>Animals</strong> (10), <strong>Fruits</strong> (Apple, Banana, Mango, Orange), '
        '<strong>Crops</strong> (Healthy / Diseased leaves), and <strong>Roads</strong> (Cracks, Normal, Potholes).</p></div>'
        '<div class="guide-card"><div class="guide-k guide-k-open">Open-World Mode · 95+ Labels</div>'
        '<p class="guide-text">People, cars, food, drinks, wildlife, exotic fruits, plants, rooms, or documents. '
        'Pick <strong>SigLIP 2 Base</strong> in the sidebar for sharpest real-world answers.</p></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # 1. Domain performance overview (equal-height 4-column grid)
    st.markdown(
        '<div class="section-hd"><h4>Trained Domains</h4>'
        "<span>Held-out test accuracy on leak-free manifest splits</span></div>",
        unsafe_allow_html=True,
    )
    dom_cards = []
    for key, title, subtitle, img_rel in DOMAIN_SHOWCASE:
        uri = thumb_data_uri(str(PROJECT_ROOT / img_rel), (400, 300))
        img_tag = f'<img src="{uri}" alt="{esc(title)} preview">' if uri else ""
        acc_str = "—"
        meta = esc(subtitle)
        pill_cls, pill_txt = "pill-info", "Ready"
        if trained_metrics and key in trained_metrics.get("domains", {}):
            dm = trained_metrics["domains"][key]
            acc_str = f"{dm['test_accuracy'] * 100:.1f}%"
            winner = esc(dm.get("winner", dm.get("model_kind", "probe")))
            meta = f"{esc(subtitle)} · <code>{winner}</code> · ECE {dm['ece_calibrated']:.4f}"
            if key in ("roads", "crops"):
                pill_cls, pill_txt = "pill-warn", "Shortcut risk"
            else:
                pill_cls, pill_txt = "pill-ok", "Strong split"
        dom_cards.append(
            f'<article class="media-card">{img_tag}'
            f'<div class="media-body">'
            f'<div class="media-metric">{esc(acc_str)}</div>'
            f'<div class="media-title">{esc(title)}</div>'
            f'<div class="media-meta">{meta}</div>'
            f'<div class="media-foot"><span class="{pill_cls}">{esc(pill_txt)}</span></div>'
            f"</div></article>"
        )
    st.markdown(f'<div class="grid-4">{"".join(dom_cards)}</div>', unsafe_allow_html=True)

    # 2. Interactive Explorer & Confidence Threshold Simulator (zero model load)
    domains_data = (trained_metrics or {}).get("domains", {})
    if domains_data:
        st.markdown(
            '<div class="section-hd"><h4>Interactive Lab</h4>'
            "<span>Explore every trained class and test how confidence gating trades coverage for accuracy</span></div>",
            unsafe_allow_html=True,
        )
        pick_key = st.radio(
            "Explore domain",
            ["animals", "fruits", "crops", "roads"],
            format_func=lambda k: f"{k.title()} ({len(domains_data.get(k, {}).get('classes', []))})",
            horizontal=True,
            key="landing_dom_pick",
            label_visibility="collapsed",
        )
        dm = domains_data.get(pick_key, {})
        left_col, right_col = st.columns([1.22, 1.0], gap="large")

        with left_col:
            sb = dm.get("shortcut_baselines", {})
            best_sb_lbl, best_sb_val = "Chance", float(sb.get("chance", 0.0))
            for sk, sl in [("metadata_only", "Metadata"), ("image_size_only", "Image size"), ("mean_rgb_only", "Mean RGB")]:
                val = float(sb.get(sk, 0.0))
                if val > best_sb_val:
                    best_sb_lbl, best_sb_val = sl, val
            model_acc = float(dm.get("test_accuracy", 0.0))
            st.markdown(
                '<div class="card">'
                f'<div class="eyebrow">{esc(pick_key.title())} · Model vs. Strongest Shortcut Baseline</div>'
                '<div class="vs-row">'
                f'<span class="vs-label">{esc(dm.get("winner", "Model"))}</span>'
                f'<div class="vs-track"><div class="vs-fill-model" style="width:{model_acc * 100:.1f}%"></div></div>'
                f'<span class="vs-pct">{model_acc * 100:.1f}%</span>'
                "</div>"
                '<div class="vs-row">'
                f'<span class="vs-label">{esc(best_sb_lbl)}</span>'
                f'<div class="vs-track"><div class="vs-fill-short" style="width:{best_sb_val * 100:.1f}%"></div></div>'
                f'<span class="vs-pct">{best_sb_val * 100:.1f}%</span>'
                "</div>"
                "</div>",
                unsafe_allow_html=True,
            )

            f1_by_cls = {str(p["class_name"]): float(p["f1"]) for p in dm.get("per_class", [])}
            cls_cards = []
            for cname in dm.get("classes", []):
                img_path = PROJECT_ROOT / "samples" / "classes" / pick_key / f"{cname}.jpg"
                uri = thumb_data_uri(str(img_path), (240, 180))
                img_tag = f'<img src="{uri}" alt="{esc(cname)}">' if uri else ""
                f1_txt = f"{f1_by_cls[cname] * 100:.0f}%" if cname in f1_by_cls else "—"
                cls_cards.append(
                    f'<div class="mini-card">{img_tag}'
                    f'<div class="mini-meta"><span>{esc(cname.replace("_", " "))}</span>'
                    f'<span class="mini-f1">{esc(f1_txt)}</span></div></div>'
                )
            st.markdown(
                f'<div class="eyebrow" style="margin-top:0.2rem;">Class Reference &amp; Per-Class Test F1</div>'
                f'<div class="mini-grid">{"".join(cls_cards)}</div>',
                unsafe_allow_html=True,
            )

        with right_col:
            rc_curve = [p for p in dm.get("risk_coverage", []) if int(p.get("count", 0)) > 0]
            if rc_curve:
                thr = st.slider(
                    "Abstain when top confidence is below",
                    min_value=0.0,
                    max_value=0.95,
                    value=0.60,
                    step=0.05,
                    key=f"landing_thr_{pick_key}",
                )
                active_pt = min(rc_curve, key=lambda p: abs(float(p["threshold"]) - thr))
                n_total = int(dm.get("n_test", active_pt["count"]))
                n_kept = int(active_pt["count"])
                n_abstain = max(0, n_total - n_kept)
                acc_kept = (1.0 - float(active_pt["error_rate"])) * 100.0
                st.markdown(
                    render_threshold_sim_svg(dm.get("risk_coverage", []), active_pt, f"Confidence Gate · {pick_key.title()}"),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="grid-3">'
                    f'<div class="kpi"><div class="kpi-k">Coverage</div><div class="kpi-v">{float(active_pt["coverage"]) * 100:.1f}%</div><div class="kpi-sub">{n_kept}/{n_total} test imgs</div></div>'
                    f'<div class="kpi"><div class="kpi-k">Accuracy</div><div class="kpi-v">{acc_kept:.1f}%</div><div class="kpi-sub">On kept images</div></div>'
                    f'<div class="kpi"><div class="kpi-k">Abstained</div><div class="kpi-v">{n_abstain}</div><div class="kpi-sub">Deferred to review</div></div>'
                    "</div>",
                    unsafe_allow_html=True,
                )

    # 2b. Interactive photo quiz (zero model download)
    quiz_click = render_mystery_quiz(trained_metrics)

    # 3. Quick Test Samples (moved below interactive overview)
    st.markdown(
        '<div class="section-hd"><h4>Quick Test Samples</h4>'
        "<span>Models load on click · samples come from the train split (upload your own image for unseen tests)</span></div>",
        unsafe_allow_html=True,
    )
    sample_cards_html = []
    for lbl, sub, path in SAMPLE_GALLERY:
        uri = thumb_data_uri(str(path), (360, 270))
        img_tag = f'<img src="{uri}" alt="{esc(lbl)} sample">' if uri else ""
        sample_cards_html.append(
            f'<article class="media-card">{img_tag}'
            f'<div class="media-body"><div class="media-title">{esc(lbl)}</div>'
            f'<div class="media-meta">{esc(sub)}</div></div></article>'
        )
    st.markdown(f'<div class="grid-5">{"".join(sample_cards_html)}</div>', unsafe_allow_html=True)

    clicked: Optional[Tuple[str, str]] = None
    btn_cols = st.columns(len(SAMPLE_GALLERY), gap="small")
    for i, (lbl, _sub, path) in enumerate(SAMPLE_GALLERY):
        if btn_cols[i].button(f"Run {lbl}", key=f"qs_{lbl}", width="stretch"):
            clicked = (lbl, str(path))

    # 4. Architecture & Tracker snapshot
    agr = f"{track_summary['agreement_rate'] * 100:.0f}%" if track_summary["agreement_rate"] is not None else "—"
    st.markdown(
        '<div class="grid-3">'
        '<div class="info-card"><div class="info-num">01 · TWO ENGINES</div>'
        '<div class="info-title">Trained Heads + SigLIP / CLIP</div>'
        '<p class="info-desc">Uses calibrated dataset heads for in-scope classes and automatically routes unlisted objects to 95+ open-world labels.</p></div>'
        '<div class="info-card"><div class="info-num">02 · EXPLAINABILITY</div>'
        '<div class="info-title">Grad-CAM++ &amp; Retrieval</div>'
        '<p class="info-desc">Inspect activation maps across top-5 ImageNet classes plus the 5 nearest training-split neighbors by cosine similarity.</p></div>'
        f'<div class="info-card"><div class="info-num">03 · LIVE TRACKER</div>'
        f'<div class="info-title">{track_summary["total_logged"]} Runs Logged · {esc(agr)} Agreement</div>'
        f'<p class="info-desc">{track_summary["reviewed_count"]} reviewed · {track_summary["retrain_count"]} queued for retraining · {track_summary["ood_count"]} OOD flags in SQLite.</p></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    return clicked or quiz_click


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
    col_stage, col_deck = st.columns([1.15, 1.0], gap="large")
    cam_tgt = result.cam_target_label or result.timm_top5[0].label

    with col_stage:
        if overlay is not None:
            view = st.radio(
                f"View {filename}",
                ["Side by Side", result.cam_method, "Input RGB"],
                horizontal=True,
                key=f"view_{filename}_{result.backbone_id}_{result.cam_method}_{cam_tgt}",
                label_visibility="collapsed",
            )
            if view == "Side by Side":
                c1, c2 = st.columns(2, gap="small")
                c1.image(cropped_rgb, caption="Input RGB (384×384 crop)", width="stretch")
                c2.image(overlay, caption=f"{result.cam_method} · {cam_tgt}", width="stretch")
            elif view == result.cam_method:
                st.image(overlay, caption=f"{result.cam_method} · {cam_tgt} (timm backbone)", width="stretch")
            else:
                st.image(cropped_rgb, caption="Preprocessed RGB input", width="stretch")
        else:
            st.image(cropped_rgb, caption="Preprocessed RGB input", width="stretch")
            if result.gradcam_error:
                st.warning(f"{result.cam_method} unavailable: {result.gradcam_error}")

        cam_note = ""
        if result.cam_stats:
            cs = result.cam_stats
            cam_note = f" · Peak **{cs['peak_quadrant']}** (`{cs['peak_x_pct']:.0f}%, {cs['peak_y_pct']:.0f}%`), center/border **{cs['center_vs_border_ratio']:.2f}×**"
        st.caption(f"{result.image_width}×{result.image_height} px · {result.input_mode} → RGB{cam_note}")

        lat = result.latency
        st.markdown(
            '<div class="grid-4">'
            f'<div class="kpi"><div class="kpi-k">Preprocess</div><div class="kpi-v">{lat.preprocess_ms:.0f} ms</div></div>'
            f'<div class="kpi"><div class="kpi-k">timm pass</div><div class="kpi-v">{lat.timm_forward_ms:.0f} ms</div></div>'
            f'<div class="kpi"><div class="kpi-k">OpenCLIP</div><div class="kpi-v">{lat.clip_forward_ms:.0f} ms</div></div>'
            f'<div class="kpi"><div class="kpi-k">{esc(result.cam_method)}</div><div class="kpi-v">{lat.gradcam_ms:.0f} ms</div></div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(render_luminance_histogram_svg(cropped_rgb), unsafe_allow_html=True)

    with col_deck:
        if result.verdict_kind == "trained_match":
            badge = '<span class="pill-ok">Trained dataset match</span>'
            hero_cls = "card-hero card-hero-trained"
        elif result.verdict_kind == "open_world":
            badge = '<span class="pill-info">Open-world zero-shot (outside 19 classes)</span>' if result.open_world_outside_trained else '<span class="pill-info">Zero-shot answer</span>'
            hero_cls = "card-hero"
        else:
            badge = '<span class="pill-warn">Uncertain · low confidence</span>'
            hero_cls = "card-hero card-hero-uncertain"
        ood_pill = (
            f'<span class="pill-warn">OOD dist {result.trained_ood_distance:.3f}</span>'
            if result.trained_is_ood and result.trained_ood_distance is not None
            else ""
        )
        sig_note = f" · SigLIP match {result.siglip_max_sigmoid * 100:.0f}%" if result.siglip_max_sigmoid is not None else ""
        st.markdown(
            f'<div class="{hero_cls}">'
            f'<div class="eyebrow">{esc(result.primary_source)} · {esc(result.domain_mode)}</div>'
            f'<div class="verdict">{esc(result.primary_label.title())}</div>'
            f'<div class="meta-line">{result.primary_confidence * 100:.1f}%{esc(sig_note)} · Entropy {result.clip_entropy_norm:.2f} · Total {result.latency.total_ms:.0f} ms</div>'
            f"{badge}{ood_pill}"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Compact aligned reference strip
        if result.reference_image_path:
            ref_path = PROJECT_ROOT / result.reference_image_path
            ref_uri = thumb_data_uri(str(ref_path), (160, 120))
            if ref_uri:
                st.markdown(
                    f'<div class="ref-strip"><img src="{ref_uri}" alt="Reference sample">'
                    f'<div><div class="eyebrow" style="margin:0;">Dataset Reference</div>'
                    f'<div style="font-size:0.84rem;color:#3A3630;"><code>{esc(result.reference_image_path)}</code></div></div></div>',
                    unsafe_allow_html=True,
                )

        if st.button("Save to Tracker", key=f"save_hist_{filename}_{result.image_sha256}", width="stretch"):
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
            st.success(f"Logged as Tracker #{row_id}. Review or label it inside the Tracker tab.")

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
                f'<div class="card"><div class="eyebrow">Calibrated {esc(result.trained_domain)}{esc(win_tag)} · OOD dist {esc(ood_txt)}</div>'
                f'{render_bars(result.trained_top5, "s-fill-probe")}{warn}</div>',
                unsafe_allow_html=True,
            )
        elif chosen == "OpenCLIP Zero-Shot":
            st.markdown(
                f'<div class="card"><div class="eyebrow">OpenCLIP · {esc(result.clip_model_id)}</div>'
                f'{render_bars(result.clip_top5, "s-fill-clip")}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="card"><div class="eyebrow">{esc(result.backbone_id)} (separate scale; omits mango)</div>'
                f'{render_bars(result.timm_top5, "s-fill-timm")}</div>',
                unsafe_allow_html=True,
            )

        qcols = st.columns(3, gap="small")
        inline_q: Optional[str] = None
        for idx, q in enumerate(["Why this label?", "Where is CAM?", "Can I trust it?"]):
            if qcols[idx].button(q, key=f"iq_{filename}_{idx}", width="stretch"):
                inline_q = q
        inline_map: Dict[str, Tuple[str, str, str]] = st.session_state.setdefault("inline_by_image", {})
        img_key = result.image_sha256 or filename
        if inline_q:
            q_send = "Where is Grad-CAM looking?" if inline_q == "Where is CAM?" else inline_q
            ans, lbadge = answer_question(q_send, result, trained_metrics, shortcut_metrics, llm_provider, api_key)
            inline_map[img_key] = (q_send, ans, lbadge)
        if img_key in inline_map:
            lq, lans, lbadge = inline_map[img_key]
            st.markdown(f"**{lq}** · `{lbadge}`\n\n{lans}")

    # Full-width uniform 5-card Nearest Training Neighbors strip (zero ragged edges!)
    if result.neighbors:
        st.markdown(
            '<div class="section-hd"><h4>Nearest Training Examples</h4>'
            "<span>OpenCLIP ViT-B-32 cosine similarity · train split only (zero val/test leakage)</span></div>",
            unsafe_allow_html=True,
        )
        n_cards = []
        for nb in result.neighbors[:5]:
            uri = thumb_data_uri(str(PROJECT_ROOT / nb.path), (320, 240)) if nb.exists_locally else ""
            img_tag = f'<img src="{uri}" alt="{esc(nb.label)} neighbor">' if uri else ""
            n_cards.append(
                f'<article class="media-card">{img_tag}'
                f'<div class="media-body">'
                f'<div class="media-metric" style="font-size:1.15rem;">{nb.similarity:.3f}</div>'
                f'<div class="media-title">{esc(nb.label)}</div>'
                f'<div class="media-meta">{esc(nb.domain)} · {esc(nb.source)}</div>'
                f"</div></article>"
            )
        st.markdown(f'<div class="grid-5">{"".join(n_cards)}</div>', unsafe_allow_html=True)

    with st.expander(f"Diagnostic JSON report — {filename}"):
        payload = json.dumps(result.to_json_dict(), indent=2)
        st.code(payload, language="json")
        st.download_button(
            "Download JSON report",
            data=payload,
            file_name=f"{Path(filename).stem}_report.json",
            mime="application/json",
            key=f"dl_{filename}_{result.latency.total_ms}",
        )


def render_tracker_tab() -> None:
    """First-class live prediction tracking, review queue, and feedback dashboard."""
    summary = get_tracking_summary()
    agr = f"{summary['agreement_rate'] * 100:.1f}%" if summary["agreement_rate"] is not None else "—"
    avg_lat = f"{summary['avg_latency_ms']:.0f} ms" if summary["avg_latency_ms"] is not None else "—"

    st.markdown(
        '<div class="grid-5">'
        f'<div class="kpi"><div class="kpi-k">Total Tracked</div><div class="kpi-v">{summary["total_logged"]}</div><div class="kpi-sub">Saved in SQLite</div></div>'
        f'<div class="kpi"><div class="kpi-k">Reviewed</div><div class="kpi-v">{summary["reviewed_count"]}</div><div class="kpi-sub">{summary["status_counts"]["unreviewed"]} pending</div></div>'
        f'<div class="kpi"><div class="kpi-k">Human Agreement</div><div class="kpi-v">{esc(agr)}</div><div class="kpi-sub">Accepted / decided</div></div>'
        f'<div class="kpi"><div class="kpi-k">OOD / Uncertain</div><div class="kpi-v">{summary["ood_count"]} / {summary["uncertain_count"]}</div><div class="kpi-sub">Flagged runs</div></div>'
        f'<div class="kpi"><div class="kpi-k">Retrain Queue</div><div class="kpi-v">{summary["retrain_count"]}</div><div class="kpi-sub">Avg latency {esc(avg_lat)}</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    if summary["total_logged"] == 0:
        st.markdown(
            '<div class="card">'
            '<div class="eyebrow">No tracked runs yet</div>'
            "<p style='margin:0.2rem 0 0 0;color:#645E55;font-size:0.9rem;'>"
            "Analyze an image in <strong>Studio</strong> and click <strong>Save to Tracker</strong> "
            "(or enable <strong>Auto-log runs to Tracker</strong> in the sidebar), or run a batch in the <strong>Batch</strong> tab. "
            "Every prediction is stored locally in <code>data/history.sqlite3</code> (gitignored) — corrections are never auto-ingested into training.</p></div>",
            unsafe_allow_html=True,
        )
        return

    c_l, c_r = st.columns([1.2, 1.0], gap="medium")
    with c_l:
        st.markdown(render_status_bar_svg(summary["status_counts"], summary["total_logged"]), unsafe_allow_html=True)
    with c_r:
        st.markdown(render_bar_svg(summary["domain_counts"], "Tracked Runs by Domain"), unsafe_allow_html=True)

    # Recent activity feed
    st.markdown('<div class="section-hd"><h4>Recent Activity</h4><span>Latest 8 inspections</span></div>', unsafe_allow_html=True)
    act_rows = []
    for r in summary["recent"]:
        st_name = str(r["feedback_status"])
        pill_cls = "pill-ok" if st_name == "accepted" else ("pill-warn" if st_name in ("retrain_candidate", "unreviewed") else ("pill-bad" if st_name == "rejected" else "pill-info"))
        act_rows.append(
            f'<div class="activity-row">'
            f'<div><strong>#{r["id"]} · {esc(r["filename"])}</strong><br/><span style="color:#645E55;font-size:0.78rem;">{esc(r["primary_label"])} ({r["primary_confidence"]*100:.1f}%) · {esc(str(r["created_at"])[:16].replace("T"," "))} UTC</span></div>'
            f'<span style="color:#3A3630;font-size:0.8rem;">{esc(r["human_label"] or "—")}</span>'
            f'<span class="{pill_cls}" style="margin:0;">{esc(st_name)}</span>'
            f"</div>"
        )
    st.markdown(f'<div class="card"><div class="activity-list">{"".join(act_rows)}</div></div>', unsafe_allow_html=True)

    # Search, filter, review & export
    f1, f2 = st.columns([2.0, 1.0], gap="small")
    search = f1.text_input("Search filename, predicted label, or correction", placeholder="mango, pothole…")
    status_filter = f2.selectbox("Filter status", ["all", "unreviewed", "accepted", "corrected", "rejected", "retrain_candidate"])
    hist_rows = list_predictions(search=search, status_filter=status_filter)

    if hist_rows:
        h_html = "".join(
            f"<tr><td>#{r['id']}</td><td>{esc(r['filename'])}</td>"
            f"<td><strong>{esc(r['primary_label'])}</strong> ({r['primary_confidence'] * 100:.1f}%)</td>"
            f"<td>{esc(r['human_label'] or '—')}</td>"
            f"<td><code>{esc(r['feedback_status'])}</code></td>"
            f"<td class='num'>{esc(str(r['created_at'])[:16].replace('T', ' '))}</td></tr>"
            for r in hist_rows
        )
        st.markdown(
            f'<div tabindex="0" role="region" aria-label="Tracked predictions table" class="table-wrap">'
            f'<div class="tbl-title">Filtered Log ({len(hist_rows)} rows)</div>'
            f'<table class="ap-table"><thead><tr><th>ID</th><th>File</th><th>Model Verdict</th><th>Human Label</th><th>Status</th><th class="num">UTC</th></tr></thead>'
            f"<tbody>{h_html}</tbody></table></div>",
            unsafe_allow_html=True,
        )
        dl1, dl2 = st.columns(2, gap="small")
        dl1.download_button("Export CSV", export_history_csv(hist_rows), "fieldlens_tracker.csv", "text/csv", width="stretch")
        dl2.download_button("Export JSON", json.dumps(hist_rows, indent=2), "fieldlens_tracker.json", "application/json", width="stretch")

        st.markdown('<div class="section-hd"><h4>Review or Correct Record</h4><span>Never auto-ingested into training</span></div>', unsafe_allow_html=True)
        pick_id = st.selectbox("Record ID", [int(r["id"]) for r in hist_rows])
        sel = next(r for r in hist_rows if int(r["id"]) == pick_id)
        rc1, rc2, rc3 = st.columns(3, gap="small")
        statuses = ["unreviewed", "accepted", "corrected", "rejected", "retrain_candidate"]
        new_status = rc1.selectbox("Status", statuses, index=statuses.index(str(sel["feedback_status"])))
        new_label = rc2.text_input("Human-corrected label", value=str(sel["human_label"] or ""))
        new_notes = rc3.text_input("Notes", value=str(sel["notes"] or ""))
        b1, b2 = st.columns(2, gap="small")
        if b1.button("Save review", width="stretch"):
            update_feedback(pick_id, feedback_status=new_status, human_label=new_label, notes=new_notes)
            st.success(f"Updated record #{pick_id}.")
            st.rerun()
        if b2.button("Delete record", width="stretch"):
            delete_prediction(pick_id)
            st.rerun()


def render_dataset_tab(quality: Optional[dict]) -> None:
    if not quality:
        st.warning("`data/dataset_quality_report.json` not found. Run `.venv/bin/python scripts/audit_dataset.py`.")
        return

    tot = quality["totals"]
    num_classes = sum(d["num_classes"] for d in quality["domains"].values())
    st.markdown(
        '<div class="grid-5">'
        f'<div class="kpi"><div class="kpi-k">Images</div><div class="kpi-v">{tot["manifest_images"]:,}</div><div class="kpi-sub">Manifest verified</div></div>'
        f'<div class="kpi"><div class="kpi-k">Classes</div><div class="kpi-v">{num_classes}</div><div class="kpi-sub">4 domains</div></div>'
        f'<div class="kpi"><div class="kpi-k">Corrupt</div><div class="kpi-v">{tot["corrupted_or_missing"]}</div><div class="kpi-sub">Full PIL decode</div></div>'
        f'<div class="kpi"><div class="kpi-k">Near-Dup Leaks</div><div class="kpi-v">{tot["near_dup_cross_split"]}</div><div class="kpi-sub">Cross-split dHash≤2</div></div>'
        f'<div class="kpi"><div class="kpi-k">Under 128px</div><div class="kpi-v">{tot["small_images_under_128px"]}</div><div class="kpi-sub">1,503 Fruits-360 + 17</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    if tot["near_dup_cross_split"] > 0:
        st.markdown(
            f'<div class="note-banner"><strong>Perceptual Leakage Alert:</strong> '
            f'64-bit dHash (≤2 bits, RGB MAD ≤2.0) detected <strong>{tot["near_dup_cross_split"]} cross-split near-duplicate pairs</strong> '
            f'and <strong>{tot["near_dup_same_split"]} same-split pairs</strong> (0 cross-class, 0 exact SHA-256 duplicates).</div>',
            unsafe_allow_html=True,
        )

    pick_dom = st.selectbox("Inspect domain", list(quality["domains"].keys()), index=0, key="de_dom")
    ds = quality["domains"][pick_dom]
    c1, c2 = st.columns([1.05, 0.95], gap="medium")
    with c1:
        st.markdown(render_bar_svg(ds["class_counts"], f"Class Counts · {pick_dom.title()} ({ds['imbalance_ratio']}×)"), unsafe_allow_html=True)
    with c2:
        ws, hs, kb = ds["width_stats"], ds["height_stats"], ds["file_kb_stats"]
        st.markdown(
            f'<div tabindex="0" role="region" aria-label="Resolution stats" class="table-wrap" style="height:100%;margin-bottom:0;">'
            f'<div class="tbl-title">Dimensions &amp; Size · {esc(pick_dom)}</div>'
            f'<table class="ap-table"><thead><tr><th>Metric</th><th class="num">Min</th><th class="num">P50</th><th class="num">P95</th><th class="num">Max</th></tr></thead><tbody>'
            f'<tr><td>Width (px)</td><td class="num">{ws["min"]:.0f}</td><td class="num">{ws["p50"]:.0f}</td><td class="num">{ws["p95"]:.0f}</td><td class="num">{ws["max"]:.0f}</td></tr>'
            f'<tr><td>Height (px)</td><td class="num">{hs["min"]:.0f}</td><td class="num">{hs["p50"]:.0f}</td><td class="num">{hs["p95"]:.0f}</td><td class="num">{hs["max"]:.0f}</td></tr>'
            f'<tr><td>File (KB)</td><td class="num">{kb["min"]:.1f}</td><td class="num">{kb["p50"]:.1f}</td><td class="num">{kb["p95"]:.1f}</td><td class="num">{kb["max"]:.1f}</td></tr>'
            f"</tbody></table></div>",
            unsafe_allow_html=True,
        )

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
            f'<div tabindex="0" role="region" aria-label="{esc(ct_title)}" class="table-wrap">'
            f'<div class="tbl-title">{esc(ct_title)}</div>'
            f'<table class="ap-table"><thead><tr><th>Group</th>{hdr}</tr></thead><tbody>{body}</tbody></table></div>',
            unsafe_allow_html=True,
        )

    # Equal-height Reference Class Gallery inside ONE CSS Grid
    st.markdown('<div class="section-hd"><h4>Reference Class Gallery</h4><span>Uniform 4:3 crops across committed class previews</span></div>', unsafe_allow_html=True)
    gal_dom = st.selectbox("Filter domain", ["All"] + sorted(quality["domains"].keys()), index=0, key="gal_dom")
    ref_files = sorted((PROJECT_ROOT / "samples" / "classes").rglob("*.jpg"))
    if gal_dom != "All":
        ref_files = [p for p in ref_files if p.parent.name == gal_dom]
    g_cards = []
    for p in ref_files:
        uri = thumb_data_uri(str(p), (360, 270))
        g_cards.append(
            f'<article class="media-card"><img src="{uri}" alt="{esc(p.stem)}">'
            f'<div class="media-body"><div class="media-title">{esc(p.stem.replace("_"," "))}</div>'
            f'<div class="media-meta">{esc(p.parent.name)}</div></div></article>'
        )
    st.markdown(f'<div class="grid-5">{"".join(g_cards)}</div>', unsafe_allow_html=True)

    with st.expander("Licences, Sample Provenance & Contact Sheet"):
        lic_rows = "".join(
            f"<tr><td>{esc(lic)}</td><td class='num'>{cnt:,}</td></tr>"
            for lic, cnt in sorted(quality["licences"].items(), key=lambda kv: -kv[1])
        )
        st.markdown(
            f'<div class="table-wrap"><div class="tbl-title">Licences</div>'
            f'<table class="ap-table"><thead><tr><th>Status</th><th class="num">Images</th></tr></thead><tbody>{lic_rows}</tbody></table></div>',
            unsafe_allow_html=True,
        )
        if CONTACT_SHEET_IMG.exists():
            st.image(str(CONTACT_SHEET_IMG), caption="Generated by scripts/audit_dataset.py", width="stretch")


def render_models_tab(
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
            '<div class="grid-5">'
            f'<div class="kpi"><div class="kpi-k">Dataset</div><div class="kpi-v">{esc(total_imgs)}</div><div class="kpi-sub">Manifest SHA</div></div>'
            f'<div class="kpi"><div class="kpi-k">Router</div><div class="kpi-v">{r.get("test_accuracy", 0) * 100:.1f}%</div><div class="kpi-sub">clip_linear</div></div>'
            f'<div class="kpi"><div class="kpi-k">Animals</div><div class="kpi-v">{d["animals"]["test_accuracy"] * 100:.1f}%</div><div class="kpi-sub">fusion_linear</div></div>'
            f'<div class="kpi"><div class="kpi-k">Fruits</div><div class="kpi-v">{d["fruits"]["test_accuracy"] * 100:.1f}%</div><div class="kpi-sub">clip_linear</div></div>'
            f'<div class="kpi"><div class="kpi-k">Roads</div><div class="kpi-v">{d["roads"]["test_accuracy"] * 100:.1f}%</div><div class="kpi-sub">fusion_mlp</div></div>'
            "</div>",
            unsafe_allow_html=True,
        )

        rows_html = []
        for dom, stats in d.items():
            sb = stats.get("shortcut_baselines", {})
            best_sc = max(sb.get("metadata_only", 0.0), sb.get("image_size_only", 0.0), sb.get("mean_rgb_only", 0.0))
            ci = stats["test_accuracy_ci95"]
            winner = stats.get("winner", stats.get("model_kind", "linear"))
            rows_html.append(
                f"<tr><td><strong>{esc(dom.title())}</strong></td><td><code>{esc(winner)}</code></td>"
                f"<td class='num'>{stats['test_accuracy'] * 100:.1f}% ({ci[0] * 100:.1f}–{ci[1] * 100:.1f}%)</td>"
                f"<td class='num'>{stats['test_macro_f1'] * 100:.1f}%</td>"
                f"<td class='num'>{stats['ece_raw']:.4f} → {stats['ece_calibrated']:.4f}</td>"
                f"<td class='num'>{best_sc * 100:.1f}%</td></tr>"
            )
        st.markdown(
            f'<div tabindex="0" role="region" aria-label="Winning models" class="table-wrap">'
            f'<div class="tbl-title">Winning Trained Models vs Best Shortcut Baseline</div>'
            f'<table class="ap-table"><thead><tr><th>Domain</th><th>Winner</th><th class="num">Test Acc (95% CI)</th>'
            f'<th class="num">Macro F1</th><th class="num">ECE (Raw → Cal)</th><th class="num">Best Shortcut</th></tr></thead>'
            f"<tbody>{''.join(rows_html)}</tbody></table></div>",
            unsafe_allow_html=True,
        )

    if comparison_metrics:
        pick_dom = st.selectbox("Drill into domain", list(comparison_metrics["domains"].keys()), index=0, key="mi_dom")
        winner_key = trained_metrics["domains"][pick_dom].get("winner") if trained_metrics else None
        c_rows = []
        for mname, mv in comparison_metrics["domains"][pick_dom].items():
            cls = " class='winner-row'" if mname == winner_key else ""
            star = " ★" if mname == winner_key else ""
            c_rows.append(
                f"<tr{cls}><td><code>{esc(mname)}</code>{star}</td>"
                f"<td><span class='inline-bar-bg'><span class='inline-bar-fg' style='width:{mv['test_accuracy'] * 100:.1f}%'></span></span>{mv['test_accuracy'] * 100:.1f}%</td>"
                f"<td class='num'>{mv['val_macro_f1'] * 100:.1f}%</td><td class='num'>{mv['test_macro_f1'] * 100:.1f}%</td>"
                f"<td class='num'>{mv['ece_calibrated']:.4f}</td><td class='num'>{mv.get('brier', 0):.4f}</td></tr>"
            )
        st.markdown(
            f'<div tabindex="0" role="region" aria-label="CLIP and ConvNeXt comparison" class="table-wrap">'
            f'<div class="tbl-title">CLIP / ConvNeXt / Fusion Candidates · {esc(pick_dom)}</div>'
            f'<table class="ap-table"><thead><tr><th>Candidate</th><th>Test Acc</th><th class="num">Val F1</th><th class="num">Test F1</th><th class="num">ECE</th><th class="num">Brier</th></tr></thead>'
            f"<tbody>{''.join(c_rows)}</tbody></table></div>",
            unsafe_allow_html=True,
        )

        if cnn_benchmark and pick_dom in cnn_benchmark.get("domains", {}):
            b_rows = []
            for bv in cnn_benchmark["domains"][pick_dom].values():
                auc = f"{bv['roc_auc']:.4f}" if bv.get("roc_auc") is not None else "n/a"
                b_rows.append(
                    f"<tr><td><strong>{esc(bv['label'])}</strong><br/><span style='color:#645E55;font-size:0.74rem;'>{bv['params']/1e6:.1f}M · {bv['fp32_size_mb']:.1f} MB</span></td>"
                    f"<td><span class='inline-bar-bg'><span class='inline-bar-fg' style='width:{bv['test_accuracy'] * 100:.1f}%'></span></span>{bv['test_accuracy'] * 100:.1f}%</td>"
                    f"<td class='num'>{bv['test_macro_f1'] * 100:.1f}%</td><td class='num'>{bv['weighted_f1'] * 100:.1f}%</td>"
                    f"<td class='num'>{esc(auc)}</td><td class='num'>{bv['ece_calibrated']:.4f}</td>"
                    f"<td class='num'>{bv['device_latency_ms']:.1f} / {bv['cpu_latency_ms']:.1f} ms</td></tr>"
                )
            st.markdown(
                f'<div tabindex="0" role="region" aria-label="5-CNN benchmark" class="table-wrap">'
                f'<div class="tbl-title">5-CNN Transfer Benchmark (PyTorch/timm frozen · {esc(pick_dom)})</div>'
                f'<table class="ap-table"><thead><tr><th>Backbone</th><th>Test Acc</th><th class="num">Macro F1</th><th class="num">Wtd F1</th><th class="num">ROC-AUC</th><th class="num">ECE</th><th class="num">MPS / CPU</th></tr></thead>'
                f"<tbody>{''.join(b_rows)}</tbody></table></div>",
                unsafe_allow_html=True,
            )

        if trained_metrics and pick_dom in trained_metrics["domains"]:
            dm = trained_metrics["domains"][pick_dom]
            s1, s2 = st.columns(2, gap="medium")
            with s1:
                st.markdown(render_reliability_svg(dm.get("reliability_bins", []), f"Reliability Diagram · {pick_dom}"), unsafe_allow_html=True)
            with s2:
                st.markdown(render_risk_coverage_svg(dm.get("risk_coverage", []), f"Risk-Coverage · {pick_dom}"), unsafe_allow_html=True)

            classes = dm.get("classes", [])
            cm = dm.get("confusion_matrix", [])
            if classes and cm:
                row_max = max(1, max(max(row) for row in cm))
                hdr = "".join(f"<th class='cm-cell'>{esc(c.replace('_', ' '))}</th>" for c in classes)
                b_rows = "".join(
                    f"<tr><th scope='row'>{esc(classes[ri].replace('_', ' '))}</th>"
                    + "".join(f"<td class='cm-cell' style='background:rgba(194,94,58,{0.06 + 0.44 * (v / row_max):.2f});'>{v}</td>" for v in row)
                    + "</tr>"
                    for ri, row in enumerate(cm)
                )
                st.markdown(
                    f'<div tabindex="0" role="region" aria-label="Confusion matrix" class="table-wrap">'
                    f'<div class="tbl-title">Confusion Matrix · {esc(pick_dom)} ({esc(winner_key)})</div>'
                    f'<table class="ap-table"><thead><tr><th>Actual \\ Pred</th>{hdr}</tr></thead><tbody>{b_rows}</tbody></table></div>',
                    unsafe_allow_html=True,
                )

    with st.expander("Roads LOCO, Crops Control, Shortcuts & Hosting"):
        if trained_metrics:
            loco = trained_metrics["domains"].get("roads", {}).get("leave_one_country_out")
            if loco:
                l_rows = "".join(
                    f"<tr><td>{esc(c)}</td><td><span class='inline-bar-bg'><span class='inline-bar-fg' style='width:{v['accuracy']*100:.1f}%'></span></span>{v['accuracy']*100:.1f}%</td><td class='num'>{v['n_test']}</td></tr>"
                    for c, v in loco.items()
                )
                st.markdown(
                    f'<div class="table-wrap"><div class="tbl-title">Roads Leave-One-Country-Out</div>'
                    f'<table class="ap-table"><thead><tr><th>Held-out Source</th><th>Accuracy</th><th class="num">n</th></tr></thead><tbody>{l_rows}</tbody></table></div>',
                    unsafe_allow_html=True,
                )
        if shortcut_metrics:
            s_rows = "".join(
                f"<tr><td><strong>{esc(dom.title())}</strong></td><td class='num'>{v['chance_accuracy']*100:.1f}%</td>"
                f"<td class='num'>{v['metadata_only']['accuracy']*100:.1f}%</td><td class='num'>{v['image_size_only']['accuracy']*100:.1f}%</td>"
                f"<td class='num'>{v['mean_rgb_only']['accuracy']*100:.1f}%</td></tr>"
                for dom, v in shortcut_metrics["domains"].items()
            )
            st.markdown(
                f'<div class="table-wrap"><div class="tbl-title">Mandatory Shortcut Baselines</div>'
                f'<table class="ap-table"><thead><tr><th>Domain</th><th class="num">Chance</th><th class="num">Metadata</th><th class="num">Size</th><th class="num">RGB</th></tr></thead><tbody>{s_rows}</tbody></table></div>',
                unsafe_allow_html=True,
            )
        st.caption("Host free on **share.streamlit.io** → repo `chetx27/sic-project`, branch `main`, main file `app.py`.")


def render_batch_tab(
    backbone_id: str,
    input_size: int,
    clip_model_name: str,
    clip_pretrained: str,
    domain_mode: str,
    custom_labels: List[str],
    device: str,
) -> None:
    batch_files = st.file_uploader(
        "Upload multiple images for batch scoring",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        accept_multiple_files=True,
        key="batch_uploader",
    )
    if not batch_files:
        st.info("Drop 2 or more images here, then click **Run batch scoring**. Models remain idle until you click Run.")
        return

    if st.button("Run batch scoring", type="primary"):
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
                rows.append({
                    "file": uf.name, "sha256": sha, "primary": r.primary_label,
                    "primary_pct": round(r.primary_confidence * 100, 1), "source": r.primary_source,
                    "openclip": r.clip_top5[0].label, "ood_flag": r.trained_is_ood,
                    "uncertain": r.is_uncertain, "latency_ms": r.latency.total_ms,
                })
            except Exception as exc:
                rows.append({
                    "file": uf.name, "sha256": sha, "primary": f"ERROR: {exc}",
                    "primary_pct": 0.0, "source": "error", "openclip": "-",
                    "ood_flag": False, "uncertain": True, "latency_ms": 0.0,
                })
            prog.progress((idx + 1) / len(batch_files))
        st.session_state["last_batch_rows"] = rows

    rows = st.session_state.get("last_batch_rows")
    if rows:
        avg_ms = sum(float(x["latency_ms"]) for x in rows) / max(1, len(rows))
        st.markdown(
            '<div class="grid-4">'
            f'<div class="kpi"><div class="kpi-k">Images</div><div class="kpi-v">{len(rows)}</div></div>'
            f'<div class="kpi"><div class="kpi-k">Avg Latency</div><div class="kpi-v">{avg_ms:.0f} ms</div></div>'
            f'<div class="kpi"><div class="kpi-k">Uncertain</div><div class="kpi-v">{sum(1 for x in rows if x["uncertain"])}</div></div>'
            f'<div class="kpi"><div class="kpi-k">OOD Flagged</div><div class="kpi-v">{sum(1 for x in rows if x["ood_flag"])}</div></div>'
            "</div>",
            unsafe_allow_html=True,
        )
        b_html = "".join(
            f"<tr><td>{esc(r['file'])}</td><td><strong>{esc(r['primary'])}</strong></td>"
            f"<td class='num'>{float(r['primary_pct']):.1f}%</td><td>{esc(r['openclip'])}</td>"
            f"<td class='num'>{float(r['latency_ms']):.0f} ms</td></tr>"
            for r in rows
        )
        st.markdown(
            f'<div tabindex="0" role="region" aria-label="Batch results" class="table-wrap">'
            f'<div class="tbl-title">Batch Output</div>'
            f'<table class="ap-table"><thead><tr><th>File</th><th>Verdict</th><th class="num">Score</th><th>OpenCLIP</th><th class="num">Latency</th></tr></thead><tbody>{b_html}</tbody></table></div>',
            unsafe_allow_html=True,
        )
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        c1, c2, c3 = st.columns(3, gap="small")
        c1.download_button("Download CSV", buf.getvalue(), "fieldlens_batch.csv", "text/csv", width="stretch")
        c2.download_button("Download JSON", json.dumps(rows, indent=2), "fieldlens_batch.json", "application/json", width="stretch")
        if c3.button("Log all to Tracker", width="stretch"):
            for r in rows:
                if r["source"] != "error":
                    log_prediction(
                        filename=str(r["file"]), image_sha256=str(r["sha256"]),
                        primary_label=str(r["primary"]), primary_confidence=float(r["primary_pct"]) / 100.0,
                        primary_source=str(r["source"]), clip_top1=str(r["openclip"]),
                        is_ood=bool(r["ood_flag"]), is_uncertain=bool(r["uncertain"]),
                        latency_ms=float(r["latency_ms"]), backbone_id=backbone_id,
                    )
            st.success("Logged batch entries to Tracker.")


def main() -> None:
    device = get_best_device()
    dev_text = device_label(device)
    manifest_summary = load_json(MANIFEST_SUMMARY_JSON)
    quality_report = load_json(QUALITY_REPORT_JSON)
    trained_metrics = load_json(TRAINED_METRICS_JSON)
    comparison_metrics = load_json(COMPARISON_JSON)
    shortcut_metrics = load_json(SHORTCUT_JSON)
    cnn_benchmark = load_json(CNN_BENCHMARK_JSON)
    track_summary = get_tracking_summary()

    if "selected_sample" not in st.session_state:
        st.session_state["selected_sample"] = None
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "active_result" not in st.session_state:
        st.session_state["active_result"] = None

    with st.sidebar:
        st.markdown("### Models")
        clip_label = st.selectbox("Vision-Language Model", list(OPENCLIP_CHOICES.keys()), index=0)
        clip_model_name, clip_pretrained = OPENCLIP_CHOICES[clip_label]
        backbone_label = st.selectbox("Attribution Backbone", list(BACKBONE_CHOICES.keys()), index=0)
        backbone_id, input_size = BACKBONE_CHOICES[backbone_label]
        domain_mode = st.selectbox("Label Scope", list(DOMAIN_LABELS.keys()), index=0)
        custom_raw = st.text_input("Custom Labels", placeholder="dragonfruit, avocado, kiwi")
        custom_labels = [x.strip() for x in custom_raw.split(",") if x.strip()]

        st.markdown("### Tracking & Explainability")
        auto_log = st.toggle("Auto-log runs to Tracker", value=False)
        enable_gradcam = st.toggle("Attribution overlay", value=True)
        cam_method = st.radio("Method", list(CAM_METHODS), horizontal=True)
        cam_rank_label = st.selectbox("Target timm class", ["Top-1", "Top-2", "Top-3", "Top-4", "Top-5"], index=0)
        cam_target_rank = int(cam_rank_label.split("-")[1]) - 1
        colormap_name = st.selectbox("Colormap", list(COLORMAPS.keys()), index=0)
        cam_alpha = st.slider("Opacity", 0.10, 0.85, 0.45, 0.05)

        st.markdown("### Assistant")
        llm_provider = st.selectbox("Mode", ["Local (No API Key)", "Gemini", "OpenAI", "Groq"], index=0)
        api_key = st.text_input(f"{llm_provider} API Key", type="password") if llm_provider != "Local (No API Key)" else ""
        st.markdown("---")
        st.caption("Models load on demand only. Roads & crops outputs are automated estimates, not professional diagnoses.")

    probe_count = len(list((PROJECT_ROOT / "models" / "classifiers").glob("*.npz")))
    model_chip = "Idle" if st.session_state["active_result"] is None else "Active"
    brand_svg = (
        '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="11" cy="11" r="7"/><line x1="20" y1="20" x2="16.2" y2="16.2"/><circle cx="11" cy="11" r="2.5"/></svg>'
    )
    st.markdown(
        f'<div class="app-bar">'
        f'<div class="brand-group"><div class="brand-mark">{brand_svg}</div>'
        f'<div><h1 class="app-title">FieldLens</h1>'
        f'<p class="app-sub">Identify anything with SigLIP / OpenCLIP, or inspect 19 calibrated dataset classes</p></div></div>'
        f'<div class="chip-row">'
        f'<span class="chip chip-live">● {esc(dev_text)}</span>'
        f'<span class="chip">{probe_count} models</span>'
        f'<span class="chip">{track_summary["total_logged"]} tracked</span>'
        f'<span class="chip">{esc(model_chip)}</span>'
        f"</div></div>",
        unsafe_allow_html=True,
    )

    render_scope_disclaimer(trained_metrics)

    tab_studio, tab_track, tab_data, tab_models, tab_batch, tab_agent = st.tabs(
        ["Studio", "Tracker", "Dataset", "Models", "Batch", "Assistant"]
    )

    with tab_studio:
        up_col, cam_col = st.columns([1.6, 0.4], vertical_alignment="center")
        with up_col:
            uploaded = st.file_uploader(
                "Drop an image to inspect (JPEG, PNG, WEBP, BMP)",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
                label_visibility="collapsed",
            )
        with cam_col:
            use_cam = st.toggle("Webcam", value=False)
            cam_photo = st.camera_input("Camera", label_visibility="collapsed") if use_cam else None

        active_name: Optional[str] = None
        active_bytes: Optional[bytes] = None
        if uploaded is not None:
            active_name, active_bytes = uploaded.name, uploaded.getvalue()
        elif cam_photo is not None:
            active_name, active_bytes = "webcam_capture.jpg", cam_photo.getvalue()
        elif st.session_state.get("selected_sample"):
            sl, sp = st.session_state["selected_sample"]
            p = Path(sp)
            if p.exists():
                active_name, active_bytes = f"{sl.lower().replace(' ', '_')}{p.suffix}", p.read_bytes()

        if active_bytes is None or active_name is None:
            clicked = render_ready_landing(trained_metrics, track_summary)
            if clicked:
                st.session_state["selected_sample"] = clicked
                st.rerun()
        else:
            tl, tr = st.columns([3.2, 0.8], vertical_alignment="center")
            tl.markdown(f"#### Inspecting: `{active_name}`")
            if st.session_state.get("selected_sample") and uploaded is None and cam_photo is None:
                if tr.button("← Samples", key="clear_sample", width="stretch"):
                    st.session_state["selected_sample"] = None
                    st.session_state["cached_run"] = None
                    st.session_state["active_result"] = None
                    st.rerun()

            img_sha = hashlib.sha256(active_bytes).hexdigest()
            run_key = (
                active_name, img_sha, backbone_id, clip_model_name, domain_mode,
                custom_raw, enable_gradcam, cam_method, cam_target_rank, colormap_name, cam_alpha,
            )
            cached_run = st.session_state.get("cached_run")
            if cached_run and cached_run[0] == run_key:
                _, result, overlay, cropped = cached_run
            else:
                with st.spinner("Loading models & analyzing image…"):
                    result, overlay, cropped = classify_image(
                        image=Image.open(io.BytesIO(active_bytes)),
                        timm_bundle=cached_timm(backbone_id, device),
                        clip_bundle=cached_openclip(clip_model_name, clip_pretrained, device),
                        backbone_id=backbone_id,
                        input_size=input_size,
                        domain_mode=domain_mode,
                        custom_labels=custom_labels,
                        device=device,
                        enable_gradcam=enable_gradcam,
                        colormap_name=colormap_name,
                        cam_alpha=cam_alpha,
                        clip_model_label=f"{clip_model_name}/{clip_pretrained}",
                        trained_probes=cached_probes(),
                        cam_method=cam_method,
                        cam_target_rank=cam_target_rank,
                        retrieval_bundle=cached_retrieval(),
                        image_sha256=img_sha,
                    )
                st.session_state["cached_run"] = (run_key, result, overlay, cropped)
                if auto_log:
                    log_prediction(
                        filename=active_name, image_sha256=img_sha,
                        primary_label=result.primary_label, primary_confidence=result.primary_confidence,
                        primary_source=result.primary_source,
                        clip_top1=result.clip_top5[0].label if result.clip_top5 else None,
                        timm_top1=result.timm_top5[0].label if result.timm_top5 else None,
                        trained_domain=result.trained_domain, ood_distance=result.trained_ood_distance,
                        is_ood=result.trained_is_ood, is_uncertain=result.is_uncertain,
                        latency_ms=result.latency.total_ms, backbone_id=result.backbone_id,
                    )
            st.session_state["active_result"] = result
            render_studio_result(active_name, result, overlay, cropped, trained_metrics, shortcut_metrics, llm_provider, api_key)

    with tab_track:
        render_tracker_tab()

    with tab_data:
        render_dataset_tab(quality_report)

    with tab_models:
        render_models_tab(manifest_summary, trained_metrics, comparison_metrics, shortcut_metrics, cnn_benchmark)

    with tab_batch:
        render_batch_tab(backbone_id, input_size, clip_model_name, clip_pretrained, domain_mode, custom_labels, device)

    with tab_agent:
        active_res: Optional[ClassificationResult] = st.session_state.get("active_result")
        st.caption(
            f"Live LLM via **{llm_provider}** (grounded in JSON evidence)"
            if llm_provider != "Local (No API Key)" and api_key.strip()
            else "Local deterministic assistant — answers strictly from active run evidence and committed audit JSON."
        )
        qp_cols = st.columns(3, gap="small")
        chosen_prompt: Optional[str] = None
        for idx, q in enumerate(get_quick_prompts()):
            if qp_cols[idx % 3].button(q, key=f"qp_{idx}", width="stretch"):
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


if __name__ == "__main__":
    main()
