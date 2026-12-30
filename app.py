"""FieldLens — Open-World Visual Intelligence Platform.

Combines calibrated dataset-trained specialist models (19 classes across 4 domains)
with hierarchical open-world vision-language recognition (267 taxonomy concepts
across 6 domains), honest uncertainty outcomes, Grad-CAM/Grad-CAM++ attribution,
optional local multi-object detection, verifiable dataset intelligence, and
consent-gated tracking.

Styled in Crisp Daylight (#F8FAFC canvas, #FFFFFF cards, #0F172A ink, #2563EB cobalt).
All dynamic HTML strings are escaped with html.escape().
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
from fieldlens.active_learning import (
    export_approved_retraining_bundle,
    get_uncertain_queue,
    save_consented_prediction,
)
from fieldlens.datasets import (
    domain_label_map,
    filter_records,
    get_class_gallery_paths,
    load_manifest_records,
    summarize_dataset,
)
from fieldlens.detection import crop_detected_object, draw_detection_boxes, probe_detector_availability
from fieldlens.orchestrator import build_copyable_summary, validate_image_bytes
from fieldlens.taxonomy import Taxonomy, load_taxonomy, resolve_preview_image
from history_store import (
    delete_prediction,
    export_history_csv,
    get_tracking_summary,
    list_predictions,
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

DEFAULT_TRAINED_CLASSES: Dict[str, List[str]] = {
    "animals": ["Butterfly", "Cat", "Chicken", "Cow", "Dog", "Elephant", "Horse", "Sheep", "Spider", "Squirrel"],
    "fruits": ["Apple", "Banana", "Mango", "Orange"],
    "crops": ["Diseased", "Healthy"],
    "roads": ["Cracks", "Normal_Roads", "Potholes"],
}

STATUS_COLORS: Dict[str, str] = {
    "unreviewed": "#64748B",
    "accepted": "#059669",
    "corrected": "#2563EB",
    "rejected": "#DC2626",
    "retrain_candidate": "#D97706",
}

SCOPE_OPTIONS: List[str] = list(DOMAIN_LABELS.keys()) + ["Plants", "General Objects"]

OUTCOME_BADGES: Dict[str, Tuple[str, str, str]] = {
    "confident": ("pill-ok", "Confident match", "card-hero card-hero-trained"),
    "likely": ("pill-info", "Possible identification — verify", "card-hero"),
    "alternatives": ("pill-warn", "Several plausible alternatives", "card-hero card-hero-uncertain"),
    "general_only": ("pill-info", "General category only", "card-hero"),
    "unsupported": ("pill-warn", "Low evidence / unsupported", "card-hero card-hero-uncertain"),
}

st.set_page_config(page_title="FieldLens", layout="wide", initial_sidebar_state="expanded")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


@st.cache_data(show_spinner=False)
def thumb_data_uri(path_str: str, size: Tuple[int, int] = (400, 300)) -> str:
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
def cached_taxonomy() -> Taxonomy:
    return load_taxonomy()


@st.cache_resource(show_spinner=False)
def cached_manifest_records():
    return load_manifest_records()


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


def _image_to_png_bytes(arr_u8: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr_u8).save(buf, format="PNG")
    return buf.getvalue()


def _center_zoom(arr_u8: np.ndarray, factor: float) -> np.ndarray:
    if factor <= 1.01:
        return arr_u8
    h, w = arr_u8.shape[:2]
    nh, nw = max(32, int(round(h / factor))), max(32, int(round(w / factor)))
    y0, x0 = (h - nh) // 2, (w - nw) // 2
    crop = arr_u8[y0 : y0 + nh, x0 : x0 + nw]
    return np.asarray(Image.fromarray(crop).resize((w, h), Image.BICUBIC))


def render_scope_disclaimer(trained_metrics: Optional[dict], tax: Taxonomy) -> None:
    metrics_domains = (trained_metrics or {}).get("domains", {})
    domains_map: Dict[str, List[str]] = {}
    for key in ("animals", "fruits", "crops", "roads"):
        cls_list = metrics_domains.get(key, {}).get("classes") or DEFAULT_TRAINED_CLASSES[key]
        domains_map[key] = [str(c) for c in cls_list]

    total_trained = sum(len(v) for v in domains_map.values())
    total_tax = len(tax.nodes)
    summary_counts = ", ".join(f"{dom.title()} ({len(clss)})" for dom, clss in domains_map.items())
    trained_rows = "".join(
        f"<div><strong>{esc(dom.title())}:</strong> {esc(', '.join(c.replace('_', ' ') for c in clss))}</div>"
        for dom, clss in domains_map.items()
    )
    st.markdown(
        '<div role="note" aria-label="Model scope and upload guide" class="scope-strip">'
        "<details><summary>"
        '<span class="scope-tag">Scope</span>'
        f"<span><strong>{total_trained} dataset-trained classes</strong> ({esc(summary_counts)}) · "
        f"<strong>{total_tax} taxonomy concepts</strong> via Open-World Zero-Shot (birds, flowers, vegetables, vehicles, food &amp; everyday items).</span>"
        '<span class="scope-toggle">Exact list</span>'
        "</summary>"
        '<div class="scope-body">'
        f"<div>{trained_rows}</div>"
        "<div>Only the 19 classes above have supervised specialist heads. Everything else is matched zero-shot "
        "and clearly marked <em>ZERO-SHOT</em> or <em>EXPERIMENTAL</em>. Road and crop outputs are preliminary "
        "visual estimates, not certified engineering or agricultural diagnoses.</div>"
        "</div></details></div>",
        unsafe_allow_html=True,
    )


def render_bars(items, fill_class: str) -> str:
    return "".join(
        f'<div class="s-row">'
        f'<div class="s-head"><span>{esc(p.label.replace("_", " "))}</span><span class="s-pct">{p.percentage:.1f}%</span></div>'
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
        f'<rect x="{i * 10 + 1}" y="{48 - max(2.0, (float(v) / mx) * 44.0):.1f}" width="8" height="{max(2.0, (float(v) / mx) * 44.0):.1f}" rx="1.5" fill="#2563EB" fill-opacity="0.82"/>'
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
            f'<span style="display:inline-flex;align-items:center;gap:0.3rem;margin-right:0.9rem;font-size:0.78rem;color:#334155;">'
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
        f'<line x1="{pad}" y1="{h - pad}" x2="{w - pad}" y2="{pad}" stroke="#CBD5E1" stroke-dasharray="4 3" stroke-width="1"/>'
    ]
    pts = []
    for b in bins:
        if b.get("count", 0) <= 0:
            continue
        cx = pad + float(b["avg_confidence"]) * plot_w
        cy = (h - pad) - float(b["accuracy"]) * plot_h
        r = min(7.0, max(2.8, 2.0 + (b["count"] ** 0.35)))
        elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#059669" fill-opacity="0.9"/>')
        pts.append(f"{cx:.1f},{cy:.1f}")
    if len(pts) >= 2:
        elems.insert(1, f'<polyline fill="none" stroke="#059669" stroke-width="1.8" points="{" ".join(pts)}"/>')
    return (
        f'<div class="chart-box">'
        f'<div class="chart-title"><span>{esc(title)}</span><span>Dashed = perfect</span></div>'
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:185px;display:block;" role="img" aria-label="Reliability diagram">'
        f'<rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#E2E8F0"/>'
        f'{"".join(elems)}'
        f'<text x="{w / 2}" y="{h - 6}" fill="#64748B" font-size="9" text-anchor="middle">Predicted confidence</text>'
        f'<text x="10" y="{h / 2}" fill="#64748B" font-size="9" text-anchor="middle" transform="rotate(-90 10 {h / 2})">Accuracy</text>'
        f"</svg></div>"
    )


def render_risk_coverage_svg(curve: List[Dict[str, float]], title: str) -> str:
    pts = []
    w, h, pad = 260, 175, 28
    plot_w, plot_h = w - 2 * pad, h - 2 * pad
    for p in curve:
        if p.get("count", 0) <= 0:
            continue
        pts.append(f"{pad + float(p['coverage']) * plot_w:.1f},{(h - pad) - float(p['error_rate']) * plot_h:.1f}")
    if not pts:
        return ""
    return (
        f'<div class="chart-box">'
        f'<div class="chart-title"><span>{esc(title)}</span><span>Lower = better</span></div>'
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:185px;display:block;" role="img" aria-label="Risk-coverage curve">'
        f'<rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#E2E8F0"/>'
        f'<polyline fill="none" stroke="#2563EB" stroke-width="2" points="{" ".join(pts)}"/>'
        f'<text x="{w / 2}" y="{h - 6}" fill="#64748B" font-size="9" text-anchor="middle">Coverage</text>'
        f'<text x="10" y="{h / 2}" fill="#64748B" font-size="9" text-anchor="middle" transform="rotate(-90 10 {h / 2})">Error rate</text>'
        f"</svg></div>"
    )


def render_bar_svg(counts: Dict[str, int], title: str) -> str:
    items = list(counts.items())
    if not items:
        return ""
    mx = max(1, max(v for _, v in items))
    bh = max(135, len(items) * 26 + 18)
    rows = []
    for i, (lbl, val) in enumerate(items):
        y = 10 + i * 26
        bw = (val / mx) * 140.0
        rows.append(
            f'<text x="106" y="{y + 12}" fill="#334155" font-size="10" text-anchor="end">{esc(str(lbl).replace("_", " "))}</text>'
            f'<rect x="114" y="{y + 2}" width="{max(2.0, bw):.1f}" height="14" rx="4" fill="#2563EB" fill-opacity="0.86"/>'
            f'<text x="{120 + max(2.0, bw):.1f}" y="{y + 12}" fill="#0F172A" font-size="10" font-weight="600">{val}</text>'
        )
    return (
        f'<div class="chart-box">'
        f'<div class="chart-title"><span>{esc(title)}</span><span>n = {sum(v for _, v in items):,}</span></div>'
        f'<svg viewBox="0 0 300 {bh}" style="width:100%;height:{bh}px;display:block;" role="img" aria-label="Bar chart">{"".join(rows)}</svg>'
        f"</div>"
    )


def render_threshold_sim_svg(curve: List[Dict[str, float]], active_pt: Dict[str, float], title: str) -> str:
    pts = []
    w, h, pad = 260, 180, 28
    plot_w, plot_h = w - 2 * pad, h - 2 * pad
    for p in curve:
        if p.get("count", 0) <= 0:
            continue
        pts.append(f"{pad + float(p['coverage']) * plot_w:.1f},{(h - pad) - float(p['error_rate']) * plot_h:.1f}")
    if not pts:
        return ""
    ax = pad + float(active_pt["coverage"]) * plot_w
    ay = (h - pad) - float(active_pt["error_rate"]) * plot_h
    return (
        f'<div class="chart-box">'
        f'<div class="chart-title"><span>{esc(title)}</span><span>Threshold {float(active_pt["threshold"]):.2f}</span></div>'
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:195px;display:block;" role="img" aria-label="Interactive risk-coverage curve">'
        f'<rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#E2E8F0"/>'
        f'<line x1="{ax:.1f}" y1="{pad}" x2="{ax:.1f}" y2="{h - pad}" stroke="#059669" stroke-dasharray="3 3" stroke-opacity="0.7" stroke-width="1.2"/>'
        f'<polyline fill="none" stroke="#2563EB" stroke-width="2.2" points="{" ".join(pts)}"/>'
        f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="5.5" fill="#059669" stroke="#FFFFFF" stroke-width="1.8"/>'
        f'<text x="{w / 2}" y="{h - 6}" fill="#64748B" font-size="9" text-anchor="middle">Coverage (% images answered)</text>'
        f'<text x="10" y="{h / 2}" fill="#64748B" font-size="9" text-anchor="middle" transform="rotate(-90 10 {h / 2})">Error rate</text>'
        f"</svg></div>"
    )


def render_mystery_quiz(trained_metrics: Optional[dict]) -> Optional[Tuple[str, str]]:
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
    distractors = [c for _, c, _ in pool if c != target_cls]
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
            '<p style="margin:0 0 0.7rem 0;font-size:0.9rem;color:#334155;">'
            "Guess the trained dataset label before running the model.</p></div>",
            unsafe_allow_html=True,
        )
        ans = st.session_state.get("quiz_answered")
        opt_cols = st.columns(2, gap="small")
        for idx, opt in enumerate(options):
            if opt_cols[idx % 2].button(opt.replace("_", " "), key=f"quiz_opt_{rnd}_{opt}", width="stretch", disabled=ans is not None):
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
            if ac2.button("Inspect in Studio", key=f"quiz_inspect_{rnd}", width="stretch"):
                inspect_click = (clean_target, str(target_path))
    return inspect_click


def render_minimal_studio_landing(tax: Taxonomy) -> Optional[Tuple[str, str]]:
    """Calm, minimal upload-first landing screen with sample photos below."""
    st.markdown(
        '<div class="grid-2" style="margin-top:0.35rem;">'
        '<div class="guide-card"><div class="guide-k guide-k-ok">Specialist Engine · 19 Trained Classes</div>'
        '<p class="guide-text">Calibrated heads for <strong>Animals</strong> (10), <strong>Fruits</strong> (Apple, Banana, Mango, Orange), '
        '<strong>Crops</strong> (Healthy / Diseased), and <strong>Roads</strong> (Cracks, Normal, Potholes).</p></div>'
        f'<div class="guide-card"><div class="guide-k guide-k-open">Open-World Engine · {len(tax.nodes)} Concepts</div>'
        '<p class="guide-text">Birds, flowers, vegetables, trees, vehicles, food, household items, or landscapes. '
        'Uncertain guesses return <em>Possible identification</em> instead of forcing an answer.</p></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-hd"><h4>Sample Images</h4>'
        "<span>Click any photo to run the full pipeline — browse all 267 classes in Explore</span></div>",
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
    return clicked


def render_task_breakdown(tasks: List[Dict[str, object]], heading: str) -> None:
    cards = []
    for t in tasks:
        st_code = str(t.get("status", "ZERO-SHOT"))
        score_str = ""
        if t.get("score") is not None:
            score_str = f" · {float(t['score']) * 100:.0f}%"
        cards.append(
            f'<div class="task-item">'
            f'<div class="task-head"><span class="task-name">{esc(t.get("task_name", ""))}</span>'
            f'<span class="badge-xs badge-{esc(st_code)}">{esc(st_code.replace("_", " "))}</span></div>'
            f'<div class="task-val">{esc(t.get("label", ""))}{esc(score_str)}</div>'
            f'<div class="task-note">{esc(t.get("note", ""))}</div>'
            f"</div>"
        )
    st.markdown(
        f'<div class="eyebrow" style="margin-top:0.2rem;">{esc(heading)}</div>'
        f'<div class="task-list">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )


def render_studio_result(
    filename: str,
    original_pil: Image.Image,
    result: ClassificationResult,
    overlay: Optional[np.ndarray],
    cropped_rgb: np.ndarray,
    trained_metrics: Optional[dict],
    shortcut_metrics: Optional[dict],
    llm_provider: str,
    api_key: str,
) -> None:
    col_stage, col_deck = st.columns([1.15, 1.0], gap="large")
    cam_tgt = result.cam_target_label or (result.timm_top5[0].label if result.timm_top5 else "top class")

    with col_stage:
        view_options = ["Input RGB"]
        if overlay is not None:
            view_options = ["Side by Side", result.cam_method, "Input RGB"]
        if result.detector_available and result.detector_objects:
            view_options.append("Detected Objects")

        vc1, vc2 = st.columns([1.6, 0.7], vertical_alignment="center")
        view = vc1.radio(
            f"View {filename}",
            view_options,
            horizontal=True,
            key=f"view_{filename}_{result.backbone_id}_{result.cam_method}_{cam_tgt}",
            label_visibility="collapsed",
        )
        zoom = vc2.select_slider(
            "Zoom",
            options=[1.0, 1.5, 2.0],
            value=1.0,
            format_func=lambda v: f"{v:.1f}×" if v > 1.0 else "1×",
            key=f"zoom_{filename}_{result.image_sha256}",
            label_visibility="collapsed",
        )

        export_arr = _center_zoom(overlay if overlay is not None else cropped_rgb, zoom)
        if view == "Side by Side" and overlay is not None:
            c1, c2 = st.columns(2, gap="small")
            c1.image(_center_zoom(cropped_rgb, zoom), caption="Input RGB (384×384 crop)", width="stretch")
            c2.image(_center_zoom(overlay, zoom), caption=f"{result.cam_method} · {cam_tgt}", width="stretch")
        elif view == result.cam_method and overlay is not None:
            st.image(_center_zoom(overlay, zoom), caption=f"{result.cam_method} · {cam_tgt} (model activation)", width="stretch")
        elif view == "Detected Objects" and result.detector_objects:
            from fieldlens.detection import DetectionObject

            objs = [
                DetectionObject(
                    label=str(o["label"]),
                    confidence=float(o["confidence"]),
                    bbox_xyxy=tuple(int(v) for v in o["bbox_xyxy"]),
                    description=str(o.get("description", "")),
                )
                for o in result.detector_objects
            ]
            boxed = np.asarray(draw_detection_boxes(original_pil, objs))
            st.image(boxed, caption=f"{len(objs)} detected object(s)", width="stretch")
            export_arr = boxed
            pick_obj_idx = st.selectbox(
                "Inspect detected object",
                list(range(len(objs))),
                format_func=lambda i: f"#{i+1} {objs[i].label} ({objs[i].confidence*100:.0f}%)",
                key=f"det_pick_{filename}",
            )
            st.image(crop_detected_object(original_pil, objs[pick_obj_idx]), caption=objs[pick_obj_idx].description, width=240)
        else:
            st.image(_center_zoom(cropped_rgb, zoom), caption="Preprocessed RGB input", width="stretch")
            if result.gradcam_error:
                st.warning(f"{result.cam_method} unavailable: {result.gradcam_error}")

        dl_png_col, cap_col = st.columns([0.9, 2.1], vertical_alignment="center")
        dl_png_col.download_button(
            "Download annotated PNG",
            data=_image_to_png_bytes(export_arr),
            file_name=f"{Path(filename).stem}_fieldlens.png",
            mime="image/png",
            key=f"dl_png_{filename}_{result.image_sha256}_{view}_{zoom}",
            width="stretch",
        )
        cam_note = ""
        if result.cam_stats:
            cs = result.cam_stats
            cam_note = f"Peak **{cs['peak_quadrant']}** (`{cs['peak_x_pct']:.0f}%, {cs['peak_y_pct']:.0f}%`) · center/border **{cs['center_vs_border_ratio']:.2f}×**"
        cap_col.caption(f"{result.image_width}×{result.image_height} px · {result.input_mode} → RGB" + (f" · {cam_note}" if cam_note else ""))

        if not result.detector_available:
            st.markdown(
                f'<div class="info-banner"><strong>Whole-image mode:</strong> {esc(result.detector_status)}</div>',
                unsafe_allow_html=True,
            )

        lat = result.latency
        st.markdown(
            '<div class="grid-4">'
            f'<div class="kpi"><div class="kpi-k">Preprocess</div><div class="kpi-v">{lat.preprocess_ms:.0f} ms</div></div>'
            f'<div class="kpi"><div class="kpi-k">timm pass</div><div class="kpi-v">{lat.timm_forward_ms:.0f} ms</div></div>'
            f'<div class="kpi"><div class="kpi-k">Open-World</div><div class="kpi-v">{lat.clip_forward_ms:.0f} ms</div></div>'
            f'<div class="kpi"><div class="kpi-k">{esc(result.cam_method)}</div><div class="kpi-v">{lat.gradcam_ms:.0f} ms</div></div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(render_luminance_histogram_svg(cropped_rgb), unsafe_allow_html=True)

    with col_deck:
        pill_cls, outcome_txt, hero_cls = OUTCOME_BADGES.get(
            result.outcome_code, ("pill-info", result.outcome_code.title(), "card-hero")
        )
        display_title = result.primary_label.replace("_", " ")
        if result.outcome_code == "likely" and not display_title.lower().startswith("possible identification"):
            display_title = f"Possible identification: {display_title}"
        elif result.outcome_code == "unsupported":
            display_title = "Unrecognized / low evidence"

        ood_pill = (
            f'<span class="pill-warn">OOD dist {result.trained_ood_distance:.3f}</span>'
            if result.trained_is_ood and result.trained_ood_distance is not None
            else ""
        )
        sig_note = f" · SigLIP sigmoid {result.siglip_max_sigmoid * 100:.0f}%" if result.siglip_max_sigmoid is not None else ""
        score_kind_tag = (
            "classifier probability"
            if result.verdict_kind == "trained_match"
            else "relative zero-shot score"
        )
        lineage_html = (
            f'<div class="lineage-bar">{esc(result.lineage_text)}</div>'
            if result.lineage_text
            else ""
        )
        explain_html = (
            f'<p class="plain-explain">{esc(result.plain_explanation)}</p>'
            if result.plain_explanation
            else ""
        )
        st.markdown(
            f'<div class="{hero_cls}">'
            f'<div class="eyebrow">{esc(result.primary_source)}</div>'
            f'<div class="verdict">{esc(display_title)}</div>'
            f"{lineage_html}"
            f'<div class="meta-line">{result.primary_confidence * 100:.1f}% {esc(score_kind_tag)}{esc(sig_note)} · Total {result.latency.total_ms:.0f} ms</div>'
            f"{explain_html}"
            f'<span class="{pill_cls}">{esc(outcome_txt)}</span>{ood_pill}'
            f"</div>",
            unsafe_allow_html=True,
        )

        if result.disagreement_note:
            st.markdown(
                f'<div class="disagree-banner"><strong>Model disagreement detected:</strong> {esc(result.disagreement_note)}</div>',
                unsafe_allow_html=True,
            )

        if result.task_breakdown:
            heading = (
                "Crop Task Breakdown (Species · Health · Symptom · Caveat)"
                if (result.trained_domain == "crops" or "crop" in result.lineage_text.lower() or "leaf" in result.lineage_text.lower())
                else "Road Task Breakdown (Surface · Defect · Localization · Severity)"
            )
            render_task_breakdown(result.task_breakdown, heading)

        if result.reference_image_path:
            ref_path = PROJECT_ROOT / result.reference_image_path
            ref_uri = thumb_data_uri(str(ref_path), (160, 120))
            if ref_uri:
                st.markdown(
                    f'<div class="ref-strip"><img src="{ref_uri}" alt="Reference sample">'
                    f'<div><div class="eyebrow" style="margin:0;">Dataset Reference</div>'
                    f'<div style="font-size:0.84rem;color:#334155;"><code>{esc(result.reference_image_path)}</code></div></div></div>',
                    unsafe_allow_html=True,
                )

        # Consent-gated quick save & correction
        act_c1, act_c2 = st.columns([1.0, 1.0], gap="small")
        if act_c1.button("Save to Tracker (consent)", key=f"save_hist_{filename}_{result.image_sha256}", width="stretch"):
            row_id = save_consented_prediction(
                consent_granted=True,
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
            st.success(f"Saved as Tracker #{row_id}. Review inside Tracker tab.")

        with act_c2.popover("Suggest correction", width="stretch"):
            corr_lbl = st.text_input("Actual label", placeholder="e.g. Scarlet Macaw", key=f"corr_lbl_{filename}_{result.image_sha256}")
            corr_note = st.text_input("Why / notes", placeholder="optional", key=f"corr_note_{filename}_{result.image_sha256}")
            if st.button("Save correction (no auto-train)", key=f"corr_btn_{filename}_{result.image_sha256}"):
                if corr_lbl.strip():
                    rid = save_consented_prediction(
                        consent_granted=True,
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
                    if rid is not None:
                        update_feedback(rid, feedback_status="retrain_candidate", human_label=corr_lbl, notes=corr_note)
                        st.success(f"Saved as review candidate #{rid}.")
                else:
                    st.warning("Enter a label first.")

        panels = ["Open-World VLM", "ImageNet-1K"]
        if result.trained_top5:
            panels.insert(0, "Specialist Model")
        chosen = st.radio(
            f"Model panel {filename}",
            panels,
            horizontal=True,
            key=f"panel_{filename}_{result.backbone_id}_{result.clip_model_id}",
            label_visibility="collapsed",
        )
        if chosen == "Specialist Model" and result.trained_top5:
            warn = f'<div class="pill-warn">{esc(result.trained_warning)}</div>' if result.trained_warning else ""
            ood_txt = f"{result.trained_ood_distance:.3f}" if result.trained_ood_distance is not None else "n/a"
            st.markdown(
                f'<div class="card"><div class="eyebrow">Classifier probability · {esc(result.trained_domain)} head · OOD dist {esc(ood_txt)}</div>'
                f'{render_bars(result.trained_top5, "s-fill-probe")}{warn}</div>',
                unsafe_allow_html=True,
            )
        elif chosen == "Open-World VLM":
            st.markdown(
                f'<div class="card"><div class="eyebrow">Zero-shot relative score · {esc(result.clip_model_id)}</div>'
                f'{render_bars(result.clip_top5, "s-fill-clip")}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="card"><div class="eyebrow">ImageNet-1K softmax · {esc(result.backbone_id)}</div>'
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
                f'<div class="media-title">{esc(nb.label.replace("_", " "))}</div>'
                f'<div class="media-meta">{esc(nb.domain)} · {esc(nb.source)}</div>'
                f"</div></article>"
            )
        st.markdown(f'<div class="grid-5">{"".join(n_cards)}</div>', unsafe_allow_html=True)

    # Collapsed technical details expander by default (progressive disclosure)
    with st.expander("Technical details (models, score scales, summary & JSON)"):
        st.markdown("**Copyable summary**")
        summary_txt = result.copyable_summary or build_copyable_summary(result.to_json_dict())
        st.code(summary_txt, language="text")

        td1, td2 = st.columns(2, gap="medium")
        with td1:
            st.markdown(
                f"- **Device:** `{result.device}`\n"
                f"- **Open-World Model:** `{result.clip_model_id}` (entropy `{result.clip_entropy_norm:.3f}`)\n"
                f"- **Attribution Backbone:** `{result.backbone_id}` (entropy `{result.timm_entropy_norm:.3f}`)\n"
                f"- **Grad-CAM Method / Target:** `{result.cam_method}` → `{cam_tgt}`\n"
                f"- **Detector Available:** `{result.detector_available}`\n"
                f"- **SHA-256:** `{(result.image_sha256 or '')[:16]}…`"
            )
        with td2:
            if result.score_type_note:
                st.markdown("**Why scores are kept on separate scales:**")
                for k, v in result.score_type_note.items():
                    st.markdown(f"- `{k}`: {v}")
        if result.branch_top3:
            st.markdown(
                "**Top coarse branches:** "
                + ", ".join(f"`{b['canonical_name']}` ({b['relative_score']*100:.1f}% rel, cos {b['cosine_similarity']:.3f})" for b in result.branch_top3)
            )
        payload = json.dumps(result.to_json_dict(), indent=2)
        st.code(payload, language="json")
        st.download_button(
            "Download full JSON report",
            data=payload,
            file_name=f"{Path(filename).stem}_report.json",
            mime="application/json",
            key=f"dl_{filename}_{result.latency.total_ms}",
        )


def render_explore_tab(tax: Taxonomy, trained_metrics: Optional[dict]) -> Optional[Tuple[str, str]]:
    """Searchable hierarchical taxonomy browser + Spot the Class quiz."""
    counts = tax.status_counts()
    st.markdown(
        '<div class="grid-5">'
        f'<div class="kpi"><div class="kpi-k">Total Concepts</div><div class="kpi-v">{len(tax.nodes)}</div><div class="kpi-sub">6 domains</div></div>'
        f'<div class="kpi"><div class="kpi-k">Trained</div><div class="kpi-v">{counts.get("TRAINED", 0)}</div><div class="kpi-sub">Specialist heads</div></div>'
        f'<div class="kpi"><div class="kpi-k">Zero-Shot</div><div class="kpi-v">{counts.get("ZERO-SHOT", 0)}</div><div class="kpi-sub">Open-vocabulary</div></div>'
        f'<div class="kpi"><div class="kpi-k">Experimental</div><div class="kpi-v">{counts.get("EXPERIMENTAL", 0)}</div><div class="kpi-sub">Verify carefully</div></div>'
        f'<div class="kpi"><div class="kpi-k">Not Supported</div><div class="kpi-v">{counts.get("NOT_YET_SUPPORTED", 0)}</div><div class="kpi-sub">Documented gaps</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    f1, f2, f3 = st.columns([1.8, 1.0, 1.0], gap="small")
    q = f1.text_input("Search species, fruits, plants, diseases, defects, or objects", placeholder="parrot, blight, hibiscus, mango…", key="exp_q")
    dom_filter = f2.selectbox(
        "Domain",
        ["all"] + sorted(tax.domain_meta.keys()),
        format_func=lambda k: "All domains" if k == "all" else tax.domain_meta[k]["title"],
        key="exp_dom",
    )
    st_filter = f3.selectbox(
        "Support status",
        ["all", "TRAINED", "ZERO-SHOT", "EXPERIMENTAL", "NOT_YET_SUPPORTED"],
        format_func=lambda k: "All statuses" if k == "all" else k.replace("_", " "),
        key="exp_stat",
    )

    hits = tax.search(query=q, domain=dom_filter, status=st_filter)
    st.caption(f"Showing {min(len(hits), 60)} of {len(hits)} matching taxonomy concepts.")
    if not hits:
        st.info("No taxonomy concepts match your search. Try a broader term or reset filters.")
    else:
        cards = []
        for n in hits[:60]:
            prev = resolve_preview_image(n, PROJECT_ROOT)
            img_html = f'<img src="{thumb_data_uri(str(prev), (320, 200))}" alt="{esc(n.canonical_name)}">' if prev else ""
            sci_html = f'<div class="taxon-sci">{esc(n.scientific_name)}</div>' if n.scientific_name else ""
            syn_txt = f" · Also: {', '.join(n.synonyms[:3])}" if n.synonyms else ""
            meth_txt = ", ".join(n.recognition_methods) if n.recognition_methods else "none yet"
            cards.append(
                f'<article class="taxon-card">{img_html}'
                f'<div class="taxon-head"><div class="taxon-title">{esc(n.canonical_name)}</div>'
                f'<span class="badge-xs badge-{esc(n.support_status)}">{esc(n.support_status.replace("_", " "))}</span></div>'
                f"{sci_html}"
                f'<div style="font-size:0.72rem;color:#64748B;">{esc(tax.lineage_text(n.id))}</div>'
                f'<p class="taxon-desc">{esc(n.description)}{esc(syn_txt)}</p>'
                f'<div class="taxon-meta">Methods: <code>{esc(meth_txt)}</code></div>'
                f"</article>"
            )
        st.markdown(f'<div class="taxon-grid">{"".join(cards)}</div>', unsafe_allow_html=True)

    st.markdown("---")
    return render_mystery_quiz(trained_metrics)


def render_dataset_tab(quality: Optional[dict]) -> None:
    records = cached_manifest_records()
    summary = summarize_dataset(records, quality)
    tot_imgs = summary["total_images"]
    st.markdown(
        '<div class="grid-5">'
        f'<div class="kpi"><div class="kpi-k">Images</div><div class="kpi-v">{tot_imgs:,}</div><div class="kpi-sub">Manifest verified</div></div>'
        f'<div class="kpi"><div class="kpi-k">Trained Classes</div><div class="kpi-v">{summary["verified_classes"]}</div><div class="kpi-sub">4 domains</div></div>'
        f'<div class="kpi"><div class="kpi-k">PlantVillage Sub-Labels</div><div class="kpi-v">{summary["plantvillage_sublabel_count"]}</div><div class="kpi-sub">Verified from filenames</div></div>'
        f'<div class="kpi"><div class="kpi-k">Corrupt</div><div class="kpi-v">{summary["corrupted_or_missing"]}</div><div class="kpi-sub">Full PIL decode</div></div>'
        f'<div class="kpi"><div class="kpi-k">Near-Dup Leaks</div><div class="kpi-v">{(quality or {}).get("totals", {}).get("near_dup_cross_split", 0)}</div><div class="kpi-sub">Cross-split dHash≤2</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    if summary["plantvillage_missing_from_train"]:
        st.markdown(
            f'<div class="note-banner"><strong>Split Gap Detected (Crops):</strong> '
            f'{len(summary["plantvillage_missing_from_train"])} PlantVillage sub-labels have 0 images in <code>train</code> '
            f'(e.g. {esc(", ".join(summary["plantvillage_missing_from_train"][:4]))}). '
            f'Roads missing from <code>test</code>: {esc(", ".join(summary["roads_missing_from_test"])) or "none"}.</div>',
            unsafe_allow_html=True,
        )

    # Interactive manifest filter & preview
    st.markdown('<div class="section-hd"><h4>Explore Verified Manifest</h4><span>Filter across all 10,499 tracked images</span></div>', unsafe_allow_html=True)
    dmap = domain_label_map(records)
    fc1, fc2, fc3, fc4, fc5 = st.columns([1.0, 1.0, 0.9, 1.0, 1.3], gap="small")
    f_dom = fc1.selectbox("Domain", ["all"] + sorted(dmap.keys()), key="ds_f_dom")
    lbl_opts = ["all"] + (dmap[f_dom] if f_dom != "all" else sorted({x for v in dmap.values() for x in v}))
    f_lbl = fc2.selectbox("Class", lbl_opts, key="ds_f_lbl")
    f_split = fc3.selectbox("Split", ["all", "train", "validation", "test"], key="ds_f_split")
    f_lic = fc4.selectbox("Licence", ["all", "verified", "unverified"], key="ds_f_lic")
    f_q = fc5.text_input("Search filename / species / country", placeholder="Apple, Norway, Tomato…", key="ds_f_q")

    matched = filter_records(records, domain=f_dom, label=f_lbl, split=f_split, licence_mode=f_lic, search=f_q, limit=50)
    if matched:
        rows_html = "".join(
            f"<tr><td>{esc(r.domain)}</td><td><strong>{esc(r.label.replace('_', ' '))}</strong></td>"
            f"<td>{esc(r.sub_label or r.species_or_source)}</td><td><code>{esc(r.split)}</code></td>"
            f"<td class='num'>{r.width}×{r.height}</td>"
            f"<td>{'Verified' if 'UNVERIFIED' not in r.licence.upper() else 'Review'}</td></tr>"
            for r in matched[:25]
        )
        st.markdown(
            f'<div tabindex="0" role="region" aria-label="Filtered manifest preview" class="table-wrap">'
            f'<div class="tbl-title">Showing {min(25, len(matched))} of {len(matched)}+ matched rows</div>'
            f'<table class="ap-table"><thead><tr><th>Domain</th><th>Class</th><th>Sub-label / Source</th><th>Split</th><th class="num">Size</th><th>Licence</th></tr></thead>'
            f"<tbody>{rows_html}</tbody></table></div>",
            unsafe_allow_html=True,
        )
    else:
        st.info("No manifest records match those filters.")

    # Verifiable PlantVillage 38 sub-labels & Roads/Fruits breakdowns
    c1, c2 = st.columns([1.2, 0.8], gap="medium")
    with c1:
        pv_rows = "".join(
            f"<tr><td>{esc(item['sub_label'])}</td><td class='num'>{item['count']}</td>"
            f"<td><span class='badge-xs {'badge-TRAINED' if item['in_train'] else 'badge-EXPERIMENTAL'}'>{'In train' if item['in_train'] else 'Missing in train'}</span></td></tr>"
            for item in summary["plantvillage_sublabels"]
        )
        st.markdown(
            f'<div tabindex="0" role="region" aria-label="PlantVillage sub-labels" class="table-wrap" style="max-height:360px;overflow-y:auto;">'
            f'<div class="tbl-title">Verifiable PlantVillage Sub-Labels ({summary["plantvillage_sublabel_count"]})</div>'
            f'<table class="ap-table"><thead><tr><th>Species · Condition</th><th class="num">Images</th><th>Train Coverage</th></tr></thead>'
            f"<tbody>{pv_rows}</tbody></table></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(render_bar_svg(summary["roads_sources"], "Roads Country / Source Breakdown"), unsafe_allow_html=True)
        st.markdown(
            '<div class="card">'
            '<div class="eyebrow">Fruits Resolution Split</div>'
            f'<div style="font-size:0.9rem;color:#0F172A;"><strong>{summary["fruits_100x100"]:,}</strong> images at <code>100×100</code> cut-outs (Fruits-360) · '
            f'<strong>{summary["fruits_non_100x100"]:,}</strong> non-100×100 photos (unverified licence)</div></div>',
            unsafe_allow_html=True,
        )

    # Real local class gallery
    st.markdown('<div class="section-hd"><h4>Real Sample Gallery</h4><span>From local samples/ and dataset/raw/ when available</span></div>', unsafe_allow_html=True)
    gc1, gc2 = st.columns([1.0, 1.0], gap="small")
    g_dom = gc1.selectbox("Gallery domain", sorted(dmap.keys()), key="gal_dom_sel")
    g_lbl = gc2.selectbox("Gallery class", dmap[g_dom], key="gal_lbl_sel")
    g_paths = get_class_gallery_paths(records, g_dom, g_lbl, max_items=5, project_root=PROJECT_ROOT)
    g_cards = [
        f'<article class="media-card"><img src="{thumb_data_uri(str(p), (340, 255))}" alt="{esc(g_lbl)}">'
        f'<div class="media-body"><div class="media-title">{esc(g_lbl.replace("_", " "))}</div>'
        f'<div class="media-meta">{esc(p.name[:28])}</div></div></article>'
        for p in g_paths
    ]
    st.markdown(f'<div class="grid-5">{"".join(g_cards)}</div>', unsafe_allow_html=True)

    with st.expander("Licences, Quality Stats & Contact Sheet"):
        lic_rows = "".join(
            f"<tr><td>{esc(it['domain'])}</td><td>{esc(it['licence'])}</td><td class='num'>{it['count']:,}</td></tr>"
            for it in summary["licence_detail"]
        )
        st.markdown(
            f'<div class="table-wrap"><div class="tbl-title">Licence Audit</div>'
            f'<table class="ap-table"><thead><tr><th>Domain</th><th>Licence Status</th><th class="num">Images</th></tr></thead><tbody>{lic_rows}</tbody></table></div>',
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
    det_rep = probe_detector_availability()
    det_badge = f"Ready ({det_rep.backend})" if det_rep.available else "Unavailable offline"
    det_cls = "badge-TRAINED" if det_rep.available else "badge-NOT_YET_SUPPORTED"
    st.markdown(
        '<div class="role-grid">'
        '<div class="role-card"><div class="eyebrow">01 · Specialist</div>'
        '<div class="taxon-title">Calibrated Probes (19 classes)</div>'
        '<span class="badge-xs badge-TRAINED" style="margin:0.35rem 0;">Active · .npz</span>'
        '<p class="taxon-desc">Temperature-scaled linear/MLP heads over Animals, Fruits, Crops, and Roads using ViT-B-32 + ConvNeXt features.</p></div>'
        '<div class="role-card"><div class="eyebrow">02 · Open-World</div>'
        '<div class="taxon-title">SigLIP / OpenCLIP VLM</div>'
        '<span class="badge-xs badge-ZERO-SHOT" style="margin:0.35rem 0;">Active · 267 nodes</span>'
        '<p class="taxon-desc">Two-stage hierarchical zero-shot router with cached text prototypes across all 6 domains and custom prompts.</p></div>'
        '<div class="role-card"><div class="eyebrow">03 · Attribution</div>'
        '<div class="taxon-title">Grad-CAM / Grad-CAM++</div>'
        '<span class="badge-xs badge-ZERO-SHOT" style="margin:0.35rem 0;">Active · timm</span>'
        '<p class="taxon-desc">Visualizes ConvNeXt/EfficientNetV2 activation maps — indicates attention regions, never proof of causality.</p></div>'
        '<div class="role-card"><div class="eyebrow">04 · Multi-Object</div>'
        '<div class="taxon-title">Local Detector Hook</div>'
        f'<span class="badge-xs {det_cls}" style="margin:0.35rem 0;">{esc(det_badge)}</span>'
        '<p class="taxon-desc">Optional YOLO / torchvision adapter. Never fabricates bounding boxes when local weights are absent.</p></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    domains_data = (trained_metrics or {}).get("domains", {})
    if domains_data:
        st.markdown(
            '<div class="section-hd"><h4>Confidence Gate Simulator</h4>'
            "<span>Test how abstaining on low-confidence predictions trades coverage for accuracy</span></div>",
            unsafe_allow_html=True,
        )
        pick_key = st.radio(
            "Simulate domain",
            ["animals", "fruits", "crops", "roads"],
            format_func=lambda k: f"{k.title()} ({len(domains_data.get(k, {}).get('classes', []))})",
            horizontal=True,
            key="models_sim_dom",
            label_visibility="collapsed",
        )
        dm = domains_data.get(pick_key, {})
        left_col, right_col = st.columns([1.15, 1.0], gap="large")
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
                f'<div class="eyebrow">{esc(pick_key.title())} · Model vs Strongest Shortcut Baseline</div>'
                '<div class="vs-row">'
                f'<span class="vs-label">{esc(dm.get("winner", "Model"))}</span>'
                f'<div class="vs-track"><div class="vs-fill-model" style="width:{model_acc * 100:.1f}%"></div></div>'
                f'<span class="vs-pct">{model_acc * 100:.1f}%</span></div>'
                '<div class="vs-row">'
                f'<span class="vs-label">{esc(best_sb_lbl)}</span>'
                f'<div class="vs-track"><div class="vs-fill-short" style="width:{best_sb_val * 100:.1f}%"></div></div>'
                f'<span class="vs-pct">{best_sb_val * 100:.1f}%</span></div>'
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
            st.markdown(f'<div class="mini-grid">{"".join(cls_cards)}</div>', unsafe_allow_html=True)

        with right_col:
            rc_curve = [p for p in dm.get("risk_coverage", []) if int(p.get("count", 0)) > 0]
            if rc_curve:
                thr = st.slider("Abstain when top confidence is below", 0.0, 0.95, 0.60, 0.05, key=f"models_thr_{pick_key}")
                active_pt = min(rc_curve, key=lambda p: abs(float(p["threshold"]) - thr))
                n_total = int(dm.get("n_test", active_pt["count"]))
                n_kept = int(active_pt["count"])
                acc_kept = (1.0 - float(active_pt["error_rate"])) * 100.0
                st.markdown(render_threshold_sim_svg(dm.get("risk_coverage", []), active_pt, f"Confidence Gate · {pick_key.title()}"), unsafe_allow_html=True)
                st.markdown(
                    '<div class="grid-3">'
                    f'<div class="kpi"><div class="kpi-k">Coverage</div><div class="kpi-v">{float(active_pt["coverage"]) * 100:.1f}%</div><div class="kpi-sub">{n_kept}/{n_total}</div></div>'
                    f'<div class="kpi"><div class="kpi-k">Accuracy</div><div class="kpi-v">{acc_kept:.1f}%</div><div class="kpi-sub">Kept imgs</div></div>'
                    f'<div class="kpi"><div class="kpi-k">Abstained</div><div class="kpi-v">{max(0, n_total - n_kept)}</div><div class="kpi-sub">Deferred</div></div>'
                    "</div>",
                    unsafe_allow_html=True,
                )

    with st.expander("Technical benchmarks, confusion matrices, LOCO & Colab Keras notes"):
        total_imgs = f"{manifest_summary['total_images']:,}" if manifest_summary else "—"
        if trained_metrics:
            r = trained_metrics.get("router", {})
            rows_html = []
            for dom, stats in trained_metrics["domains"].items():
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
                f'<div class="table-wrap"><div class="tbl-title">Winning Specialist Probes ({esc(total_imgs)} images · Router {r.get("test_accuracy", 0)*100:.1f}%)</div>'
                f'<table class="ap-table"><thead><tr><th>Domain</th><th>Winner</th><th class="num">Test Acc (95% CI)</th>'
                f'<th class="num">Macro F1</th><th class="num">ECE (Raw → Cal)</th><th class="num">Best Shortcut</th></tr></thead>'
                f"<tbody>{''.join(rows_html)}</tbody></table></div>",
                unsafe_allow_html=True,
            )

        if comparison_metrics:
            pick_dom = st.selectbox("Drill into domain benchmarks", list(comparison_metrics["domains"].keys()), index=0, key="mi_dom")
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
                f'<div class="table-wrap"><div class="tbl-title">CLIP / ConvNeXt / Fusion Candidates · {esc(pick_dom)}</div>'
                f'<table class="ap-table"><thead><tr><th>Candidate</th><th>Test Acc</th><th class="num">Val F1</th><th class="num">Test F1</th><th class="num">ECE</th><th class="num">Brier</th></tr></thead>'
                f"<tbody>{''.join(c_rows)}</tbody></table></div>",
                unsafe_allow_html=True,
            )
            if cnn_benchmark and pick_dom in cnn_benchmark.get("domains", {}):
                b_rows = []
                for bv in cnn_benchmark["domains"][pick_dom].values():
                    auc = f"{bv['roc_auc']:.4f}" if bv.get("roc_auc") is not None else "n/a"
                    b_rows.append(
                        f"<tr><td><strong>{esc(bv['label'])}</strong><br/><span style='color:#64748B;font-size:0.74rem;'>{bv['params']/1e6:.1f}M · {bv['fp32_size_mb']:.1f} MB</span></td>"
                        f"<td><span class='inline-bar-bg'><span class='inline-bar-fg' style='width:{bv['test_accuracy'] * 100:.1f}%'></span></span>{bv['test_accuracy'] * 100:.1f}%</td>"
                        f"<td class='num'>{bv['test_macro_f1'] * 100:.1f}%</td><td class='num'>{bv['weighted_f1'] * 100:.1f}%</td>"
                        f"<td class='num'>{esc(auc)}</td><td class='num'>{bv['ece_calibrated']:.4f}</td>"
                        f"<td class='num'>{bv['device_latency_ms']:.1f} / {bv['cpu_latency_ms']:.1f} ms</td></tr>"
                    )
                st.markdown(
                    f'<div class="table-wrap"><div class="tbl-title">5-CNN Transfer Benchmark · {esc(pick_dom)}</div>'
                    f'<table class="ap-table"><thead><tr><th>Backbone</th><th>Test Acc</th><th class="num">Macro F1</th><th class="num">Wtd F1</th><th class="num">ROC-AUC</th><th class="num">ECE</th><th class="num">MPS / CPU</th></tr></thead>'
                    f"<tbody>{''.join(b_rows)}</tbody></table></div>",
                    unsafe_allow_html=True,
                )
            if trained_metrics and pick_dom in trained_metrics["domains"]:
                dm = trained_metrics["domains"][pick_dom]
                s1, s2 = st.columns(2, gap="medium")
                s1.markdown(render_reliability_svg(dm.get("reliability_bins", []), f"Reliability · {pick_dom}"), unsafe_allow_html=True)
                s2.markdown(render_risk_coverage_svg(dm.get("risk_coverage", []), f"Risk-Coverage · {pick_dom}"), unsafe_allow_html=True)
                classes = dm.get("classes", [])
                cm = dm.get("confusion_matrix", [])
                if classes and cm:
                    row_max = max(1, max(max(row) for row in cm))
                    hdr = "".join(f"<th class='cm-cell'>{esc(c.replace('_', ' '))}</th>" for c in classes)
                    b_rows = "".join(
                        f"<tr><th scope='row'>{esc(classes[ri].replace('_', ' '))}</th>"
                        + "".join(f"<td class='cm-cell' style='background:rgba(37,99,235,{0.06 + 0.40 * (v / row_max):.2f});'>{v}</td>" for v in row)
                        + "</tr>"
                        for ri, row in enumerate(cm)
                    )
                    st.markdown(
                        f'<div class="table-wrap"><div class="tbl-title">Confusion Matrix · {esc(pick_dom)}</div>'
                        f'<table class="ap-table"><thead><tr><th>Actual \\ Pred</th>{hdr}</tr></thead><tbody>{b_rows}</tbody></table></div>',
                        unsafe_allow_html=True,
                    )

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
                f'<div class="table-wrap"><div class="tbl-title">Shortcut Baselines</div>'
                f'<table class="ap-table"><thead><tr><th>Domain</th><th class="num">Chance</th><th class="num">Metadata</th><th class="num">Size</th><th class="num">RGB</th></tr></thead><tbody>{s_rows}</tbody></table></div>',
                unsafe_allow_html=True,
            )
        st.caption(
            "Note: `models/final_models/*.keras` (89 MB MobileNetV2, Keras 3.15) are preserved from Colab training and "
            "require TensorFlow/Keras 3.15 to execute; live Studio runs portable `.npz` probes + PyTorch/OpenCLIP."
        )


def render_batch_section(
    backbone_id: str,
    input_size: int,
    clip_model_name: str,
    clip_pretrained: str,
    domain_mode: str,
    custom_labels: List[str],
    device: str,
    enable_detector: bool,
) -> None:
    batch_files = st.file_uploader(
        "Upload multiple images for batch scoring",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        accept_multiple_files=True,
        key="batch_uploader",
    )
    if not batch_files:
        st.info("Drop 2 or more images here, then click **Run batch scoring**.")
        return

    if st.button("Run batch scoring", type="primary"):
        timm_b = cached_timm(backbone_id, device)
        clip_b = cached_openclip(clip_model_name, clip_pretrained, device)
        probes = cached_probes()
        tax = cached_taxonomy()
        rows: List[Dict[str, object]] = []
        prog = st.progress(0.0)
        for idx, uf in enumerate(batch_files):
            raw_bytes = uf.getvalue()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            val = validate_image_bytes(raw_bytes, uf.name)
            if not val.ok or val.image is None:
                rows.append({
                    "file": uf.name, "sha256": sha, "primary": val.error_message or "Invalid image",
                    "outcome": "unsupported", "primary_pct": 0.0, "source": "error",
                    "openclip": "-", "ood_flag": False, "uncertain": True, "latency_ms": 0.0,
                })
            else:
                try:
                    r, _, _ = classify_image(
                        image=val.image,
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
                        taxonomy=tax,
                        enable_detector=enable_detector,
                    )
                    rows.append({
                        "file": uf.name, "sha256": sha, "primary": r.primary_label,
                        "outcome": r.outcome_code, "primary_pct": round(r.primary_confidence * 100, 1),
                        "source": r.primary_source,
                        "openclip": r.clip_top5[0].label if r.clip_top5 else "-",
                        "ood_flag": r.trained_is_ood, "uncertain": r.is_uncertain,
                        "latency_ms": r.latency.total_ms,
                    })
                except Exception as exc:
                    rows.append({
                        "file": uf.name, "sha256": sha, "primary": f"Error: {type(exc).__name__}",
                        "outcome": "unsupported", "primary_pct": 0.0, "source": "error",
                        "openclip": "-", "ood_flag": False, "uncertain": True, "latency_ms": 0.0,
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
            f"<td><code>{esc(r['outcome'])}</code></td>"
            f"<td class='num'>{float(r['primary_pct']):.1f}%</td><td>{esc(r['openclip'])}</td>"
            f"<td class='num'>{float(r['latency_ms']):.0f} ms</td></tr>"
            for r in rows
        )
        st.markdown(
            f'<div class="table-wrap"><div class="tbl-title">Batch Output</div>'
            f'<table class="ap-table"><thead><tr><th>File</th><th>Verdict</th><th>Outcome</th><th class="num">Score</th><th>Open-World</th><th class="num">Latency</th></tr></thead><tbody>{b_html}</tbody></table></div>',
            unsafe_allow_html=True,
        )
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        c1, c2, c3 = st.columns(3, gap="small")
        c1.download_button("Download CSV", buf.getvalue(), "fieldlens_batch.csv", "text/csv", width="stretch")
        c2.download_button("Download JSON", json.dumps(rows, indent=2), "fieldlens_batch.json", "application/json", width="stretch")
        if c3.button("Log all to Tracker (consent)", width="stretch"):
            for r in rows:
                if r["source"] != "error":
                    save_consented_prediction(
                        consent_granted=True,
                        filename=str(r["file"]), image_sha256=str(r["sha256"]),
                        primary_label=str(r["primary"]), primary_confidence=float(r["primary_pct"]) / 100.0,
                        primary_source=str(r["source"]), clip_top1=str(r["openclip"]),
                        is_ood=bool(r["ood_flag"]), is_uncertain=bool(r["uncertain"]),
                        latency_ms=float(r["latency_ms"]), backbone_id=backbone_id,
                    )
            st.success("Logged batch entries to Tracker.")


def render_tracker_tab(
    backbone_id: str,
    input_size: int,
    clip_model_name: str,
    clip_pretrained: str,
    domain_mode: str,
    custom_labels: List[str],
    device: str,
    enable_detector: bool,
) -> None:
    sub = st.radio(
        "Tracker mode",
        ["Review Queue & History", "Batch Scoring"],
        horizontal=True,
        key="tracker_submode",
        label_visibility="collapsed",
    )
    if sub == "Batch Scoring":
        render_batch_section(backbone_id, input_size, clip_model_name, clip_pretrained, domain_mode, custom_labels, device, enable_detector)
        return

    summary = get_tracking_summary()
    agr = f"{summary['agreement_rate'] * 100:.1f}%" if summary["agreement_rate"] is not None else "—"
    avg_lat = f"{summary['avg_latency_ms']:.0f} ms" if summary["avg_latency_ms"] is not None else "—"
    st.markdown(
        '<div class="grid-5">'
        f'<div class="kpi"><div class="kpi-k">Total Tracked</div><div class="kpi-v">{summary["total_logged"]}</div><div class="kpi-sub">Consent-saved</div></div>'
        f'<div class="kpi"><div class="kpi-k">Reviewed</div><div class="kpi-v">{summary["reviewed_count"]}</div><div class="kpi-sub">{summary["status_counts"]["unreviewed"]} pending</div></div>'
        f'<div class="kpi"><div class="kpi-k">Human Agreement</div><div class="kpi-v">{esc(agr)}</div><div class="kpi-sub">Accepted / decided</div></div>'
        f'<div class="kpi"><div class="kpi-k">OOD / Uncertain</div><div class="kpi-v">{summary["ood_count"]} / {summary["uncertain_count"]}</div><div class="kpi-sub">Needs review</div></div>'
        f'<div class="kpi"><div class="kpi-k">Retrain Queue</div><div class="kpi-v">{summary["retrain_count"]}</div><div class="kpi-sub">Avg {esc(avg_lat)}</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    if summary["total_logged"] == 0:
        st.markdown(
            '<div class="card"><div class="eyebrow">No tracked runs yet</div>'
            "<p style='margin:0.2rem 0 0 0;color:#64748B;font-size:0.9rem;'>"
            "Predictions are only saved when you click <strong>Save to Tracker (consent)</strong>, submit a correction, "
            "or enable consent auto-saving inside <strong>Advanced settings</strong>. Corrections are never auto-ingested into training.</p></div>",
            unsafe_allow_html=True,
        )
        return

    unc_q = get_uncertain_queue()
    if unc_q:
        st.markdown(
            f'<div class="note-banner"><strong>Uncertain / OOD review queue:</strong> {len(unc_q)} unreviewed item(s) flagged for human verification.</div>',
            unsafe_allow_html=True,
        )

    c_l, c_r = st.columns([1.2, 1.0], gap="medium")
    c_l.markdown(render_status_bar_svg(summary["status_counts"], summary["total_logged"]), unsafe_allow_html=True)
    c_r.markdown(render_bar_svg(summary["domain_counts"], "Tracked Runs by Domain"), unsafe_allow_html=True)

    f1, f2 = st.columns([2.0, 1.0], gap="small")
    search = f1.text_input("Search filename, predicted label, or correction", placeholder="mango, parrot, pothole…")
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
            f'<div class="table-wrap"><div class="tbl-title">Filtered Log ({len(hist_rows)} rows)</div>'
            f'<table class="ap-table"><thead><tr><th>ID</th><th>File</th><th>Model Verdict</th><th>Human Label</th><th>Status</th><th class="num">UTC</th></tr></thead>'
            f"<tbody>{h_html}</tbody></table></div>",
            unsafe_allow_html=True,
        )
        approved = export_approved_retraining_bundle()
        dl1, dl2, dl3 = st.columns(3, gap="small")
        dl1.download_button("Export CSV", export_history_csv(hist_rows), "fieldlens_tracker.csv", "text/csv", width="stretch")
        dl2.download_button("Export JSON", json.dumps(hist_rows, indent=2), "fieldlens_tracker.json", "application/json", width="stretch")
        dl3.download_button(
            f"Export approved ({approved['approved_count']})",
            approved["json_text"],
            "fieldlens_approved_retrain.json",
            "application/json",
            width="stretch",
        )

        st.markdown('<div class="section-hd"><h4>Review or Correct Record</h4><span>Human-approved only — never auto-trained</span></div>', unsafe_allow_html=True)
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


def main() -> None:
    device = get_best_device()
    dev_text = device_label(device)
    tax = cached_taxonomy()
    manifest_summary = load_json(MANIFEST_SUMMARY_JSON)
    quality_report = load_json(QUALITY_REPORT_JSON)
    trained_metrics = load_json(TRAINED_METRICS_JSON)
    comparison_metrics = load_json(COMPARISON_JSON)
    shortcut_metrics = load_json(SHORTCUT_JSON)
    cnn_benchmark = load_json(CNN_BENCHMARK_JSON)
    track_summary = get_tracking_summary()
    det_probe = probe_detector_availability()

    st.session_state.setdefault("selected_sample", None)
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("active_result", None)

    with st.sidebar:
        st.markdown("### FieldLens")
        clip_label = st.selectbox("Vision-Language Model", list(OPENCLIP_CHOICES.keys()), index=0)
        clip_model_name, clip_pretrained = OPENCLIP_CHOICES[clip_label]
        domain_mode = st.selectbox("Recognition Mode", SCOPE_OPTIONS, index=0)

        with st.expander("Advanced settings"):
            backbone_label = st.selectbox("Attribution Backbone", list(BACKBONE_CHOICES.keys()), index=0)
            backbone_id, input_size = BACKBONE_CHOICES[backbone_label]
            custom_raw = st.text_input("Custom zero-shot labels", placeholder="macaw, hibiscus, espresso")
            custom_labels = [x.strip() for x in custom_raw.split(",") if x.strip()]
            enable_gradcam = st.toggle("Attribution overlay", value=True)
            cam_method = st.radio("Method", list(CAM_METHODS), horizontal=True)
            cam_rank_label = st.selectbox("Target timm class", ["Top-1", "Top-2", "Top-3", "Top-4", "Top-5"], index=0)
            cam_target_rank = int(cam_rank_label.split("-")[1]) - 1
            colormap_name = st.selectbox("Colormap", list(COLORMAPS.keys()), index=0)
            cam_alpha = st.slider("Overlay opacity", 0.10, 0.85, 0.45, 0.05)
            enable_detector = st.toggle(
                "Multi-object detector (local)",
                value=det_probe.available,
                help=det_probe.status_message,
            )
            auto_log = st.toggle("Consent: auto-save runs to Tracker", value=False)
            llm_provider = st.selectbox("Assistant Mode", ["Local (No API Key)", "Gemini", "OpenAI", "Groq"], index=0)
            api_key = st.text_input(f"{llm_provider} API Key", type="password") if llm_provider != "Local (No API Key)" else ""

        st.caption(
            f"Detector: {'ready (' + det_probe.backend + ')' if det_probe.available else 'unavailable offline (whole-image)'}. "
            "Models load lazily on upload."
        )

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
        f'<p class="app-sub">Open-world visual intelligence + 19 calibrated specialist classes</p></div></div>'
        f'<div class="chip-row">'
        f'<span class="chip chip-live">● {esc(dev_text)}</span>'
        f'<span class="chip">{len(tax.nodes)} concepts</span>'
        f'<span class="chip">{probe_count} probes</span>'
        f'<span class="chip">{track_summary["total_logged"]} tracked</span>'
        f'<span class="chip">{esc(model_chip)}</span>'
        f"</div></div>",
        unsafe_allow_html=True,
    )

    render_scope_disclaimer(trained_metrics, tax)

    tab_studio, tab_explore, tab_data, tab_models, tab_track, tab_agent = st.tabs(
        ["Studio", "Explore", "Dataset", "Models", "Tracker", "Assistant"]
    )

    with tab_studio:
        st.markdown(
            '<div class="minimal-hero">'
            "<h2>Analyze any photo</h2>"
            "<p>Upload an animal, bird, flower, fruit, crop leaf, road, or everyday object for honest specialist or open-world identification.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        up_col, cam_col = st.columns([1.65, 0.35], vertical_alignment="center")
        with up_col:
            uploaded = st.file_uploader(
                "Upload an image (JPG, PNG, WebP, BMP, TIFF · max 20 MB)",
                type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"],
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
            clicked = render_minimal_studio_landing(tax)
            if clicked:
                st.session_state["selected_sample"] = clicked
                st.rerun()
        else:
            val = validate_image_bytes(active_bytes, active_name, max_mb=20.0)
            if not val.ok or val.image is None:
                st.error(val.error_message or "Could not decode uploaded image.")
                if st.session_state.get("selected_sample") and st.button("← Back to samples"):
                    st.session_state["selected_sample"] = None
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
                    custom_raw, enable_gradcam, cam_method, cam_target_rank, colormap_name,
                    cam_alpha, enable_detector,
                )
                cached_run = st.session_state.get("cached_run")
                if cached_run and cached_run[0] == run_key:
                    _, result, overlay, cropped = cached_run
                else:
                    try:
                        with st.spinner("Analyzing image across specialist & open-world engines…"):
                            result, overlay, cropped = classify_image(
                                image=val.image,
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
                                taxonomy=tax,
                                enable_detector=enable_detector,
                            )
                    except Exception as exc:
                        st.error(
                            f"Model inference could not complete cleanly ({type(exc).__name__}). "
                            "If running offline, select a locally cached model (`ViT-B-32` or `ViT-L-14`)."
                        )
                        st.stop()
                    st.session_state["cached_run"] = (run_key, result, overlay, cropped)
                    if auto_log:
                        save_consented_prediction(
                            consent_granted=True,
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
                render_studio_result(active_name, val.image, result, overlay, cropped, trained_metrics, shortcut_metrics, llm_provider, api_key)

    with tab_explore:
        pick = render_explore_tab(tax, trained_metrics)
        if pick:
            st.session_state["selected_sample"] = pick
            st.rerun()

    with tab_data:
        render_dataset_tab(quality_report)

    with tab_models:
        render_models_tab(manifest_summary, trained_metrics, comparison_metrics, shortcut_metrics, cnn_benchmark)

    with tab_track:
        render_tracker_tab(backbone_id, input_size, clip_model_name, clip_pretrained, domain_mode, custom_labels, device, enable_detector)

    with tab_agent:
        active_res: Optional[ClassificationResult] = st.session_state.get("active_result")
        st.caption(
            f"Live LLM via **{llm_provider}** (grounded in JSON evidence)"
            if llm_provider != "Local (No API Key)" and api_key.strip()
            else "Local deterministic assistant — answers strictly from active run evidence, taxonomy lineage, and audit JSON."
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
        typed = st.chat_input("Ask about predictions, lineage, disagreements, Grad-CAM++, shortcuts, or hosting…")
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
