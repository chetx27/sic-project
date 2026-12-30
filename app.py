"""FieldLens — Open-World Visual Intelligence Experience.

Cinematic 3D Mineral Obsidian UI powered by custom zero-dependency WebGL/GLSL
and bidirectional Streamlit components, seamlessly integrated with the verified
PyTorch + OpenCLIP / SigLIP + Grad-CAM++ + calibrated specialist backend.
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
from fieldlens.blind_spots import compute_blind_spot_insights
from fieldlens.components import (
    render_copy_button,
    render_hero_experience,
    render_nav_pill,
    render_studio_canvas,
    render_text_flipping_board,
    render_text_hover_effect,
)
from fieldlens.consistency import run_consistency_test
from fieldlens.datasets import (
    domain_label_map,
    filter_records,
    get_class_gallery_paths,
    load_manifest_records,
    summarize_dataset,
)
from fieldlens.detection import DetectionObject, crop_detected_object, draw_detection_boxes, probe_detector_availability
from fieldlens.evidence_explorer import (
    compare_full_vs_region,
    crop_image_pct,
    inspect_alternative_evidence,
    render_crop_preview,
)
from fieldlens.image_comparison import compare_images, make_image_variant
from fieldlens.model_debate import build_model_debate, score_kind_caption
from fieldlens.orchestrator import build_copyable_summary, validate_image_bytes
from fieldlens.reference_matching import match_approved_references
from fieldlens.taxonomy import Taxonomy, load_taxonomy, resolve_preview_image
from fieldlens.uncertainty import analyze_uncertainty
from history_store import (
    delete_prediction,
    export_history_csv,
    get_tracking_summary,
    list_predictions,
    update_feedback,
)
from styles import CUSTOM_CSS, LANDING_OVERRIDE_CSS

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
    ("Mango", "Fruits", SAMPLES_DIR / "mango.jpg"),
    ("Apple", "Fruits", SAMPLES_DIR / "apple.jpg"),
    ("Pothole", "Roads", SAMPLES_DIR / "pothole.jpg"),
    ("Diseased Crop", "Crops", SAMPLES_DIR / "diseased_crop.jpg"),
    ("Dog", "Animals", SAMPLES_DIR / "dog.jpg"),
]

DEFAULT_TRAINED_CLASSES: Dict[str, List[str]] = {
    "animals": ["Butterfly", "Cat", "Chicken", "Cow", "Dog", "Elephant", "Horse", "Sheep", "Spider", "Squirrel"],
    "fruits": ["Apple", "Banana", "Mango", "Orange"],
    "crops": ["Diseased", "Healthy"],
    "roads": ["Cracks", "Normal_Roads", "Potholes"],
}

SCOPE_OPTIONS: List[str] = list(DOMAIN_LABELS.keys()) + ["Plants", "General Objects"]

STATUS_LABELS: Dict[str, Tuple[str, str]] = {
    "TRAINED": ("TRAINED", "tag-lime"),
    "ZERO-SHOT": ("OPEN-VOCABULARY", "tag-blue"),
    "EXPERIMENTAL": ("EXPERIMENTAL", "tag-warn"),
    "NOT_YET_SUPPORTED": ("UNSUPPORTED", "tag-muted"),
}

OUTCOME_META: Dict[str, Tuple[str, str, str]] = {
    "confident": ("tag-lime", "Confident match", "verdict-slab"),
    "likely": ("tag-blue", "Possible identification", "verdict-slab is-open"),
    "alternatives": ("tag-warn", "Several plausible alternatives", "verdict-slab is-uncertain"),
    "general_only": ("tag-blue", "General visual category", "verdict-slab is-open"),
    "unsupported": ("tag-warn", "Insufficient visual evidence", "verdict-slab is-uncertain"),
}

st.set_page_config(page_title="FieldLens — Look Closer. See Beyond.", layout="wide", initial_sidebar_state="collapsed")


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


@st.cache_data(show_spinner=False)
def thumb_data_uri(path_str: str, size: Tuple[int, int] = (640, 480), quality: int = 84) -> str:
    p = Path(path_str)
    if not p.exists():
        return ""
    with Image.open(p) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        fitted = ImageOps.fit(rgb, size, method=Image.BICUBIC)
        buf = io.BytesIO()
        fitted.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def arr_to_png_uri(arr_u8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr_u8).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def arr_to_png_bytes(arr_u8: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr_u8).save(buf, format="PNG")
    return buf.getvalue()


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


def build_landing_payload(tax: Taxonomy, trained_metrics: Optional[dict]) -> Dict[str, object]:
    """Assemble real images & metrics for the Hero / Scroll Experience (zero ML loading)."""
    cls_root = PROJECT_ROOT / "samples" / "classes"
    discovery = [
        {
            "title": "Wildlife & Mammals",
            "badge": "10 Trained · Animals-10",
            "status": "TRAINED",
            "domain": "animals",
            "query": "",
            "span": "span-7",
            "description": "Calibrated specialist recognition across 10 animals (98.8% test), expanding zero-shot to lions, foxes, reptiles, and aquatic life. Sample shown: Butterfly.",
            "image": thumb_data_uri(str(cls_root / "animals" / "Butterfly.jpg"), (900, 620)),
        },
        {
            "title": "Crops & Botanical Health",
            "badge": "2 Trained · 38 Sub-labels",
            "status": "TRAINED",
            "domain": "crops",
            "query": "",
            "span": "span-5",
            "description": "Separates host species guess, health status, experimental disease cues, and diagnostic caution. Representative PlantVillage sample shown.",
            "image": thumb_data_uri(str(cls_root / "crops" / "Healthy.jpg"), (700, 620)),
        },
        {
            "title": "Birds & Avian Forms",
            "badge": "Open-Vocabulary",
            "status": "ZERO-SHOT",
            "domain": "animals",
            "query": "bird",
            "span": "span-4",
            "description": "Parrots, owls, eagles, and hummingbirds scored via lineage-aware vision-language comparison without forcing a dog/cat label. Sample: Chicken.",
            "image": thumb_data_uri(str(cls_root / "animals" / "Chicken.jpg"), (640, 480)),
        },
        {
            "title": "Fruits & Produce",
            "badge": "4 Trained · 58 Total",
            "status": "TRAINED",
            "domain": "fruits",
            "query": "",
            "span": "span-4",
            "description": "Trained on Apple, Banana, Mango, and Orange — extended zero-shot to 50+ fruits and vegetables. Sample: Mango.",
            "image": thumb_data_uri(str(cls_root / "fruits" / "Mango.jpg"), (640, 480)),
        },
        {
            "title": "Roads & Infrastructure",
            "badge": "3 Trained · RDD2022",
            "status": "TRAINED",
            "domain": "roads",
            "query": "",
            "span": "span-4",
            "description": "Core surface and crack detection with honest cross-country generalization warnings and unsupported severity clearly marked. Sample: Potholes.",
            "image": thumb_data_uri(str(cls_root / "roads" / "Potholes.jpg"), (640, 480)),
        },
        {
            "title": "Plants, Flowers & Trees",
            "badge": "Open-Vocabulary",
            "status": "ZERO-SHOT",
            "domain": "plants",
            "query": "",
            "span": "span-6",
            "description": "Garden blooms, indoor flora, and shade trees explored through hierarchical zero-shot visual comparison. Representative leaf texture shown.",
            "image": thumb_data_uri(str(cls_root / "crops" / "Diseased.jpg"), (760, 480)),
        },
        {
            "title": "Everyday Objects & Scenes",
            "badge": "Open-Vocabulary",
            "status": "ZERO-SHOT",
            "domain": "general_objects",
            "query": "",
            "span": "span-6",
            "description": "Vehicles, food, electronics, furniture, architecture, and landscapes handled gracefully outside the original 19 classes. Representative road scene shown.",
            "image": thumb_data_uri(str(cls_root / "roads" / "Normal_Roads.jpg"), (760, 480)),
        },
    ]

    atlas_items = []
    for dom_key in ("animals", "plants", "fruits", "crops", "roads", "general_objects"):
        meta = tax.domain_meta.get(dom_key, {})
        dom_nodes = [n for n in tax.nodes.values() if n.domain == dom_key]
        t_cnt = sum(1 for n in dom_nodes if n.support_status == "TRAINED")
        atlas_items.append(
            {
                "domain": dom_key,
                "title": meta.get("title", dom_key.title()),
                "count_label": f"{len(dom_nodes)} concepts · {t_cnt} trained" if t_cnt else f"{len(dom_nodes)} concepts · zero-shot",
                "description": meta.get("description", "Hierarchical visual taxonomy domain."),
            }
        )

    dm = (trained_metrics or {}).get("domains", {})
    router_acc = (trained_metrics or {}).get("router", {}).get("test_accuracy", 1.0)
    ledger = [
        {
            "domain": "Domain Router",
            "role": "Routes in-scope images across 4 domains",
            "metric": f"{router_acc * 100:.1f}%",
            "accent": "lime",
            "note": "clip_linear · zero-leakage manifest split",
        },
        {
            "domain": "Animals",
            "role": "Specialist recognition · 10 species",
            "metric": f"{dm.get('animals', {}).get('test_accuracy', 0.988) * 100:.1f}%",
            "accent": "lime",
            "note": "fusion_linear · 122 near-dup cross-split pairs noted in audit",
        },
        {
            "domain": "Fruits",
            "role": "Specialist recognition · 4 varieties",
            "metric": f"{dm.get('fruits', {}).get('test_accuracy', 1.0) * 100:.1f}%",
            "accent": "lime",
            "note": "clip_linear · 75.2% training images are 100×100 cut-outs",
        },
        {
            "domain": "Crops",
            "role": "Leaf health screening · 2 classes",
            "metric": f"{dm.get('crops', {}).get('test_accuracy', 0.721) * 100:.1f}%",
            "accent": "blue",
            "note": "clip_mlp · sits near 71.0% mean-RGB shortcut baseline",
        },
        {
            "domain": "Roads",
            "role": "Surface damage screening · 3 classes",
            "metric": f"{dm.get('roads', {}).get('test_accuracy', 0.682) * 100:.1f}%",
            "accent": "blue",
            "note": "fusion_mlp · drops to 16.8%–62.2% on unseen countries",
        },
    ]

    return {
        "total_concepts": len(tax.nodes),
        "preview_image": thumb_data_uri(str(SAMPLES_DIR / "dog.jpg"), (960, 600)),
        "discovery": discovery,
        "atlas": atlas_items,
        "ledger": ledger,
    }


def render_bars(items, fill_class: str = "s-fill-lime") -> str:
    return "".join(
        f'<div class="s-row">'
        f'<div class="s-head"><span>{esc(p.label.replace("_", " "))}</span><span class="s-pct">{p.percentage:.1f}%</span></div>'
        f'<div class="s-track"><div class="{esc(fill_class)}" style="width:{max(1.5, min(100.0, p.percentage)):.1f}%"></div></div>'
        f"</div>"
        for p in items
    )


def render_bar_svg(counts: Dict[str, int], title: str, color: str = "#D7F36A") -> str:
    items = list(counts.items())
    if not items:
        return ""
    mx = max(1, max(v for _, v in items))
    bh = max(130, len(items) * 26 + 16)
    rows = []
    for i, (lbl, val) in enumerate(items):
        y = 10 + i * 26
        bw = (val / mx) * 140.0
        rows.append(
            f'<text x="108" y="{y + 12}" fill="#C9CBC3" font-size="10" text-anchor="end">{esc(str(lbl).replace("_", " "))}</text>'
            f'<rect x="116" y="{y + 2}" width="{max(2.0, bw):.1f}" height="12" fill="{color}" fill-opacity="0.88"/>'
            f'<text x="{122 + max(2.0, bw):.1f}" y="{y + 12}" fill="#F4F2EC" font-size="10" font-family="monospace">{val}</text>'
        )
    return (
        f'<div class="chart-box">'
        f'<div class="chart-title"><span>{esc(title)}</span><span>n = {sum(v for _, v in items):,}</span></div>'
        f'<svg viewBox="0 0 300 {bh}" style="width:100%;height:{bh}px;display:block;" role="img" aria-label="Bar chart">{"".join(rows)}</svg>'
        f"</div>"
    )


def render_threshold_sim_svg(curve: List[Dict[str, float]], active_pt: Dict[str, float], title: str) -> str:
    pts = []
    w, h, pad = 260, 178, 28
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
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:192px;display:block;" role="img" aria-label="Confidence gate curve">'
        f'<rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" fill="none" stroke="rgba(244,242,236,0.14)"/>'
        f'<line x1="{ax:.1f}" y1="{pad}" x2="{ax:.1f}" y2="{h - pad}" stroke="#D7F36A" stroke-dasharray="3 3" stroke-opacity="0.7" stroke-width="1.2"/>'
        f'<polyline fill="none" stroke="#6EA8FE" stroke-width="2" points="{" ".join(pts)}"/>'
        f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="5" fill="#D7F36A" stroke="#080909" stroke-width="1.6"/>'
        f'<text x="{w / 2}" y="{h - 6}" fill="#9A9D96" font-size="9" text-anchor="middle">Coverage (% answered)</text>'
        f'<text x="10" y="{h / 2}" fill="#9A9D96" font-size="9" text-anchor="middle" transform="rotate(-90 10 {h / 2})">Error rate</text>'
        f"</svg></div>"
    )


def render_reliability_svg(bins: List[Dict[str, float]], title: str) -> str:
    if not bins:
        return ""
    w, h, pad = 260, 175, 28
    plot_w, plot_h = w - 2 * pad, h - 2 * pad
    elems = [f'<line x1="{pad}" y1="{h - pad}" x2="{w - pad}" y2="{pad}" stroke="rgba(244,242,236,0.22)" stroke-dasharray="4 3" stroke-width="1"/>']
    pts = []
    for b in bins:
        if b.get("count", 0) <= 0:
            continue
        cx = pad + float(b["avg_confidence"]) * plot_w
        cy = (h - pad) - float(b["accuracy"]) * plot_h
        r = min(7.0, max(2.8, 2.0 + (b["count"] ** 0.35)))
        elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#D7F36A" fill-opacity="0.9"/>')
        pts.append(f"{cx:.1f},{cy:.1f}")
    if len(pts) >= 2:
        elems.insert(1, f'<polyline fill="none" stroke="#D7F36A" stroke-width="1.8" points="{" ".join(pts)}"/>')
    return (
        f'<div class="chart-box">'
        f'<div class="chart-title"><span>{esc(title)}</span><span>Dashed = ideal</span></div>'
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:185px;display:block;" role="img" aria-label="Reliability diagram">'
        f'<rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" fill="none" stroke="rgba(244,242,236,0.14)"/>'
        f'{"".join(elems)}'
        f'<text x="{w / 2}" y="{h - 6}" fill="#9A9D96" font-size="9" text-anchor="middle">Predicted confidence</text>'
        f'<text x="10" y="{h / 2}" fill="#9A9D96" font-size="9" text-anchor="middle" transform="rotate(-90 10 {h / 2})">Accuracy</text>'
        f"</svg></div>"
    )


def render_task_breakdown(tasks: List[Dict[str, object]], heading: str) -> None:
    cells = []
    for t in tasks:
        st_code = str(t.get("status", "ZERO-SHOT"))
        badge_lbl, badge_cls = STATUS_LABELS.get(st_code, (st_code, "tag-muted"))
        sc = f" · {float(t['score']) * 100:.0f}%" if t.get("score") is not None else ""
        cells.append(
            f'<div class="task-cell">'
            f'<div class="task-top"><span>{esc(t.get("task_name", ""))}</span>'
            f'<span class="tag {badge_cls}" style="margin:0;padding:0.08rem 0.4rem;">{esc(badge_lbl)}</span></div>'
            f'<div class="task-main">{esc(t.get("label", ""))}{esc(sc)}</div>'
            f'<div class="task-note">{esc(t.get("note", ""))}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="slab-k">{esc(heading)}</div><div class="task-grid">{"".join(cells)}</div>', unsafe_allow_html=True)


def render_intelligence_suite(
    filename: str,
    original_pil: Image.Image,
    result: ClassificationResult,
    trained_metrics: Optional[dict],
    tax: Taxonomy,
    *,
    backbone_id: str,
    input_size: int,
    clip_model_name: str,
    clip_pretrained: str,
    domain_mode: str,
    custom_labels: List[str],
    device: str,
) -> None:
    """FieldLens 2.0 modular intelligence extensions integrated inside Studio results."""
    st.markdown(
        '<div class="section-bar"><h4>Deep Intelligence</h4>'
        '<span>Model debate · region evidence · uncertainty · consistency · references</span></div>',
        unsafe_allow_html=True,
    )
    t_deb, t_ev, t_unc, t_con, t_ref = st.tabs(
        ["Model Debate", "Evidence Explorer", "Uncertainty Intel", "Consistency Test", "Smart References"]
    )
    img_id = result.image_sha256 or filename
    extra_key = f"extra_vlm_{img_id}"

    # 01. MODEL DEBATE
    with t_deb:
        extra_vlm = st.session_state.get(extra_key)
        debate = build_model_debate(result, taxonomy=tax, extra_vlm_result=extra_vlm)
        pill_cls = "tag-lime" if debate.agreement_status == "agree" else ("tag-warn" if debate.agreement_status == "disagree" else "tag-blue")
        st.markdown(
            f'<div class="slab"><div class="slab-k">{esc(debate.agreement_status.upper())} · CROSS-MODEL COMPARISON</div>'
            f'<div style="font-size:1.15rem;font-weight:600;color:#F4F2EC;margin-bottom:0.35rem;">{esc(debate.headline)}</div>'
            f'<p style="margin:0;color:#C9CBC3;font-size:0.87rem;line-height:1.5;">{esc(debate.summary)}</p>'
            f'<span class="tag {pill_cls}">{esc(debate.agreement_status)}</span></div>',
            unsafe_allow_html=True,
        )
        if debate.entries:
            cols = st.columns(len(debate.entries), gap="small")
            for col, entry in zip(cols, debate.entries):
                alts = "".join(f"<div style='font-size:0.78rem;color:#9A9D96;display:flex;justify-content:space-between;'><span>{esc(alt_lbl)}</span><span style='font-family:var(--font-mono);'>{alt_sc * 100:.1f}%</span></div>" for alt_lbl, alt_sc in entry.alternatives)
                sig_line = f"<div style='font-family:var(--font-mono);font-size:0.72rem;color:#6EA8FE;margin-top:0.25rem;'>SigLIP sigmoid: {entry.extra_sigmoid * 100:.1f}%</div>" if entry.extra_sigmoid is not None else ""
                col.markdown(
                    f'<div class="slab" style="height:100%;">'
                    f'<div class="slab-k">{esc(score_kind_caption(entry.score_kind))}</div>'
                    f'<div style="font-size:0.95rem;font-weight:600;color:#F4F2EC;">{esc(entry.model_name)}</div>'
                    f'<div style="font-size:1.22rem;font-weight:600;color:#D7F36A;margin:0.3rem 0 0.1rem 0;">{esc(entry.top1_label)}</div>'
                    f'<div style="font-family:var(--font-mono);font-size:0.80rem;color:#C9CBC3;">{entry.top1_score * 100:.1f}%</div>'
                    f"{sig_line}"
                    f'<div style="margin-top:0.65rem;padding-top:0.55rem;border-top:1px solid rgba(244,242,236,0.1);">{alts or "<span style=color:#9A9D96;font-size:0.76rem;>No alternatives</span>"}</div>'
                    f'<div style="font-size:0.72rem;color:#9A9D96;margin-top:0.55rem;">{esc(entry.note)}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
        if debate.ranking_differences:
            st.markdown("**Ranking differences:** " + " · ".join(debate.ranking_differences))
        # Optional second-opinion open-world VLM (explicit user click, never forced)
        alt_choices = {k: v for k, v in OPENCLIP_CHOICES.items() if v[0] != clip_model_name}
        with st.expander("Optional: add a second-opinion VLM to this debate (may download weights if not cached)"):
            pick_alt = st.selectbox("Second model", list(alt_choices.keys()), key=f"alt_vlm_{img_id}")
            if st.button("Run second opinion", key=f"btn_alt_{img_id}"):
                am, ap = alt_choices[pick_alt]
                try:
                    with st.spinner(f"Running {am}…"):
                        ab = cached_openclip(am, ap, device)
                        tb = cached_timm(backbone_id, device)
                        ar, _, _ = classify_image(
                            original_pil, tb, ab, backbone_id, input_size, domain_mode, custom_labels, device,
                            enable_gradcam=False, clip_model_label=f"{am}/{ap}", taxonomy=tax, enable_detector=False,
                        )
                        st.session_state[extra_key] = (am, [(p.label, p.probability) for p in ar.clip_top5], ar.siglip_max_sigmoid)
                        st.rerun()
                except Exception as exc:
                    st.warning(f"Could not run {am} ({type(exc).__name__}). Use a locally cached model when offline.")
        for note in debate.unavailable_notes:
            st.caption(note)

    # 02. VISUAL EVIDENCE EXPLORER
    with t_ev:
        st.caption("Crop a region of the original image to test whether background or other objects drove the prediction. Heatmaps show activation only — never causal proof.")
        ec1, ec2 = st.columns([1.05, 1.0], gap="large")
        with ec1:
            x0, x1 = st.slider("Horizontal region (%)", 0, 100, (15, 85), key=f"ev_x_{img_id}")
            y0, y1 = st.slider("Vertical region (%)", 0, 100, (15, 85), key=f"ev_y_{img_id}")
            crop_pil, box_pct = crop_image_pct(original_pil, x0, y0, x1, y1)
            st.image(render_crop_preview(original_pil, box_pct), caption=f"Selected region: x={box_pct[0]}–{box_pct[2]}%, y={box_pct[1]}–{box_pct[3]}%", width="stretch")
            if st.button("Analyze selected region", key=f"ev_run_{img_id}", type="primary", width="stretch"):
                with st.spinner("Analyzing cropped region…"):
                    cr, _, _ = classify_image(
                        crop_pil,
                        cached_timm(backbone_id, device),
                        cached_openclip(clip_model_name, clip_pretrained, device),
                        backbone_id, input_size, domain_mode, custom_labels, device,
                        enable_gradcam=False, clip_model_label=f"{clip_model_name}/{clip_pretrained}",
                        trained_probes=cached_probes(), taxonomy=tax, enable_detector=False,
                    )
                    st.session_state[f"ev_cmp_{img_id}"] = compare_full_vs_region(result, cr, box_pct)
        with ec2:
            cmp_res = st.session_state.get(f"ev_cmp_{img_id}")
            if cmp_res:
                st.markdown(
                    '<div class="slab">'
                    '<div class="slab-k">Full Frame vs Selected Region</div>'
                    f'<div class="s-head"><span>Full image</span><span class="s-pct">{esc(cmp_res.full_label)} ({cmp_res.full_score * 100:.1f}%)</span></div>'
                    f'<div class="s-head"><span>Selected region</span><span class="s-pct" style="color:#D7F36A;">{esc(cmp_res.crop_label)} ({cmp_res.crop_score * 100:.1f}%)</span></div>'
                    f'<p style="margin:0.65rem 0 0 0;font-size:0.84rem;color:#C9CBC3;line-height:1.48;">{esc(cmp_res.summary)}</p>'
                    '</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("Adjust the sliders and click **Analyze selected region** to compare against the full image.")

            # Alternative candidate evidence inspector
            alt_pool = list(dict.fromkeys([p.label for p in (result.clip_top5 or [])] + [p.label for p in (result.trained_top5 or [])]))
            if alt_pool:
                pick_cand = st.selectbox("Inspect evidence for candidate", alt_pool, key=f"ev_cand_{img_id}")
                ev_info = inspect_alternative_evidence(pick_cand, result)
                hits_html = "".join(f"<li>{esc(h)}</li>" for h in ev_info["model_hits"])
                nb_note = f"Matching neighbors: {', '.join(ev_info['matching_neighbors'])}" if ev_info["matching_neighbors"] else "No matching label in top-5 training neighbors."
                st.markdown(f"**Evidence for `{pick_cand}`**")
                st.markdown(f"<ul>{hits_html}</ul>", unsafe_allow_html=True)
                st.caption(f"{nb_note} · {ev_info['cam_caveat']}")

    # 03. UNCERTAINTY INTELLIGENCE
    with t_unc:
        urep = analyze_uncertainty(
            original_pil, result, trained_metrics=trained_metrics, debate_status=debate.agreement_status
        )
        if urep.rejection_explanation:
            st.markdown(f'<div class="alert-slab">{esc(urep.rejection_explanation)}</div>', unsafe_allow_html=True)
        for w in urep.quality.warnings:
            st.warning(w)
        sig_rows = "".join(
            f"<tr><td><strong>{esc(s['name'])}</strong></td><td class='num'>{esc(s['value'])}</td>"
            f"<td><span class='tag {'tag-lime' if s['status'] == 'clear' else ('tag-warn' if s['status'] == 'warning' else 'tag-blue')}' style='margin:0;'>{esc(s['status'])}</span></td>"
            f"<td>{esc(s['detail'])}</td></tr>"
            for s in urep.signals
        )
        st.markdown(
            f'<div class="tbl-wrap"><div class="tbl-title">Uncertainty Signals (no composite percentage invented)</div>'
            f'<table class="fl-table"><thead><tr><th>Signal</th><th class="num">Value</th><th>State</th><th>Detail</th></tr></thead><tbody>{sig_rows}</tbody></table></div>',
            unsafe_allow_html=True,
        )
        sc_rows = "".join(f"<tr><td>{esc(s['engine'])}</td><td><code>{esc(s['scale'])}</code></td><td class='num'>{esc(s['value'])}</td></tr>" for s in urep.separate_scores)
        st.markdown(
            f'<div class="tbl-wrap"><div class="tbl-title">Underlying Scores (kept strictly separate)</div>'
            f'<table class="fl-table"><thead><tr><th>Engine</th><th>Scale</th><th class="num">Top Output</th></tr></thead><tbody>{sc_rows}</tbody></table></div>',
            unsafe_allow_html=True,
        )
        st.caption(f"**Calibration:** {urep.calibration_note}  \n**Thresholds:** {urep.threshold_analysis}")

    # 04. PREDICTION CONSISTENCY TEST
    with t_con:
        st.caption("Runs 7 controlled non-destructive variations using the already-loaded model bundle. Does not alter your uploaded image or saved history.")
        con_key = f"con_rep_{img_id}_{clip_model_name}_{domain_mode}"
        if st.button("Run consistency test (7 variants)", key=f"btn_con_{img_id}", type="primary"):
            tb = cached_timm(backbone_id, device)
            cb = cached_openclip(clip_model_name, clip_pretrained, device)
            probes = cached_probes()
            prog = st.progress(0.0)
            counter = {"i": 0}

            def _score_variant(v_img: Image.Image):
                counter["i"] += 1
                prog.progress(min(1.0, counter["i"] / 6.0))
                vr, _, _ = classify_image(
                    v_img, tb, cb, backbone_id, input_size, domain_mode, custom_labels, device,
                    enable_gradcam=False, clip_model_label=f"{clip_model_name}/{clip_pretrained}",
                    trained_probes=probes, taxonomy=tax, enable_detector=False,
                )
                return vr

            st.session_state[con_key] = run_consistency_test(original_pil, _score_variant, baseline_result=result)
            prog.empty()

        crep = st.session_state.get(con_key)
        if crep:
            st.markdown(
                f'<div class="slab"><div class="slab-k">Stability Score · {crep.stable_count}/{crep.total_variants} variants matched baseline</div>'
                f'<p style="margin:0;color:#F4F2EC;font-size:0.9rem;">{esc(crep.summary)}</p></div>',
                unsafe_allow_html=True,
            )
            c_rows = "".join(
                f"<tr><td>{esc(r.variant)}</td><td>{esc(r.predicted_label)}</td><td class='num'>{r.score_pct:.1f}%</td>"
                f"<td class='num'>{r.score_delta_pts:+.1f} pts</td>"
                f"<td><span class='tag {'tag-lime' if r.consistent else 'tag-warn'}' style='margin:0;'>{'Consistent' if r.consistent else 'Changed'}</span></td></tr>"
                for r in crep.rows
            )
            st.markdown(
                f'<div class="tbl-wrap"><table class="fl-table"><thead><tr><th>Variant</th><th>Predicted</th><th class="num">Score</th><th class="num">Δ Baseline</th><th>Status</th></tr></thead><tbody>{c_rows}</tbody></table></div>',
                unsafe_allow_html=True,
            )
            st.markdown(render_bar_svg({r.variant[:16]: int(round(r.score_pct)) for r in crep.rows}, "Variant Score (%) — distinct from probability where zero-shot", color="#6EA8FE"), unsafe_allow_html=True)

    # 05. SMART REFERENCE MATCHING
    with t_ref:
        rf1, rf2 = st.columns([1.0, 1.0], gap="small")
        dom_f = rf1.selectbox("Filter reference domain", ["all", "animals", "fruits", "crops", "roads"], key=f"ref_dom_{img_id}")
        min_s = rf2.slider("Minimum cosine similarity", 0.0, 0.95, 0.25, 0.05, key=f"ref_min_{img_id}")
        matches, approved_notes = match_approved_references(result.neighbors, domain_filter=dom_f, min_similarity=min_s, top_k=5)
        if matches:
            rcards = []
            for m in matches:
                uri = thumb_data_uri(str(PROJECT_ROOT / m.path), (320, 240)) if m.exists_locally else ""
                it = f'<img src="{uri}" alt="{esc(m.label)} reference" />' if uri else ""
                rcards.append(f'<div class="nn-card">{it}<div class="nn-body"><div class="nn-sim">{m.similarity:.3f}</div><div class="nn-lbl">{esc(m.label)}</div><div class="nn-src">{esc(m.domain)} · {esc(m.source)}</div></div></div>')
            st.markdown(f'<div class="nn-grid">{"".join(rcards)}</div>', unsafe_allow_html=True)
        else:
            st.info("No train-split retrieval neighbors matched that filter (retrieval runs on OpenCLIP ViT-B-32 space). Switch model to ViT-B-32 or lower the threshold.")
        if approved_notes:
            st.caption("Matching human-approved Tracker runs: " + ", ".join(approved_notes))
        st.caption("Visual similarity indicates shared appearance in embedding space — not guaranteed same object or class. User images are never saved automatically.")


def render_comparison_lab(
    tax: Taxonomy,
    *,
    backbone_id: str,
    input_size: int,
    clip_model_name: str,
    clip_pretrained: str,
    domain_mode: str,
    custom_labels: List[str],
    device: str,
) -> None:
    """Image Comparison Lab — compare A vs B or A vs a controlled variant."""
    st.markdown(
        '<div class="slab" style="margin-top:0.65rem;border-top:2px solid #D7F36A;padding:1.35rem 1.5rem;">'
        '<div class="slab-k">FieldLens 2.0 · Embedding + Pixel Comparison Engine</div>'
        '<h2 style="margin:0 0 0.45rem 0;font-size:clamp(1.5rem,2.6vw,2.05rem);color:#F4F2EC;letter-spacing:-0.03em;">'
        'Compare two photos <em style="font-family:var(--font-display);font-weight:400;color:#D7F36A;">beyond pixels</em>.</h2>'
        '<p style="margin:0;color:#C9CBC3;font-size:0.9rem;line-height:1.55;max-width:740px;">'
        'Upload two images — or pit a photo against a cropped, resized, or re-lit copy — to measure '
        '<strong>OpenCLIP / SigLIP embedding similarity</strong>, visualize exact <strong>pixel-level changes</strong> on a lime difference map, '
        'and check whether the classifier verdict flips between them.</p>'
        '</div>'
        '<div class="studio-guide-grid" style="margin-top:0.9rem;">'
        '<div class="sg-cell"><div class="sg-num">01 · EMBEDDINGS</div><div class="sg-title">Cosine similarity</div>'
        '<p class="sg-desc">Measures semantic &amp; visual closeness in shared vision-language space — catches similar subjects even across lighting shifts.</p></div>'
        '<div class="sg-cell"><div class="sg-num">02 · PIXEL DIFF</div><div class="sg-title">Aligned lime heatmap</div>'
        '<p class="sg-desc">Computes per-pixel MAD, brightness shift (Δ), and aspect delta on a common 256×256 canvas.</p></div>'
        '<div class="sg-cell"><div class="sg-num">03 · VERDICT CHECK</div><div class="sg-title">Side-by-side labels</div>'
        '<p class="sg-desc">Optionally classifies both frames with the active engine to spot framing or lighting sensitivity.</p></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-bar"><h4>Quick Built-in Demos</h4><span>One-click comparison using real committed samples</span></div>', unsafe_allow_html=True)
    dm1, dm2 = st.columns(2, gap="small")
    demo_choice = None
    if dm1.button("Demo: Dog vs Mango (different subjects)", width="stretch", key="cmp_demo_dm"):
        demo_choice = "dog_mango"
    if dm2.button("Demo: Dog vs +25% Brightness (same subject)", width="stretch", key="cmp_demo_bright"):
        demo_choice = "dog_bright"
    if demo_choice:
        st.session_state["cmp_active_demo"] = demo_choice

    st.markdown('<div class="section-bar"><h4>Or Upload Your Own</h4><span>Images stay in memory — never auto-saved</span></div>', unsafe_allow_html=True)
    cmp_mode = st.radio("Mode", ["Two uploaded images (A vs B)", "Original vs modified version"], horizontal=True, key="cmp_mode")
    ca, cb = st.columns(2, gap="medium")
    up_a = ca.file_uploader("Image A", type=["jpg", "jpeg", "png", "webp", "bmp"], key="cmp_a")
    if cmp_mode == "Two uploaded images (A vs B)":
        up_b = cb.file_uploader("Image B", type=["jpg", "jpeg", "png", "webp", "bmp"], key="cmp_b")
        variant_choice = None
    else:
        up_b = None
        variant_choice = cb.selectbox("Controlled version of A", ["Center Crop (80%)", "Resize (50%)", "Brightness +25%", "Brightness -25%", "Contrast +30%"], key="cmp_var")

    img_a = None
    img_b = None
    label_a = ""
    label_b = ""
    if up_a is not None:
        st.session_state["cmp_active_demo"] = None
        va = validate_image_bytes(up_a.getvalue(), up_a.name)
        if not va.ok or va.image is None:
            st.error(va.error_message or "Invalid Image A.")
            return
        img_a, label_a = va.image, up_a.name
        if variant_choice is not None:
            img_b, label_b = make_image_variant(img_a, variant_choice), variant_choice
        elif up_b is not None:
            vb = validate_image_bytes(up_b.getvalue(), up_b.name)
            if not vb.ok or vb.image is None:
                st.error(vb.error_message or "Invalid Image B.")
                return
            img_b, label_b = vb.image, up_b.name
    elif st.session_state.get("cmp_active_demo"):
        dkey = st.session_state["cmp_active_demo"]
        dog_p, mango_p = SAMPLES_DIR / "dog.jpg", SAMPLES_DIR / "mango.jpg"
        if dog_p.exists() and mango_p.exists():
            img_a, label_a = Image.open(dog_p).convert("RGB"), "dog.jpg"
            if dkey == "dog_mango":
                img_b, label_b = Image.open(mango_p).convert("RGB"), "mango.jpg"
            else:
                img_b, label_b = make_image_variant(img_a, "Brightness +25%"), "dog (+25% bright)"

    if img_a is None or img_b is None:
        st.info("Click a built-in demo above, or upload Image A and Image B. Models stay idle until you run Compare.")
        return

    s1, s2 = st.columns(2, gap="medium")
    s1.image(img_a, caption=f"A · {label_a} ({img_a.width}×{img_a.height})", width="stretch")
    s2.image(img_b, caption=f"B · {label_b} ({img_b.width}×{img_b.height})", width="stretch")

    run_preds = st.checkbox("Also classify both images (uses active model)", value=True, key="cmp_run_preds")
    if st.button("Compare images", type="primary", width="content") or demo_choice:
        with st.spinner("Computing embedding cosine similarity and pixel diff map…"):
            cb_bundle = cached_openclip(clip_model_name, clip_pretrained, device)
            crep = compare_images(img_a, img_b, clip_bundle=cb_bundle, device=device)
            pred_pair = None
            if run_preds:
                tb = cached_timm(backbone_id, device)
                pr = cached_probes()
                ra, _, _ = classify_image(img_a, tb, cb_bundle, backbone_id, input_size, domain_mode, custom_labels, device, enable_gradcam=False, clip_model_label=f"{clip_model_name}/{clip_pretrained}", trained_probes=pr, taxonomy=tax, enable_detector=False)
                rb, _, _ = classify_image(img_b, tb, cb_bundle, backbone_id, input_size, domain_mode, custom_labels, device, enable_gradcam=False, clip_model_label=f"{clip_model_name}/{clip_pretrained}", trained_probes=pr, taxonomy=tax, enable_detector=False)
                pred_pair = (ra, rb)
            st.session_state["last_cmp"] = (crep, pred_pair, label_a, label_b)

    saved = st.session_state.get("last_cmp")
    if saved:
        crep, pred_pair, na, nb = saved
        sim_txt = f"{crep.embedding_cosine_sim:.3f}" if crep.embedding_cosine_sim is not None else "n/a"
        st.markdown(
            '<div class="stat-strip">'
            f'<div class="stat-cell"><div class="stat-k">Cosine Similarity</div><div class="stat-v lime">{sim_txt}</div></div>'
            f'<div class="stat-cell"><div class="stat-k">Pixel Diff (MAD)</div><div class="stat-v">{crep.mean_abs_pixel_diff:.1f}</div></div>'
            f'<div class="stat-cell"><div class="stat-k">Brightness Δ</div><div class="stat-v">{crep.luminance_shift:+.1f}</div></div>'
            f'<div class="stat-cell"><div class="stat-k">Aspect Δ</div><div class="stat-v">{crep.aspect_delta:.2f}</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        d1, d2 = st.columns([1.0, 1.3], gap="medium")
        d1.image(crep.diff_heatmap_rgb, caption="Pixel difference map (lime = larger change)", width="stretch")
        with d2:
            st.markdown(f"**Embedding readout:** {crep.similarity_interpretation}")
            if pred_pair:
                ra, rb = pred_pair
                same = ra.primary_label.lower() == rb.primary_label.lower()
                st.markdown(
                    f"- **A ({na}):** `{ra.primary_label}` ({ra.primary_confidence * 100:.1f}%, `{ra.outcome_code}`)\n"
                    f"- **B ({nb}):** `{rb.primary_label}` ({rb.primary_confidence * 100:.1f}%, `{rb.outcome_code}`)\n"
                    f"- **Verdict match:** {'Same top label' if same else 'Different top labels'}"
                )
            st.caption(crep.caveat)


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
    col_canvas, col_panel = st.columns([1.22, 0.96], gap="large")
    cam_tgt = result.cam_target_label or (result.timm_top5[0].label if result.timm_top5 else "top class")

    with col_canvas:
        orig_uri = arr_to_png_uri(cropped_rgb)
        heat_uri = arr_to_png_uri(overlay) if overlay is not None else ""
        boxes_uri = ""
        det_objs: List[DetectionObject] = []
        if result.detector_available and result.detector_objects:
            det_objs = [
                DetectionObject(
                    label=str(o["label"]),
                    confidence=float(o["confidence"]),
                    bbox_xyxy=tuple(int(v) for v in o["bbox_xyxy"]),
                    description=str(o.get("description", "")),
                )
                for o in result.detector_objects
            ]
            boxes_uri = arr_to_png_uri(np.asarray(draw_detection_boxes(original_pil, det_objs)))

        cap_bits = [f"{result.image_width}×{result.image_height} px", f"{result.input_mode} → RGB"]
        if result.cam_stats:
            cs = result.cam_stats
            cap_bits.append(f"Peak {cs['peak_quadrant']} ({cs['center_vs_border_ratio']:.2f}×)")
        render_studio_canvas(
            original_uri=orig_uri,
            heatmap_uri=heat_uri,
            boxes_uri=boxes_uri,
            caption=" · ".join(cap_bits),
            default_mode="overlay" if heat_uri else "original",
            key=f"canvas_{result.image_sha256}_{result.cam_method}_{cam_tgt}",
        )

        # One-tap Copy Result (no download needed!) + Annotated PNG download
        summary_txt = result.copyable_summary or build_copyable_summary(result.to_json_dict())
        ac1, ac2 = st.columns([1.0, 1.0], gap="small", vertical_alignment="center")
        with ac1:
            render_copy_button(summary_txt, label="Copy result", key=f"cp_{result.image_sha256}")
        dl_arr = overlay if overlay is not None else cropped_rgb
        ac2.download_button(
            "Download PNG",
            data=arr_to_png_bytes(dl_arr),
            file_name=f"{Path(filename).stem}_fieldlens.png",
            mime="image/png",
            key=f"dl_png_{filename}_{result.image_sha256}",
            width="stretch",
        )
        st.caption(
            f"Grad-CAM target: `{cam_tgt}` (activation map, not causal proof)."
            if overlay is not None
            else (result.gradcam_error or "Attribution overlay off.")
        )

        if det_objs:
            idx = st.selectbox(
                "Inspect detected object",
                list(range(len(det_objs))),
                format_func=lambda i: f"#{i + 1} {det_objs[i].label} ({det_objs[i].confidence * 100:.0f}%)",
                key=f"det_sel_{filename}",
            )
            st.image(crop_detected_object(original_pil, det_objs[idx]), caption=det_objs[idx].description, width=220)
        elif not result.detector_available:
            st.markdown(
                f'<div class="info-slab"><strong>Whole-image mode:</strong> {esc(result.detector_status)}</div>',
                unsafe_allow_html=True,
            )

        lat = result.latency
        st.markdown(
            '<div class="stat-strip">'
            f'<div class="stat-cell"><div class="stat-k">Preprocess</div><div class="stat-v">{lat.preprocess_ms:.0f}<span style="font-size:0.75rem;color:#9A9D96;"> ms</span></div></div>'
            f'<div class="stat-cell"><div class="stat-k">timm</div><div class="stat-v">{lat.timm_forward_ms:.0f}<span style="font-size:0.75rem;color:#9A9D96;"> ms</span></div></div>'
            f'<div class="stat-cell"><div class="stat-k">Open-World</div><div class="stat-v">{lat.clip_forward_ms:.0f}<span style="font-size:0.75rem;color:#9A9D96;"> ms</span></div></div>'
            f'<div class="stat-cell"><div class="stat-k">{esc(result.cam_method)}</div><div class="stat-v lime">{lat.total_ms:.0f}<span style="font-size:0.75rem;color:#9A9D96;"> ms tot</span></div></div>'
            "</div>",
            unsafe_allow_html=True,
        )

    with col_panel:
        tag_cls, outcome_txt, slab_cls = OUTCOME_META.get(
            result.outcome_code, ("tag-blue", result.outcome_code.title(), "verdict-slab")
        )
        is_fallback = result.outcome_code in ("likely", "alternatives", "general_only", "unsupported") or result.open_world_outside_trained
        clean_lbl = result.primary_label.replace("_", " ")
        if result.outcome_code == "unsupported":
            kicker_html = '<div class="v-kicker">Insufficient visual evidence</div>'
            title_html = "Outside clear match"
        elif is_fallback:
            kicker_html = '<div class="v-kicker">We found something interesting</div>'
            if result.outcome_code == "likely" and not clean_lbl.lower().startswith("possible"):
                title_html = f"Possible identification: <em>{esc(clean_lbl)}</em>"
            else:
                title_html = f"<em>{esc(clean_lbl)}</em>"
        else:
            kicker_html = ""
            title_html = esc(clean_lbl)

        engine_kind = (
            "Trained specialist"
            if result.verdict_kind == "trained_match"
            else ("Open-vocabulary recognition" if result.outcome_code != "general_only" else "General visual understanding")
        )
        scale_lbl = "classifier probability" if result.verdict_kind == "trained_match" else "relative zero-shot score"
        sig_txt = f" · SigLIP {result.siglip_max_sigmoid * 100:.0f}%" if result.siglip_max_sigmoid is not None else ""
        ood_tag = f'<span class="tag tag-warn">OOD {result.trained_ood_distance:.3f}</span>' if (result.trained_is_ood and result.trained_ood_distance is not None) else ""
        lineage_html = f'<div class="v-lineage">{esc(result.lineage_text)}</div>' if result.lineage_text else ""

        st.markdown(
            f'<div class="{slab_cls}">'
            f"{kicker_html}"
            f'<div class="v-eyebrow">{esc(engine_kind)} · {esc(result.primary_source)}</div>'
            f'<h2 class="v-title">{title_html}</h2>'
            f"{lineage_html}"
            f'<div class="v-score"><strong>{result.primary_confidence * 100:.1f}%</strong> {esc(scale_lbl)}{esc(sig_txt)}</div>'
            f'<p class="v-desc">{esc(result.plain_explanation)}</p>'
            f'<span class="tag {tag_cls}">{esc(outcome_txt)}</span>{ood_tag}'
            f"</div>",
            unsafe_allow_html=True,
        )

        # Structured Unknown Object Experience when outside confident trained match
        if is_fallback:
            broad_txt = (
                f"{result.branch_top3[0]['canonical_name']} ({result.branch_top3[0]['relative_score'] * 100:.0f}% relative branch score)"
                if result.branch_top3
                else (result.lineage_text or "Visual category unclear")
            )
            uncertain_what = (
                "Exact species, cultivar, or object subtype cannot be confirmed reliably from this visual evidence."
                if result.outcome_code != "unsupported"
                else "No taxonomy label achieved strong visual similarity."
            )
            st.markdown(
                '<div class="unknown-box">'
                f'<div class="unknown-row"><strong>What we can identify</strong>{esc(broad_txt)} · Source: {esc(engine_kind)}</div>'
                f'<div class="unknown-row"><strong>What remains uncertain</strong>{esc(uncertain_what)}</div>'
                f'<div class="unknown-row"><strong>Why we paused</strong>{esc(result.uncertainty_reason or "Matched outside the 19 supervised specialist classes.")}</div>'
                "</div>",
                unsafe_allow_html=True,
            )

        if result.disagreement_note:
            st.markdown(f'<div class="alert-slab"><strong>Model disagreement:</strong> {esc(result.disagreement_note)}</div>', unsafe_allow_html=True)

        if result.task_breakdown:
            hd = "Crop Tasks (Species · Health · Symptom · Caution)" if (result.trained_domain == "crops" or "crop" in result.lineage_text.lower() or "leaf" in result.lineage_text.lower()) else "Road Tasks (Surface · Defect · Localization · Severity)"
            render_task_breakdown(result.task_breakdown, hd)

        # Alternative matches switcher
        panels = ["Open-World VLM", "ImageNet-1K"]
        if result.trained_top5:
            panels.insert(0, "Specialist Model")
        chosen = st.radio("Score source", panels, horizontal=True, key=f"src_{result.image_sha256}_{result.clip_model_id}", label_visibility="collapsed")
        if chosen == "Specialist Model" and result.trained_top5:
            warn_html = f'<div class="tag tag-warn" style="white-space:normal;">{esc(result.trained_warning)}</div>' if result.trained_warning else ""
            st.markdown(
                f'<div class="slab"><div class="slab-k">Classifier probability · {esc(result.trained_domain)} head</div>'
                f'{render_bars(result.trained_top5, "s-fill-lime")}{warn_html}</div>',
                unsafe_allow_html=True,
            )
        elif chosen == "Open-World VLM":
            st.markdown(
                f'<div class="slab"><div class="slab-k">Zero-shot relative score · {esc(result.clip_model_id)}</div>'
                f'{render_bars(result.clip_top5, "s-fill-blue")}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="slab"><div class="slab-k">ImageNet-1K softmax · {esc(result.backbone_id)}</div>'
                f'{render_bars(result.timm_top5, "s-fill-muted")}</div>',
                unsafe_allow_html=True,
            )

        if result.reference_image_path:
            ref_uri = thumb_data_uri(str(PROJECT_ROOT / result.reference_image_path), (160, 120))
            if ref_uri:
                st.markdown(
                    f'<div class="ref-strip"><img src="{ref_uri}" alt="Dataset reference sample" />'
                    f'<div><div class="stat-k">Dataset Reference</div>'
                    f'<div style="font-size:0.82rem;color:#C9CBC3;"><code>{esc(result.reference_image_path)}</code></div></div></div>',
                    unsafe_allow_html=True,
                )

        # Consent-gated tracking & quick correction
        bc1, bc2 = st.columns(2, gap="small")
        if bc1.button("Save run (consent)", key=f"sv_{result.image_sha256}", width="stretch"):
            rid = save_consented_prediction(
                consent_granted=True,
                filename=filename,
                image_sha256=result.image_sha256 or "",
                primary_label=result.primary_label,
                primary_confidence=result.primary_confidence,
                primary_source=result.primary_source,
                clip_top1=result.clip_top5[0].label if result.clip_top5 else "",
                timm_top1=result.timm_top5[0].label if result.timm_top5 else "",
                trained_domain=result.trained_domain,
                ood_distance=result.trained_ood_distance,
                is_ood=result.trained_is_ood,
                is_uncertain=result.is_uncertain,
                latency_ms=result.latency.total_ms,
                backbone_id=result.backbone_id,
            )
            st.success(f"Saved as #{rid} in Tracker (About → Review Queue).")
        with bc2.popover("Suggest correction", width="stretch"):
            cl = st.text_input("Actual label", placeholder="e.g. Scarlet Macaw", key=f"cl_{result.image_sha256}")
            cn = st.text_input("Notes", placeholder="optional", key=f"cn_{result.image_sha256}")
            if st.button("Save for review", key=f"cb_{result.image_sha256}"):
                if cl.strip():
                    rid = save_consented_prediction(
                        consent_granted=True,
                        filename=filename,
                        image_sha256=result.image_sha256 or "",
                        primary_label=result.primary_label,
                        primary_confidence=result.primary_confidence,
                        primary_source=result.primary_source,
                        clip_top1=result.clip_top5[0].label if result.clip_top5 else "",
                        timm_top1=result.timm_top5[0].label if result.timm_top5 else "",
                        trained_domain=result.trained_domain,
                        ood_distance=result.trained_ood_distance,
                        is_ood=result.trained_is_ood,
                        is_uncertain=result.is_uncertain,
                        latency_ms=result.latency.total_ms,
                        backbone_id=result.backbone_id,
                    )
                    if rid is not None:
                        update_feedback(rid, feedback_status="retrain_candidate", human_label=cl, notes=cn)
                        st.success(f"Queued #{rid} — never auto-trained.")

        # Quick grounded questions
        qc = st.columns(3, gap="small")
        inline_q: Optional[str] = None
        for idx, q in enumerate(["Why this label?", "Where is CAM?", "Can I trust it?"]):
            if qc[idx].button(q, key=f"iq_{result.image_sha256}_{idx}", width="stretch"):
                inline_q = q
        imap = st.session_state.setdefault("inline_by_image", {})
        ikey = result.image_sha256 or filename
        if inline_q:
            q_send = "Where is Grad-CAM looking?" if inline_q == "Where is CAM?" else inline_q
            imap[ikey] = (q_send, *answer_question(q_send, result, trained_metrics, shortcut_metrics, llm_provider, api_key))
        if ikey in imap:
            lq, lans, lbadge = imap[ikey]
            st.markdown(f"**{lq}** · `{lbadge}`\n\n{lans}")

    if result.neighbors:
        st.markdown('<div class="section-bar"><h4>Nearest Training Examples</h4><span>OpenCLIP ViT-B-32 cosine similarity · train split only</span></div>', unsafe_allow_html=True)
        nc = []
        for nb in result.neighbors[:5]:
            uri = thumb_data_uri(str(PROJECT_ROOT / nb.path), (320, 240)) if nb.exists_locally else ""
            it = f'<img src="{uri}" alt="{esc(nb.label)} neighbor" />' if uri else ""
            nc.append(f'<div class="nn-card">{it}<div class="nn-body"><div class="nn-sim">{nb.similarity:.3f}</div><div class="nn-lbl">{esc(nb.label.replace("_", " "))}</div><div class="nn-src">{esc(nb.domain)} · {esc(nb.source)}</div></div></div>')
        st.markdown(f'<div class="nn-grid">{"".join(nc)}</div>', unsafe_allow_html=True)

    # FieldLens 2.0 modular Deep Intelligence suite (additive, non-destructive)
    render_intelligence_suite(
        filename,
        original_pil,
        result,
        trained_metrics,
        cached_taxonomy(),
        backbone_id=result.backbone_id,
        input_size=224 if "mobilenet" in result.backbone_id.lower() else 384,
        clip_model_name=result.clip_model_id.split("/")[0],
        clip_pretrained=result.clip_model_id.split("/")[1] if "/" in result.clip_model_id else "laion2b_s34b_b79k",
        domain_mode=result.domain_mode,
        custom_labels=[],
        device=get_best_device(),
    )

    # Collapsible Technical Details drawer (hidden by default)
    with st.expander("Technical details — models, score scales & JSON"):
        render_copy_button(result.copyable_summary or build_copyable_summary(result.to_json_dict()), label="Copy full summary", key=f"cp_tech_{result.image_sha256}")
        st.code(result.copyable_summary or build_copyable_summary(result.to_json_dict()), language="text")
        t1, t2 = st.columns(2, gap="medium")
        with t1:
            st.markdown(
                f"- **Device:** `{result.device}`\n"
                f"- **Vision-Language:** `{result.clip_model_id}` (entropy `{result.clip_entropy_norm:.3f}`)\n"
                f"- **Attribution Backbone:** `{result.backbone_id}` (entropy `{result.timm_entropy_norm:.3f}`)\n"
                f"- **Grad-CAM:** `{result.cam_method}` → `{cam_tgt}`\n"
                f"- **OOD Distance:** `{result.trained_ood_distance}` (`is_ood={result.trained_is_ood}`)\n"
                f"- **Multi-object Detector:** `{result.detector_available}`\n"
                f"- **SHA-256:** `{(result.image_sha256 or '')[:16]}…`"
            )
        with t2:
            if result.score_type_note:
                st.markdown("**Score-scale definitions:**")
                for k, v in result.score_type_note.items():
                    st.markdown(f"- `{k}`: {v}")
        if result.branch_top3:
            st.markdown(
                "**Coarse branch routing:** "
                + ", ".join(f"`{b['canonical_name']}` ({b['relative_score'] * 100:.1f}% rel, cos {b['cosine_similarity']:.3f})" for b in result.branch_top3)
            )
        payload = json.dumps(result.to_json_dict(), indent=2)
        st.code(payload, language="json")
        st.download_button("Download full JSON report", payload, f"{Path(filename).stem}_report.json", "application/json", width="content")


def render_studio_page(tax: Taxonomy, trained_metrics: Optional[dict], shortcut_metrics: Optional[dict]) -> None:
    device = get_best_device()
    det_probe = probe_detector_availability()

    with st.sidebar:
        st.markdown("### Recognition Settings")
        clip_label = st.selectbox("Vision-Language Model", list(OPENCLIP_CHOICES.keys()), index=0)
        clip_model_name, clip_pretrained = OPENCLIP_CHOICES[clip_label]
        domain_mode = st.selectbox("Label Scope", SCOPE_OPTIONS, index=0)
        with st.expander("Advanced controls"):
            bb_keys = list(BACKBONE_CHOICES.keys())
            default_bb_idx = len(bb_keys) - 1 if device == "cpu" else 0
            backbone_label = st.selectbox("Attribution Backbone", bb_keys, index=default_bb_idx)
            backbone_id, input_size = BACKBONE_CHOICES[backbone_label]
            custom_raw = st.text_input("Custom zero-shot labels", placeholder="macaw, hibiscus, espresso")
            custom_labels = [x.strip() for x in custom_raw.split(",") if x.strip()]
            enable_gradcam = st.toggle("Grad-CAM overlay", value=True)
            cam_method = st.radio("Method", list(CAM_METHODS), horizontal=True)
            cam_rank_lbl = st.selectbox("Target timm class", ["Top-1", "Top-2", "Top-3", "Top-4", "Top-5"], index=0)
            cam_target_rank = int(cam_rank_lbl.split("-")[1]) - 1
            colormap_name = st.selectbox("Colormap", list(COLORMAPS.keys()), index=0)
            cam_alpha = st.slider("Overlay opacity", 0.15, 0.85, 0.45, 0.05)
            enable_detector = st.toggle("Local detector hook", value=det_probe.available, help=det_probe.status_message)
            auto_log = st.toggle("Consent: auto-save runs", value=False)
            llm_provider = st.selectbox("Assistant LLM", ["Local (No API Key)", "Gemini", "OpenAI", "Groq"], index=0)
            api_key = st.text_input(f"{llm_provider} API Key", type="password") if llm_provider != "Local (No API Key)" else ""
        st.caption(f"Device: `{device_label(device)}` · Detector: `{'ready' if det_probe.available else 'offline whole-image'}`")

    # Camouflaged SVG outline watermark behind Studio (Aceternity Text Hover Effect)
    watermark_text = "OPTICS"
    st.markdown(
        '<style>'
        'div[data-testid="stAppViewContainer"],'
        'div[data-testid="stMain"],'
        'section[data-testid="stMain"] { background: transparent !important; background-color: transparent !important; }'
        '.block-container .stElementContainer { position: relative; z-index: 1; }'
        '.block-container .stElementContainer:has(#fl-studio-watermark),'
        '.block-container .stElementContainer:has(iframe[title="fieldlens.components.fieldlens_text_hover_effect"]) {'
        ' position: static !important; z-index: auto !important; height: 0 !important; margin: 0 !important; padding: 0 !important; overflow: visible !important; }'
        '.block-container .stElementContainer:has(iframe[title="fieldlens.components.fieldlens_text_hover_effect"]) iframe {'
        ' height: 0 !important; width: 0 !important; position: fixed !important; opacity: 0 !important; pointer-events: none !important; }'
        '</style>'
        '<div id="fl-studio-watermark" aria-hidden="true">'
        '<svg id="fl-studio-hover-svg" data-theme="dark" viewBox="0 0 300 100" xmlns="http://www.w3.org/2000/svg">'
        '<defs>'
        '<linearGradient id="flTextGradient" gradientUnits="userSpaceOnUse" x1="0%" y1="0%" x2="100%" y2="0%"></linearGradient>'
        '<radialGradient id="flRevealMask" gradientUnits="userSpaceOnUse" r="20%" cx="50%" cy="50%">'
        '<stop offset="0%" stop-color="white" />'
        '<stop offset="100%" stop-color="black" />'
        '</radialGradient>'
        '<mask id="flTextMask"><rect x="0" y="0" width="100%" height="100%" fill="url(#flRevealMask)" /></mask>'
        '</defs>'
        f'<text id="flHoverGhostText" x="50%" y="52%" text-anchor="middle" dominant-baseline="middle" class="fl-wm-text fl-wm-ghost">{esc(watermark_text)}</text>'
        f'<text x="50%" y="52%" text-anchor="middle" dominant-baseline="middle" class="fl-wm-text fl-wm-base fl-wm-draw">{esc(watermark_text)}</text>'
        f'<text id="flHoverGradText" x="50%" y="52%" text-anchor="middle" dominant-baseline="middle" stroke="url(#flTextGradient)" mask="url(#flTextMask)" class="fl-wm-text fl-wm-grad">{esc(watermark_text)}</text>'
        '</svg></div>',
        unsafe_allow_html=True,
    )
    render_text_hover_effect(text=watermark_text, duration=0.14, theme="dark", key="studio_hover_wm")

    # Proper Studio page header (crisp, minimal — generous space)
    has_active = st.session_state.get("active_result") is not None
    st.markdown(
        '<div class="page-head">'
        '<div>'
        '<div class="page-eyebrow">FieldLens Studio</div>'
        '<h1 class="page-title">Identify <em>anything</em> in view.</h1>'
        '<p class="page-sub">Upload a photo to get a classification, honest confidence, and activation map.</p>'
        "</div>"
        '<div class="studio-chips">'
        f'<span class="st-chip live">{"● Active" if has_active else "○ Ready"}</span>'
        f'<span class="st-chip">{esc(device_label(device))}</span>'
        f'<span class="st-chip">19 Trained · {len(tax.nodes)} Total</span>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    studio_tool = st.radio(
        "Studio tool",
        ["Single Inspection", "Image Comparison Lab"],
        horizontal=True,
        key="studio_tool_mode",
        label_visibility="collapsed",
    )
    if studio_tool == "Image Comparison Lab":
        render_comparison_lab(
            tax,
            backbone_id=backbone_id,
            input_size=input_size,
            clip_model_name=clip_model_name,
            clip_pretrained=clip_pretrained,
            domain_mode=domain_mode,
            custom_labels=custom_labels,
            device=device,
        )
        return

    up_col, cam_col = st.columns([1.68, 0.32], gap="medium", vertical_alignment="center")
    with up_col:
        uploaded = st.file_uploader(
            "Drop an image or browse (JPG, PNG, WebP, BMP, TIFF · max 20 MB)",
            type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"],
            label_visibility="collapsed",
            key="studio_uploader",
        )
    with cam_col:
        use_cam = st.toggle("Use webcam", value=False, key="studio_cam_toggle")
    cam_photo = st.camera_input("Capture from webcam", label_visibility="collapsed") if use_cam else None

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
        st.markdown(
            '<div class="info-slab" style="margin-top:0.85rem;border-left-color:#D7F36A;">'
            '<strong>Also inside Studio:</strong> switch to <strong>Image Comparison Lab</strong> above to compare two photos '
            'with OpenCLIP/SigLIP cosine similarity + a pixel difference heatmap — plus <strong>Model Debate</strong>, '
            '<strong>Region Cropping</strong>, and a <strong>7-Variant Consistency Test</strong> after every run.'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="studio-guide-grid">'
            '<div class="sg-cell"><div class="sg-num">01</div><div class="sg-title">Drop or capture</div>'
            '<p class="sg-desc">Any angle, JPG / PNG / WebP.</p></div>'
            '<div class="sg-cell"><div class="sg-num">02</div><div class="sg-title">Classify</div>'
            '<p class="sg-desc">19 trained classes + 267 zero-shot.</p></div>'
            '<div class="sg-cell"><div class="sg-num">03</div><div class="sg-title">Copy or inspect</div>'
            '<p class="sg-desc">One-tap copy, heatmap, or PNG.</p></div>'
            "</div>",
            unsafe_allow_html=True,
        )

        scope_guides = {
            "Auto": ("Recommended", "Picks the right engine automatically.", "Dog · Macaw · Mango · Coffee cup"),
            "Animals": ("10 trained · 80+ open", "Dog, Cat, Cow, Horse, Sheep, Chicken, Butterfly, Elephant, Spider, Squirrel.", "Try: parrot, fox, tiger"),
            "Fruits": ("4 trained · 50+ open", "Apple, Banana, Mango, Orange — other produce runs zero-shot.", "Try: avocado, kiwi, tomato"),
            "Crops": ("2 trained · 38 sub-labels", "Healthy vs Diseased + host species & symptom hints.", "Try: spotted leaf, sunflower"),
            "Roads": ("3 trained · RDD2022", "Cracks, Normal Roads, Potholes (rough screening only).", "Try: pothole, wet street"),
            "Objects": ("Zero-shot", "Vehicles, food, electronics, furniture, rooms & landscapes.", "Try: laptop, pizza, watch"),
        }
        st.markdown('<div class="section-bar"><h4>What works best</h4><span>Tap to preview</span></div>', unsafe_allow_html=True)
        pick_sc = st.radio("Scope preview", list(scope_guides.keys()), horizontal=True, key="studio_scope_preview", label_visibility="collapsed")
        sc_badge, sc_body, sc_try = scope_guides[pick_sc]
        st.markdown(
            f'<div class="slab" style="margin-top:0.55rem;padding:1.25rem 1.35rem;">'
            f'<div class="slab-k">{esc(sc_badge)} · {esc(clip_model_name)}</div>'
            f'<p style="margin:0 0 0.45rem 0;color:#F4F2EC;font-size:0.95rem;line-height:1.5;">{esc(sc_body)}</p>'
            f'<div style="font-family:var(--font-mono);font-size:0.74rem;color:#9A9D96;">{esc(sc_try)}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-bar"><h4>Example specimens</h4><span>Tap to test live</span></div>', unsafe_allow_html=True)
        tiles = []
        for lbl, dom, path in SAMPLE_GALLERY:
            uri = thumb_data_uri(str(path), (380, 285))
            tiles.append(f'<div class="sample-tile"><img src="{uri}" alt="{esc(lbl)} sample" /><div class="sample-cap">{esc(lbl)}<span>{esc(dom)}</span></div></div>')
        st.markdown(f'<div class="sample-strip">{"".join(tiles)}</div>', unsafe_allow_html=True)
        st.markdown('<div class="v-gap"></div>', unsafe_allow_html=True)
        bcols = st.columns(len(SAMPLE_GALLERY), gap="small")
        for i, (lbl, _, path) in enumerate(SAMPLE_GALLERY):
            if bcols[i].button(f"Inspect {lbl}", key=f"qs_{lbl}", width="stretch"):
                st.session_state["selected_sample"] = (lbl, str(path))
                st.rerun()

        st.markdown(
            '<div class="section-bar" style="margin-top:2.1rem;">'
            '<h4>Upload &amp; Check For Yourself</h4>'
            '<span>Interactive split-flap board · cycle or type any message</span></div>',
            unsafe_allow_html=True,
        )
        render_text_flipping_board(
            messages=[
                "UPLOAD ANY PHOTO.\n{G}{Y}{B}{R}{O}{V}\nCHECK FOR YOURSELF!",
                "19 TRAINED CLASSES.\n267 OPEN CONCEPTS.\nZERO GUESSWORK.",
                "DOG. PARROT. MANGO.\nCRACKED ROAD. LEAF.\nTRY ANYTHING.",
                "TWO AI ENGINES.\nONE HONEST VERDICT.\nMODEL DEBATE READY.",
                "DROP A PHOTO ABOVE\nSEE WHERE THE AI\nACTUALLY LOOKS.",
            ],
            interval_ms=6000,
            key="studio_flipping_board",
        )
        return

    val = validate_image_bytes(active_bytes, active_name, max_mb=20.0)
    if not val.ok or val.image is None:
        st.error(val.error_message or "Could not read image.")
        if st.session_state.get("selected_sample") and st.button("← Back to samples"):
            st.session_state["selected_sample"] = None
            st.rerun()
        return

    hl, hr = st.columns([3.2, 0.8], vertical_alignment="center")
    hl.markdown(f"#### Specimen: `{active_name}`")
    if st.session_state.get("selected_sample") and uploaded is None and cam_photo is None:
        if hr.button("← Clear", width="stretch"):
            st.session_state["selected_sample"] = None
            st.session_state["cached_run"] = None
            st.session_state["active_result"] = None
            st.rerun()

    img_sha = hashlib.sha256(active_bytes).hexdigest()
    run_key = (
        active_name, img_sha, backbone_id, clip_model_name, domain_mode, custom_raw,
        enable_gradcam, cam_method, cam_target_rank, colormap_name, cam_alpha, enable_detector,
    )
    cached_run = st.session_state.get("cached_run")
    if cached_run and cached_run[0] == run_key:
        _, result, overlay, cropped = cached_run
    else:
        try:
            with st.spinner("Observing across specialist & open-world engines…"):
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
            st.error(f"Could not complete inference ({type(exc).__name__}). For offline runs, select `ViT-B-32` or `ViT-L-14` in the sidebar.")
            return
        st.session_state["cached_run"] = (run_key, result, overlay, cropped)
        if auto_log:
            save_consented_prediction(
                consent_granted=True,
                filename=active_name, image_sha256=img_sha,
                primary_label=result.primary_label, primary_confidence=result.primary_confidence,
                primary_source=result.primary_source,
                clip_top1=result.clip_top5[0].label if result.clip_top5 else "",
                timm_top1=result.timm_top5[0].label if result.timm_top5 else "",
                trained_domain=result.trained_domain, ood_distance=result.trained_ood_distance,
                is_ood=result.trained_is_ood, is_uncertain=result.is_uncertain,
                latency_ms=result.latency.total_ms, backbone_id=result.backbone_id,
            )
    st.session_state["active_result"] = result
    render_studio_result(active_name, val.image, result, overlay, cropped, trained_metrics, shortcut_metrics, llm_provider, api_key)


def render_explore_page(tax: Taxonomy, trained_metrics: Optional[dict]) -> None:
    st.markdown(
        '<div class="page-head"><div>'
        '<div class="page-eyebrow">Interactive Visual Atlas</div>'
        f'<h1 class="page-title">Explore <em>{len(tax.nodes)}</em> concepts.</h1>'
        '<p class="page-sub">Searchable parent-child taxonomy across animals, birds, plants, fruits, vegetables, crops, roads, and everyday objects. Every node reports its actual support level.</p>'
        "</div></div>",
        unsafe_allow_html=True,
    )
    cnts = tax.status_counts()
    st.markdown(
        '<div class="stat-strip cols-5">'
        f'<div class="stat-cell"><div class="stat-k">Concepts</div><div class="stat-v">{len(tax.nodes)}</div><div class="stat-sub">6 domains</div></div>'
        f'<div class="stat-cell"><div class="stat-k">Trained</div><div class="stat-v lime">{cnts.get("TRAINED", 0)}</div><div class="stat-sub">Specialist heads</div></div>'
        f'<div class="stat-cell"><div class="stat-k">Open-Vocab</div><div class="stat-v">{cnts.get("ZERO-SHOT", 0)}</div><div class="stat-sub">Zero-shot VLM</div></div>'
        f'<div class="stat-cell"><div class="stat-k">Experimental</div><div class="stat-v">{cnts.get("EXPERIMENTAL", 0)}</div><div class="stat-sub">Verify visually</div></div>'
        f'<div class="stat-cell"><div class="stat-k">Unsupported</div><div class="stat-v">{cnts.get("NOT_YET_SUPPORTED", 0)}</div><div class="stat-sub">Documented gaps</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    prefill_dom = st.session_state.pop("explore_domain_init", None)
    prefill_q = st.session_state.pop("explore_query_init", None)
    if prefill_dom is not None:
        st.session_state["atlas_dom"] = prefill_dom
    if prefill_q is not None:
        st.session_state["atlas_q"] = prefill_q

    dom_opts = ["all"] + sorted(tax.domain_meta.keys())
    c1, c2, c3 = st.columns([1.8, 1.0, 1.0], gap="small")
    q = c1.text_input("Search atlas", placeholder="parrot, hibiscus, blight, mango, camera…", key="atlas_q")
    dom = c2.selectbox("Category", dom_opts, format_func=lambda k: "All categories" if k == "all" else tax.domain_meta[k]["title"], key="atlas_dom")
    st_f = c3.selectbox(
        "Support status",
        ["all", "TRAINED", "ZERO-SHOT", "EXPERIMENTAL", "NOT_YET_SUPPORTED"],
        format_func=lambda k: "All statuses" if k == "all" else STATUS_LABELS[k][0],
        key="atlas_status",
    )

    hits = tax.search(query=q, domain=dom, status=st_f)
    st.caption(f"Showing {min(len(hits), 48)} of {len(hits)} matching concepts. Representative preview thumbnails appear only for committed trained samples.")
    if not hits:
        st.info("No concepts matched those filters. Clear search or switch category.")
    else:
        cards = []
        for n in hits[:48]:
            badge_lbl, badge_cls = STATUS_LABELS.get(n.support_status, (n.support_status, "tag-muted"))
            prev = resolve_preview_image(n, PROJECT_ROOT)
            img_tag = f'<img src="{thumb_data_uri(str(prev), (360, 225))}" alt="{esc(n.canonical_name)} sample" />' if prev else ""
            sci = f'<div class="atlas-sci">{esc(n.scientific_name)}</div>' if n.scientific_name else ""
            syns = f" · Also: {', '.join(n.synonyms[:3])}" if n.synonyms else ""
            meth = ", ".join(n.recognition_methods) if n.recognition_methods else "none yet"
            cards.append(
                f'<article class="atlas-card">{img_tag}'
                f'<div class="atlas-card-head"><div class="atlas-card-title">{esc(n.canonical_name)}</div>'
                f'<span class="tag {badge_cls}" style="margin:0;">{esc(badge_lbl)}</span></div>'
                f"{sci}"
                f'<div class="atlas-lineage">{esc(tax.lineage_text(n.id))}</div>'
                f'<p class="atlas-desc">{esc(n.description)}{esc(syns)}</p>'
                f'<div class="atlas-foot">Methods: {esc(meth)}</div>'
                f"</article>"
            )
        st.markdown(f'<div class="atlas-grid">{"".join(cards)}</div>', unsafe_allow_html=True)

    # Interactive Spot the Class photo quiz inside Explore
    st.markdown('<div class="section-bar"><h4>Spot the Class</h4><span>Beat the classifier on real committed sample photos</span></div>', unsafe_allow_html=True)
    pool = [
        (d, cn, PROJECT_ROOT / "samples" / "classes" / d / f"{cn}.jpg")
        for d in ("animals", "fruits", "crops", "roads")
        for cn in DEFAULT_TRAINED_CLASSES[d]
        if (PROJECT_ROOT / "samples" / "classes" / d / f"{cn}.jpg").exists()
    ]
    if len(pool) >= 4:
        st.session_state.setdefault("quiz_round", 0)
        st.session_state.setdefault("quiz_score", 0)
        st.session_state.setdefault("quiz_total", 0)
        st.session_state.setdefault("quiz_answered", None)
        rnd = int(st.session_state["quiz_round"])
        t_dom, t_cls, t_path = pool[rnd % len(pool)]
        opts = sorted(random.Random(101 + rnd * 17).sample([c for _, c, _ in pool if c != t_cls], 3) + [t_cls])
        ql, qr = st.columns([0.9, 1.4], gap="large", vertical_alignment="center")
        ql.image(str(t_path), caption=f"Score {st.session_state['quiz_score']} / {st.session_state['quiz_total']} · {t_dom.title()}", width="stretch")
        with qr:
            ans = st.session_state["quiz_answered"]
            oc = st.columns(2, gap="small")
            for idx, opt in enumerate(opts):
                if oc[idx % 2].button(opt.replace("_", " "), key=f"qz_{rnd}_{opt}", width="stretch", disabled=ans is not None):
                    st.session_state["quiz_answered"] = opt
                    st.session_state["quiz_total"] += 1
                    if opt == t_cls:
                        st.session_state["quiz_score"] += 1
                    st.rerun()
            if ans is not None:
                f1 = "—"
                for pc in (trained_metrics or {}).get("domains", {}).get(t_dom, {}).get("per_class", []):
                    if str(pc.get("class_name")) == t_cls:
                        f1 = f"{float(pc['f1']) * 100:.0f}%"
                clean_t = t_cls.replace("_", " ")
                (st.success if ans == t_cls else st.warning)(f"{'Correct' if ans == t_cls else 'Not quite'} — **{clean_t}** (model test F1: {f1}).")
                ac1, ac2 = st.columns(2, gap="small")
                if ac1.button("Next specimen", key=f"qn_{rnd}", width="stretch"):
                    st.session_state["quiz_round"] = rnd + 1
                    st.session_state["quiz_answered"] = None
                    st.rerun()
                if ac2.button("Open in Studio →", key=f"qi_{rnd}", width="stretch"):
                    st.session_state["selected_sample"] = (clean_t, str(t_path))
                    st.session_state["active_page"] = "studio"
                    st.rerun()


def render_how_page(shortcut_metrics: Optional[dict]) -> None:
    """Decision-flow walkthrough, 5-outcome semantics, and real scenario simulator (distinct from Models)."""
    st.markdown(
        '<div class="page-head"><div>'
        '<div class="page-eyebrow">System Walkthrough · Decision Logic</div>'
        '<h1 class="page-title">From pixels to <em>honest answers</em>.</h1>'
        '<p class="page-sub">How FieldLens decides between specialist classification, open-world matching, disagreement warnings, and saying "I am not sure." For benchmark accuracy and dataset audits, open Models.</p>'
        "</div></div>",
        unsafe_allow_html=True,
    )

    # Custom SVG Decision Flow Diagram
    flow_svg = (
        '<svg viewBox="0 0 920 210" style="width:100%;min-width:680px;height:auto;display:block;" role="img" aria-label="FieldLens dual-engine decision flow">'
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#9A9D96"/></marker></defs>'
        '<rect x="12" y="70" width="136" height="68" fill="#191B19" stroke="rgba(244,242,236,0.28)"/>'
        '<text x="80" y="99" fill="#F4F2EC" font-size="11.5" font-weight="600" text-anchor="middle">INPUT IMAGE</text>'
        '<text x="80" y="117" fill="#9A9D96" font-size="9" font-family="monospace" text-anchor="middle">EXIF + RGB + 384px</text>'
        '<line x1="148" y1="104" x2="208" y2="54" stroke="#9A9D96" stroke-width="1.2" marker-end="url(#arr)"/>'
        '<line x1="148" y1="104" x2="208" y2="104" stroke="#9A9D96" stroke-width="1.2" marker-end="url(#arr)"/>'
        '<line x1="148" y1="104" x2="208" y2="156" stroke="#9A9D96" stroke-width="1.2" marker-end="url(#arr)"/>'
        '<rect x="212" y="20" width="210" height="58" fill="#141813" stroke="rgba(215,243,106,0.55)"/>'
        '<text x="317" y="45" fill="#D7F36A" font-size="11" font-weight="600" text-anchor="middle">SPECIALIST BRANCH</text>'
        '<text x="317" y="62" fill="#C9CBC3" font-size="9" font-family="monospace" text-anchor="middle">Router → 19 calibrated classes</text>'
        '<rect x="212" y="84" width="210" height="44" fill="#13161B" stroke="rgba(110,168,254,0.55)"/>'
        '<text x="317" y="105" fill="#6EA8FE" font-size="11" font-weight="600" text-anchor="middle">OPEN-WORLD BRANCH</text>'
        '<text x="317" y="119" fill="#C9CBC3" font-size="9" font-family="monospace" text-anchor="middle">40+ branches → 267 concepts</text>'
        '<rect x="212" y="138" width="210" height="50" fill="#191B19" stroke="rgba(244,242,236,0.22)"/>'
        '<text x="317" y="160" fill="#F4F2EC" font-size="11" font-weight="600" text-anchor="middle">ATTRIBUTION BRANCH</text>'
        '<text x="317" y="176" fill="#9A9D96" font-size="9" font-family="monospace" text-anchor="middle">Grad-CAM++ · Detector check</text>'
        '<line x1="422" y1="49" x2="490" y2="96" stroke="#9A9D96" stroke-width="1.2" marker-end="url(#arr)"/>'
        '<line x1="422" y1="106" x2="490" y2="106" stroke="#9A9D96" stroke-width="1.2" marker-end="url(#arr)"/>'
        '<line x1="422" y1="163" x2="490" y2="116" stroke="#9A9D96" stroke-width="1.2" marker-end="url(#arr)"/>'
        '<rect x="494" y="64" width="182" height="82" fill="#191B19" stroke="rgba(240,180,91,0.55)"/>'
        '<text x="585" y="92" fill="#F0B45B" font-size="11" font-weight="600" text-anchor="middle">CONFLICT &amp; OOD GATE</text>'
        '<text x="585" y="110" fill="#C9CBC3" font-size="9" font-family="monospace" text-anchor="middle">Cosine dist · Entropy</text>'
        '<text x="585" y="125" fill="#C9CBC3" font-size="9" font-family="monospace" text-anchor="middle">Cross-engine agreement</text>'
        '<line x1="676" y1="105" x2="726" y2="105" stroke="#9A9D96" stroke-width="1.2" marker-end="url(#arr)"/>'
        '<rect x="730" y="54" width="176" height="102" fill="#141813" stroke="rgba(215,243,106,0.5)"/>'
        '<text x="818" y="80" fill="#F4F2EC" font-size="11" font-weight="600" text-anchor="middle">HONEST VERDICT</text>'
        '<text x="818" y="99" fill="#D7F36A" font-size="8.8" font-family="monospace" text-anchor="middle">1 · Confident match</text>'
        '<text x="818" y="114" fill="#6EA8FE" font-size="8.8" font-family="monospace" text-anchor="middle">2 · Possible ID</text>'
        '<text x="818" y="129" fill="#F0B45B" font-size="8.8" font-family="monospace" text-anchor="middle">3 · Alternatives / Gen.</text>'
        '<text x="818" y="144" fill="#9A9D96" font-size="8.8" font-family="monospace" text-anchor="middle">4 · Low evidence</text>'
        "</svg>"
    )
    st.markdown(f'<div class="flow-box">{flow_svg}</div>', unsafe_allow_html=True)

    # Interactive Real-World Scenario Simulator
    st.markdown('<div class="section-bar"><h4>What Happens If I Upload…</h4><span>Pick a scenario to trace FieldLens step by step</span></div>', unsafe_allow_html=True)
    scenarios = {
        "A scarlet macaw (unlisted bird)": [
            ("Detect", "The specialist router sees an animal-like scene, but the 10-class Animals probe has no parrot or macaw class."),
            ("Override", "Hierarchical open-world scoring matches Animals → Birds → Parrot / Macaw strongly outside the trained vocabulary."),
            ("Present", "Switches cleanly to Open-Vocabulary mode with 'We found something interesting' + lineage breadcrumb and alternatives."),
            ("Honesty", "Never pretends the bird is a Chicken or Dog just to output a trained label."),
        ],
        "A blushed ripe mango": [
            ("Detect", "Both the specialist Fruits head (clip_linear) and open-world Fruits branch examine skin tone, silhouette, and calyx cues."),
            ("Compare", "The calibrated Fruits probe strongly favors Mango; open-world candidates verify whether red blush causes Pear/Apple confusion."),
            ("Present", "Returns a Confident match via Trained Fruits Model alongside a real reference thumbnail and Grad-CAM++ focus check."),
            ("Honesty", "Notes inside Technical Details that 75.2% of Fruits training data are 100×100 cut-outs."),
        ],
        "A spotted tomato leaf": [
            ("Detect", "Routes into Crops and splits evaluation into 4 separate sub-tasks rather than one forced label."),
            ("Compare", "Task A estimates host species zero-shot; Task B runs the binary Healthy/Diseased probe; Task C scores experimental disease patterns."),
            ("Present", "Displays Tasks A–D side by side with the mandatory Task D preliminary-screening caveat."),
            ("Honesty", "Never gives a definitive agricultural diagnosis or pretends leaf discoloration always means infection."),
        ],
        "An abstract pattern or blurry shot": [
            ("Detect", "Image validation passes cleanly, then raw cosine similarity stays below 0.20 (or SigLIP max sigmoid stays below 0.08)."),
            ("Gate", "Even if relative softmax pushes one label higher, the absolute similarity gate blocks a fake confident winner."),
            ("Present", "Emits 'Insufficient visual evidence' (unsupported) and suggests a closer photo, domain hint, or custom labels."),
            ("Honesty", "Refuses to fabricate species precision out of visual noise."),
        ],
        "Multiple objects in one scene": [
            ("Detect", "Calls the optional local detector adapter (fieldlens/detection.py) to check for installed YOLO/torchvision weights."),
            ("Check", "If local weights exist, crops each bounding box for individual inspection; if absent, reports whole-image mode honestly."),
            ("Present", "Runs full-frame recognition without drawing fake bounding boxes and tells the user which objects may compete."),
            ("Honesty", "Users can inspect Grad-CAM++ attention regions to see which subject drove the ImageNet-1K backbone."),
        ],
    }
    pick_s = st.radio("Scenario", list(scenarios.keys()), horizontal=False, key="how_scenario", label_visibility="collapsed")
    steps_html = "".join(f'<div class="scenario-step"><span class="scenario-tag">{esc(tag)}</span><span>{esc(txt)}</span></div>' for tag, txt in scenarios[pick_s])
    st.markdown(f'<div class="scenario-slab">{steps_html}</div>', unsafe_allow_html=True)

    # The 5 Outcome States visual guide
    st.markdown('<div class="section-bar"><h4>The Five Outcome States</h4><span>Distinct visual treatments replace vague percentages</span></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="outcome-grid-5">'
        '<div class="oc-card c-lime"><span class="tag tag-lime" style="margin:0;">A</span><h5>Confident Match</h5><p>High score with clear margin and no major engine conflict. Ready to inspect or log.</p></div>'
        '<div class="oc-card c-blue"><span class="tag tag-blue" style="margin:0;">B</span><h5>Possible ID</h5><p>Moderate evidence. Displays "Possible identification:" and urges checking alternatives.</p></div>'
        '<div class="oc-card c-warn"><span class="tag tag-warn" style="margin:0;">C</span><h5>Alternatives</h5><p>Multiple candidates sit close together. Shows ranked contenders instead of picking a winner blindly.</p></div>'
        '<div class="oc-card c-blue"><span class="tag tag-blue" style="margin:0;">D</span><h5>General Only</h5><p>Broad group (like Birds or Flowers) is clear, while the exact species cannot be verified.</p></div>'
        '<div class="oc-card c-warn"><span class="tag tag-muted" style="margin:0;">E</span><h5>Low Evidence</h5><p>Below absolute visual similarity floor. Explains why no label was forced.</p></div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_shortcut_gap_svg(trained_metrics: dict) -> str:
    """Custom dumbbell SVG showing real Test Accuracy vs Best Trivial Shortcut Baseline."""
    doms = trained_metrics.get("domains", {})
    items = [d for d in ("animals", "fruits", "crops", "roads") if d in doms]
    if not items:
        return ""
    w, h = 640, 195
    lx, rx = 100, 560
    span = rx - lx
    grid = "".join(
        f'<line x1="{lx + p * span:.1f}" y1="22" x2="{lx + p * span:.1f}" y2="{h - 28}" stroke="rgba(244,242,236,0.08)" stroke-dasharray="2 4"/>'
        f'<text x="{lx + p * span:.1f}" y="{h - 10}" fill="#9A9D96" font-size="9" font-family="monospace" text-anchor="middle">{int(p * 100)}%</text>'
        for p in (0.0, 0.25, 0.5, 0.75, 1.0)
    )
    rows = []
    for i, d in enumerate(items):
        y = 46 + i * 34
        dm = doms[d]
        acc = float(dm["test_accuracy"])
        sb = dm.get("shortcut_baselines", {})
        short = max(float(sb.get("metadata_only", 0)), float(sb.get("image_size_only", 0)), float(sb.get("mean_rgb_only", 0)))
        gap_pts = (acc - short) * 100
        ax = lx + acc * span
        sx = lx + short * span
        rows.append(
            f'<text x="{lx - 12}" y="{y + 4}" fill="#F4F2EC" font-size="11.5" font-weight="600" text-anchor="end">{esc(d.title())}</text>'
            f'<line x1="{sx:.1f}" y1="{y}" x2="{ax:.1f}" y2="{y}" stroke="{"#D7F36A" if gap_pts >= 15 else "#F0B45B"}" stroke-width="2.5" stroke-opacity="0.75"/>'
            f'<circle cx="{sx:.1f}" cy="{y}" r="5.5" fill="#191B19" stroke="#9A9D96" stroke-width="2"/>'
            f'<circle cx="{ax:.1f}" cy="{y}" r="6" fill="{"#D7F36A" if gap_pts >= 15 else "#F0B45B"}"/>'
            f'<text x="{rx + 12}" y="{y + 4}" fill="{"#D7F36A" if gap_pts >= 15 else "#F0B45B"}" font-size="10.5" font-family="monospace">+{gap_pts:.1f} pts</text>'
        )
    return (
        '<div class="chart-box">'
        '<div class="chart-title"><span>Real Test Accuracy vs Best Shortcut Baseline</span><span>○ Shortcut · ● Winning Model</span></div>'
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;display:block;" role="img" aria-label="Accuracy vs shortcut dumbbell chart">{grid}{"".join(rows)}</svg>'
        "</div>"
    )


def render_models_page(
    manifest_summary: Optional[dict],
    trained_metrics: Optional[dict],
    comparison_metrics: Optional[dict],
    shortcut_metrics: Optional[dict],
    cnn_benchmark: Optional[dict],
    quality: Optional[dict],
) -> None:
    """Engineering specs, accuracy-vs-shortcut gap chart, threshold simulator & dataset audit (distinct from How It Works)."""
    det = probe_detector_availability()
    st.markdown(
        '<div class="page-head"><div>'
        '<div class="page-eyebrow">Empirical Lab · Weights &amp; Audits</div>'
        '<h1 class="page-title">Measured <em>signal</em> vs. shortcuts.</h1>'
        '<p class="page-sub">Quantitative inspection of active weights, real accuracy gaps above trivial baselines, confidence-gating trade-offs, and manifest provenance.</p>'
        "</div></div>",
        unsafe_allow_html=True,
    )

    # Interactive Model Spec Sheet (distinct from How It Works pipeline flow!)
    specs = {
        "Specialist Probes (.npz)": (
            "1.98 MB total", "512 / 1024 / 1536-d", "Offline · Active", "4 domains · 19 classes",
            "Temperature-scaled linear and 1-layer GELU MLP heads trained on leak-free splits. Fastest inference; strictly limited to the 19 classes in models/classifiers/*.npz.",
        ),
        "OpenCLIP ViT-B-32 / L-14": (
            "~350 MB – 1.7 GB", "512-d / 768-d", "Cached locally", "267 YAML concepts",
            "Dual-encoder vision-language models scoring taxonomy prompts with multi-template ensembling. Fast on Apple MPS and CPU; paired with cosine-similarity gating.",
        ),
        "SigLIP / SigLIP 2": (
            "~400 MB – 3.5 GB", "768-d / 1152-d", "HF Hub on demand", "267 concepts + custom",
            "Sigmoid loss vision-language models producing independent per-label presence scores rather than pure relative softmax. Best option for open-world accuracy when online.",
        ),
        "ConvNeXt / EfficientNetV2": (
            "~85 – 355 MB", "384×384 crop", "Cached (ConvNeXt-B)", "ImageNet-1K + Grad-CAM++",
            "Convolutional backbones generating spatial activation maps and fused Animal/Road embeddings. Grad-CAM++ runs only on demand when enabled.",
        ),
        "Local Object Detector": (
            "Requires .pt file", "Bounding boxes", f"{'Ready · ' + det.backend if det.available else 'Unavailable offline'}", "Multi-object crop",
            "Optional ultralytics YOLO hook under models/detectors/. Intentionally disabled when no local checkpoint exists so bounding boxes are never fabricated.",
        ),
    }
    st.markdown('<div class="section-bar"><h4>Active Stack Spec Sheet</h4><span>Click a component to inspect real footprint &amp; availability</span></div>', unsafe_allow_html=True)
    sp_key = st.radio("Component", list(specs.keys()), horizontal=True, key="models_spec_pick", label_visibility="collapsed")
    sz, dim, avail, scope, desc = specs[sp_key]
    st.markdown(
        '<div class="spec-grid">'
        f'<div class="spec-cell"><div class="stat-k">Footprint</div><div class="stat-v" style="font-size:1.05rem;">{esc(sz)}</div></div>'
        f'<div class="spec-cell"><div class="stat-k">Feature Space</div><div class="stat-v" style="font-size:1.05rem;">{esc(dim)}</div></div>'
        f'<div class="spec-cell"><div class="stat-k">Status</div><div class="stat-v lime" style="font-size:1.02rem;">{esc(avail)}</div></div>'
        f'<div class="spec-cell"><div class="stat-k">Coverage</div><div class="stat-v" style="font-size:1.02rem;">{esc(scope)}</div></div>'
        "</div>"
        f'<p style="margin:0 0 1.2rem 0;color:#C9CBC3;font-size:0.88rem;line-height:1.52;">{esc(desc)}</p>',
        unsafe_allow_html=True,
    )

    if trained_metrics:
        st.markdown(render_shortcut_gap_svg(trained_metrics), unsafe_allow_html=True)

    domains_data = (trained_metrics or {}).get("domains", {})
    if domains_data:
        st.markdown('<div class="section-bar"><h4>Confidence Gate Simulator</h4><span>Tune abstention threshold to trade coverage for accuracy</span></div>', unsafe_allow_html=True)
        pk = st.radio("Domain", ["animals", "fruits", "crops", "roads"], format_func=lambda k: k.title(), horizontal=True, key="m_sim_dom", label_visibility="collapsed")
        dm = domains_data[pk]
        curve = [p for p in dm.get("risk_coverage", []) if int(p.get("count", 0)) > 0]
        if curve:
            sl, sr = st.columns([1.15, 0.95], gap="large")
            with sl:
                thr = st.slider("Abstain below confidence", 0.0, 0.95, 0.60, 0.05, key=f"m_thr_{pk}")
                pt = min(curve, key=lambda p: abs(float(p["threshold"]) - thr))
                st.markdown(render_threshold_sim_svg(dm.get("risk_coverage", []), pt, f"Risk-Coverage · {pk.title()}"), unsafe_allow_html=True)
            with sr:
                n_tot = int(dm.get("n_test", pt["count"]))
                n_kept = int(pt["count"])
                st.markdown(
                    '<div class="stat-strip cols-3">'
                    f'<div class="stat-cell"><div class="stat-k">Coverage</div><div class="stat-v">{float(pt["coverage"]) * 100:.1f}%</div><div class="stat-sub">{n_kept}/{n_tot}</div></div>'
                    f'<div class="stat-cell"><div class="stat-k">Accuracy</div><div class="stat-v lime">{(1 - float(pt["error_rate"])) * 100:.1f}%</div><div class="stat-sub">Kept</div></div>'
                    f'<div class="stat-cell"><div class="stat-k">Deferred</div><div class="stat-v">{max(0, n_tot - n_kept)}</div><div class="stat-sub">Review</div></div>'
                    "</div>",
                    unsafe_allow_html=True,
                )
                st.caption(f"At threshold `{float(pt['threshold']):.2f}`, `{pk}` answers `{n_kept}` of `{n_tot}` held-out test images and defers `{max(0, n_tot - n_kept)}` low-confidence cases.")

    with st.expander("Technical benchmark tables — 5-model comparison, 5-CNN transfer, LOCO & confusion matrices"):
        if trained_metrics:
            r = trained_metrics.get("router", {})
            rows_h = "".join(
                f"<tr><td><strong>{esc(d.title())}</strong></td><td><code>{esc(s.get('winner', s.get('model_kind', 'probe')))}</code></td>"
                f"<td class='num'>{s['test_accuracy'] * 100:.1f}% ({s['test_accuracy_ci95'][0] * 100:.1f}–{s['test_accuracy_ci95'][1] * 100:.1f}%)</td>"
                f"<td class='num'>{s['test_macro_f1'] * 100:.1f}%</td><td class='num'>{s['ece_raw']:.4f} → {s['ece_calibrated']:.4f}</td></tr>"
                for d, s in trained_metrics["domains"].items()
            )
            tot_s = f"{manifest_summary['total_images']:,}" if manifest_summary else "—"
            st.markdown(f'<div class="tbl-wrap"><div class="tbl-title">Winning Probes ({tot_s} imgs · Router {r.get("test_accuracy", 0)*100:.1f}%)</div><table class="fl-table"><thead><tr><th>Domain</th><th>Winner</th><th class="num">Test Acc (95% CI)</th><th class="num">Macro F1</th><th class="num">ECE</th></tr></thead><tbody>{rows_h}</tbody></table></div>', unsafe_allow_html=True)

        if comparison_metrics:
            pd_dom = st.selectbox("Inspect domain detail", list(comparison_metrics["domains"].keys()), key="tech_dom")
            wk = trained_metrics["domains"][pd_dom].get("winner") if trained_metrics else None
            c_rows = "".join(
                f"<tr class='{'win' if mn == wk else ''}'><td><code>{esc(mn)}</code>{' ★' if mn == wk else ''}</td>"
                f"<td class='num'>{mv['test_accuracy'] * 100:.1f}%</td><td class='num'>{mv['val_macro_f1'] * 100:.1f}%</td>"
                f"<td class='num'>{mv['test_macro_f1'] * 100:.1f}%</td><td class='num'>{mv['ece_calibrated']:.4f}</td></tr>"
                for mn, mv in comparison_metrics["domains"][pd_dom].items()
            )
            st.markdown(f'<div class="tbl-wrap"><div class="tbl-title">CLIP / ConvNeXt / Fusion · {esc(pd_dom)}</div><table class="fl-table"><thead><tr><th>Candidate</th><th class="num">Test Acc</th><th class="num">Val F1</th><th class="num">Test F1</th><th class="num">ECE</th></tr></thead><tbody>{c_rows}</tbody></table></div>', unsafe_allow_html=True)
            if cnn_benchmark and pd_dom in cnn_benchmark.get("domains", {}):
                b_rows = "".join(
                    f"<tr><td>{esc(bv['label'])}</td><td class='num'>{bv['test_accuracy'] * 100:.1f}%</td><td class='num'>{bv['test_macro_f1'] * 100:.1f}%</td><td class='num'>{bv['ece_calibrated']:.4f}</td><td class='num'>{bv['device_latency_ms']:.1f} / {bv['cpu_latency_ms']:.1f} ms</td></tr>"
                    for bv in cnn_benchmark["domains"][pd_dom].values()
                )
                st.markdown(f'<div class="tbl-wrap"><div class="tbl-title">5-CNN Frozen Transfer Benchmark · {esc(pd_dom)}</div><table class="fl-table"><thead><tr><th>Backbone</th><th class="num">Test Acc</th><th class="num">Macro F1</th><th class="num">ECE</th><th class="num">MPS / CPU</th></tr></thead><tbody>{b_rows}</tbody></table></div>', unsafe_allow_html=True)
            if trained_metrics and pd_dom in trained_metrics["domains"]:
                dm = trained_metrics["domains"][pd_dom]
                st.markdown(render_reliability_svg(dm.get("reliability_bins", []), f"Reliability · {pd_dom}"), unsafe_allow_html=True)
                classes = dm.get("classes", [])
                cm = dm.get("confusion_matrix", [])
                if classes and cm:
                    rm = max(1, max(max(row) for row in cm))
                    hdr = "".join(f"<th class='cm-cell'>{esc(c.replace('_', ' '))}</th>" for c in classes)
                    body = "".join(f"<tr><th>{esc(classes[ri].replace('_', ' '))}</th>" + "".join(f"<td class='cm-cell' style='background:rgba(215,243,106,{0.06 + 0.36 * (v / rm):.2f});'>{v}</td>" for v in row) + "</tr>" for ri, row in enumerate(cm))
                    st.markdown(f'<div class="tbl-wrap"><div class="tbl-title">Confusion Matrix · {esc(pd_dom)}</div><table class="fl-table"><thead><tr><th>Actual \\ Pred</th>{hdr}</tr></thead><tbody>{body}</tbody></table></div>', unsafe_allow_html=True)
        if trained_metrics:
            loco = trained_metrics["domains"].get("roads", {}).get("leave_one_country_out")
            if loco:
                lr = "".join(f"<tr><td>{esc(c)}</td><td class='num'>{v['accuracy'] * 100:.1f}%</td><td class='num'>{v['n_test']}</td></tr>" for c, v in loco.items())
                st.markdown(f'<div class="tbl-wrap"><div class="tbl-title">Roads Leave-One-Country-Out</div><table class="fl-table"><thead><tr><th>Held-out Country</th><th class="num">Accuracy</th><th class="num">n</th></tr></thead><tbody>{lr}</tbody></table></div>', unsafe_allow_html=True)
        st.caption("Legacy Colab `models/final_models/*.keras` (89 MB MobileNetV2, Keras 3.15) are preserved but require TensorFlow/Keras 3.15 to execute.")

    # Verifiable Dataset Intelligence inside Models page
    st.markdown('<div class="section-bar"><h4>Dataset Intelligence</h4><span>10,499 manifest rows · 38 verifiable PlantVillage sub-labels</span></div>', unsafe_allow_html=True)
    records = cached_manifest_records()
    summary = summarize_dataset(records, quality)
    st.markdown(
        '<div class="stat-strip cols-5">'
        f'<div class="stat-cell"><div class="stat-k">Manifest</div><div class="stat-v">{summary["total_images"]:,}</div></div>'
        f'<div class="stat-cell"><div class="stat-k">Classes</div><div class="stat-v">{summary["verified_classes"]}</div></div>'
        f'<div class="stat-cell"><div class="stat-k">PV Sub-Labels</div><div class="stat-v lime">{summary["plantvillage_sublabel_count"]}</div></div>'
        f'<div class="stat-cell"><div class="stat-k">Corrupt</div><div class="stat-v">{summary["corrupted_or_missing"]}</div></div>'
        f'<div class="stat-cell"><div class="stat-k">Near-Dup Leaks</div><div class="stat-v">{(quality or {}).get("totals", {}).get("near_dup_cross_split", 0)}</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    if summary["plantvillage_missing_from_train"]:
        st.markdown(
            f'<div class="alert-slab"><strong>Split gaps verified:</strong> {len(summary["plantvillage_missing_from_train"])} PlantVillage sub-labels absent from <code>train</code> '
            f'(e.g. {esc(", ".join(summary["plantvillage_missing_from_train"][:3]))}). '
            f'Roads absent from <code>test</code>: {esc(", ".join(summary["roads_missing_from_test"]))}.</div>',
            unsafe_allow_html=True,
        )
    # Feature 07 — Model Blind-Spot Insights (real evaluation & stored log data only)
    st.markdown('<div class="section-bar"><h4>Model Blind-Spot Insights</h4><span>Real confusion errors, underrepresented classes &amp; live logged disagreements</span></div>', unsafe_allow_html=True)
    bs = compute_blind_spot_insights(trained_metrics, summary)
    bc1, bc2 = st.columns([1.15, 0.95], gap="medium")
    with bc1:
        if bs["top_confusions"]:
            cf_rows = "".join(
                f"<tr><td>{esc(c['domain'].title())}</td><td>{esc(c['actual'])}</td><td>{esc(c['predicted'])}</td>"
                f"<td class='num'>{c['count']} ({c['rate_pct']:.1f}%)</td></tr>"
                for c in bs["top_confusions"][:8]
            )
            st.markdown(f'<div class="tbl-wrap"><div class="tbl-title">Most Confused Class Pairs (Held-out Test)</div><table class="fl-table"><thead><tr><th>Domain</th><th>Actual</th><th>Predicted</th><th class="num">Errors</th></tr></thead><tbody>{cf_rows}</tbody></table></div>', unsafe_allow_html=True)
        else:
            st.info("No confusion-matrix error data available.")
    with bc2:
        if bs["underrepresented_classes"]:
            ur_rows = "".join(f"<tr><td>{esc(u['domain'].title())}</td><td>{esc(str(u['label']).replace('_', ' '))}</td><td class='num'>{u['count']}</td></tr>" for u in bs["underrepresented_classes"])
            st.markdown(f'<div class="tbl-wrap"><div class="tbl-title">Smallest Classes in Manifest</div><table class="fl-table"><thead><tr><th>Domain</th><th>Class</th><th class="num">Count</th></tr></thead><tbody>{ur_rows}</tbody></table></div>', unsafe_allow_html=True)
        ls = bs["logged_stats"]
        if ls.get("available"):
            corr_txt = ", ".join(f"{k} (×{v})" for k, v in ls["top_corrections"]) or "none yet"
            st.caption(f"Live SQLite runs: `{ls['total_runs']}` · Disagreements: `{ls['disagreement_count']}` · OOD: `{ls['ood_count']}` · Uncertain: `{ls['uncertain_count']}` · Top corrections: {corr_txt}")
        else:
            st.caption(str(ls.get("message", "")))

    with st.expander("Filter manifest, 38 PlantVillage sub-labels, licences & sample gallery"):
        dmap = domain_label_map(records)
        fc1, fc2, fc3, fc4 = st.columns(4, gap="small")
        fd = fc1.selectbox("Domain", ["all"] + sorted(dmap.keys()), key="md_fd")
        fl = fc2.selectbox("Class", ["all"] + (dmap[fd] if fd != "all" else sorted({x for v in dmap.values() for x in v})), key="md_fl")
        fs = fc3.selectbox("Split", ["all", "train", "validation", "test"], key="md_fs")
        flic = fc4.selectbox("Licence", ["all", "verified", "unverified"], key="md_flic")
        rows = filter_records(records, domain=fd, label=fl, split=fs, licence_mode=flic, limit=30)
        if rows:
            rh = "".join(f"<tr><td>{esc(r.domain)}</td><td>{esc(r.label)}</td><td>{esc(r.sub_label or r.species_or_source)}</td><td><code>{esc(r.split)}</code></td><td class='num'>{r.width}×{r.height}</td></tr>" for r in rows[:20])
            st.markdown(f'<div class="tbl-wrap"><table class="fl-table"><thead><tr><th>Domain</th><th>Class</th><th>Sub-label / Source</th><th>Split</th><th class="num">Size</th></tr></thead><tbody>{rh}</tbody></table></div>', unsafe_allow_html=True)
        c1, c2 = st.columns([1.2, 0.8], gap="medium")
        with c1:
            pvh = "".join(f"<tr><td>{esc(i['sub_label'])}</td><td class='num'>{i['count']}</td><td>{'In train' if i['in_train'] else 'Missing in train'}</td></tr>" for i in summary["plantvillage_sublabels"])
            st.markdown(f'<div class="tbl-wrap" style="max-height:320px;overflow-y:auto;"><div class="tbl-title">38 PlantVillage Sub-Labels</div><table class="fl-table"><thead><tr><th>Species · Condition</th><th class="num">Count</th><th>Split</th></tr></thead><tbody>{pvh}</tbody></table></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(render_bar_svg(summary["roads_sources"], "Roads Sources"), unsafe_allow_html=True)
            st.caption(f"Fruits: {summary['fruits_100x100']:,} at 100×100 · {summary['fruits_non_100x100']:,} unverified non-100×100.")
        gd = st.selectbox("Gallery domain", sorted(dmap.keys()), key="md_gd")
        gl = st.selectbox("Gallery class", dmap[gd], key="md_gl")
        gpaths = get_class_gallery_paths(records, gd, gl, max_items=5, project_root=PROJECT_ROOT)
        st.markdown('<div class="nn-grid">' + "".join(f'<div class="nn-card"><img src="{thumb_data_uri(str(p), (320, 240))}" alt="{esc(gl)}" /><div class="nn-body"><div class="nn-lbl">{esc(gl.replace("_", " "))}</div><div class="nn-src">{esc(p.name[:24])}</div></div></div>' for p in gpaths) + "</div>", unsafe_allow_html=True)
        if CONTACT_SHEET_IMG.exists():
            st.image(str(CONTACT_SHEET_IMG), caption="Generated by scripts/audit_dataset.py", width="stretch")


def render_about_page(trained_metrics: Optional[dict], shortcut_metrics: Optional[dict]) -> None:
    st.markdown(
        '<div class="page-head"><div>'
        '<div class="page-eyebrow">About · Tracker · Assistant</div>'
        '<h1 class="page-title">Designed for <em>honest observation</em>.</h1>'
        '<p class="page-sub">FieldLens pairs calibrated specialist models with open-world visual understanding — preserving consent, transparency, and real evidence.</p>'
        "</div></div>",
        unsafe_allow_html=True,
    )
    mode = st.radio("Section", ["Tracker & Active Learning", "Batch Scoring", "Evidence Assistant", "About FieldLens"], horizontal=True, key="about_mode", label_visibility="collapsed")

    if mode == "About FieldLens":
        st.markdown(
            '<div class="pipeline-row"><div class="pipeline-num">A</div><h4>Philosophy</h4><p>Most image classifiers force unfamiliar photographs into a small label list. FieldLens separates calibrated specialist prediction from hierarchical open-vocabulary comparison and explicitly marks uncertainty.</p></div>'
            '<div class="pipeline-row"><div class="pipeline-num">B</div><h4>Honest Limits</h4><p>Multi-object bounding boxes are unavailable offline without local detector weights. Crops and Roads sit near shortcut baselines and are never clinical, engineering, or agronomic diagnoses. Grad-CAM visualizes activation — not causal reasoning.</p></div>'
            '<div class="pipeline-row"><div class="pipeline-num">C</div><h4>Privacy &amp; Consent</h4><p>Uploaded photos are only stored in local SQLite (`data/history.sqlite3`) when you click Save, submit a correction, or enable consent auto-saving. Human corrections are never auto-ingested into model training.</p></div>',
            unsafe_allow_html=True,
        )
        return

    if mode == "Evidence Assistant":
        active_res: Optional[ClassificationResult] = st.session_state.get("active_result")
        qp_cols = st.columns(3, gap="small")
        chosen_q: Optional[str] = None
        for idx, q in enumerate(get_quick_prompts()):
            if qp_cols[idx % 3].button(q, key=f"aq_{idx}", width="stretch"):
                chosen_q = q
        for msg in st.session_state.setdefault("chat_history", []):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("badge"):
                    st.caption(msg["badge"])
        typed = st.chat_input("Ask about predictions, lineage, disagreements, Grad-CAM++, or shortcuts…")
        prompt = typed or chosen_q
        if prompt:
            st.session_state["chat_history"].append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            ans, badge = answer_question(prompt, active_res, trained_metrics, shortcut_metrics)
            st.session_state["chat_history"].append({"role": "assistant", "content": ans, "badge": badge})
            with st.chat_message("assistant"):
                st.markdown(ans)
                st.caption(badge)
        return

    if mode == "Batch Scoring":
        device = get_best_device()
        files = st.file_uploader("Upload multiple images", type=["jpg", "jpeg", "png", "webp", "bmp"], accept_multiple_files=True, key="batch_up")
        if files and st.button("Run batch scoring", type="primary"):
            b_id, b_sz = ("mobilenetv3_large_100.ra_in1k", 224) if device == "cpu" else ("convnext_base.fb_in22k_ft_in1k_384", 384)
            tb = cached_timm(b_id, device)
            cb = cached_openclip("ViT-B-32", "laion2b_s34b_b79k", device)
            probes = cached_probes()
            tax = cached_taxonomy()
            out = []
            prog = st.progress(0.0)
            for i, uf in enumerate(files):
                raw = uf.getvalue()
                sha = hashlib.sha256(raw).hexdigest()
                val = validate_image_bytes(raw, uf.name)
                if not val.ok or val.image is None:
                    out.append({"file": uf.name, "sha256": sha, "label": val.error_message or "Invalid", "outcome": "unsupported", "pct": 0.0, "source": "error", "ms": 0.0})
                else:
                    r, _, _ = classify_image(val.image, tb, cb, b_id, b_sz, "All Domains (Auto)", [], device, enable_gradcam=False, trained_probes=probes, image_sha256=sha, taxonomy=tax)
                    out.append({"file": uf.name, "sha256": sha, "label": r.primary_label, "outcome": r.outcome_code, "pct": round(r.primary_confidence * 100, 1), "source": r.primary_source, "ms": r.latency.total_ms})
                prog.progress((i + 1) / len(files))
            st.session_state["last_batch_rows"] = out
        brows = st.session_state.get("last_batch_rows")
        if brows:
            bh = "".join(f"<tr><td>{esc(r['file'])}</td><td><strong>{esc(r['label'])}</strong></td><td><code>{esc(r['outcome'])}</code></td><td class='num'>{r['pct']:.1f}%</td><td class='num'>{r['ms']:.0f} ms</td></tr>" for r in brows)
            st.markdown(f'<div class="tbl-wrap"><table class="fl-table"><thead><tr><th>File</th><th>Verdict</th><th>Outcome</th><th class="num">Score</th><th class="num">Latency</th></tr></thead><tbody>{bh}</tbody></table></div>', unsafe_allow_html=True)
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=list(brows[0].keys()))
            w.writeheader()
            w.writerows(brows)
            d1, d2 = st.columns(2, gap="small")
            d1.download_button("Download CSV", buf.getvalue(), "fieldlens_batch.csv", "text/csv", width="stretch")
            d2.download_button("Download JSON", json.dumps(brows, indent=2), "fieldlens_batch.json", "application/json", width="stretch")
        return

    # Consent-gated Tracker & Active Learning Review Queue
    summary = get_tracking_summary()
    agr = f"{summary['agreement_rate'] * 100:.1f}%" if summary["agreement_rate"] is not None else "—"
    st.markdown(
        '<div class="stat-strip cols-5">'
        f'<div class="stat-cell"><div class="stat-k">Tracked</div><div class="stat-v">{summary["total_logged"]}</div></div>'
        f'<div class="stat-cell"><div class="stat-k">Reviewed</div><div class="stat-v">{summary["reviewed_count"]}</div></div>'
        f'<div class="stat-cell"><div class="stat-k">Agreement</div><div class="stat-v lime">{agr}</div></div>'
        f'<div class="stat-cell"><div class="stat-k">OOD / Unc</div><div class="stat-v">{summary["ood_count"]}/{summary["uncertain_count"]}</div></div>'
        f'<div class="stat-cell"><div class="stat-k">Retrain Q</div><div class="stat-v">{summary["retrain_count"]}</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    if summary["total_logged"] == 0:
        st.info("No runs saved yet. Analyze an image in Studio and click **Save run (consent)** or **Suggest correction**.")
        return
    uq = get_uncertain_queue()
    if uq:
        st.markdown(f'<div class="alert-slab"><strong>Review queue:</strong> {len(uq)} unreviewed uncertain or OOD run(s) waiting for human verification.</div>', unsafe_allow_html=True)
    hist_rows = list_predictions(limit=100)
    hh = "".join(f"<tr><td>#{r['id']}</td><td>{esc(r['filename'])}</td><td>{esc(r['primary_label'])} ({r['primary_confidence'] * 100:.1f}%)</td><td>{esc(r['human_label'] or '—')}</td><td><code>{esc(r['feedback_status'])}</code></td></tr>" for r in hist_rows)
    st.markdown(f'<div class="tbl-wrap"><table class="fl-table"><thead><tr><th>ID</th><th>File</th><th>Verdict</th><th>Human Label</th><th>Status</th></tr></thead><tbody>{hh}</tbody></table></div>', unsafe_allow_html=True)
    exp = export_approved_retraining_bundle()
    e1, e2 = st.columns(2, gap="small")
    e1.download_button("Export history CSV", export_history_csv(hist_rows), "fieldlens_tracker.csv", "text/csv", width="stretch")
    e2.download_button(f"Export approved ({exp['approved_count']})", exp["json_text"], "fieldlens_approved_retrain.json", "application/json", width="stretch")

    rid = st.selectbox("Update record ID", [int(r["id"]) for r in hist_rows])
    sel = next(r for r in hist_rows if int(r["id"]) == rid)
    statuses = ["unreviewed", "accepted", "corrected", "rejected", "retrain_candidate"]
    c1, c2, c3 = st.columns(3, gap="small")
    ns = c1.selectbox("Status", statuses, index=statuses.index(str(sel["feedback_status"])))
    nl = c2.text_input("Human label", value=str(sel["human_label"] or ""))
    nn = c3.text_input("Notes", value=str(sel["notes"] or ""))
    b1, b2 = st.columns(2, gap="small")
    if b1.button("Save review", width="stretch"):
        update_feedback(rid, feedback_status=ns, human_label=nl, notes=nn)
        st.rerun()
    if b2.button("Delete record", width="stretch"):
        delete_prediction(rid)
        st.rerun()


def main() -> None:
    st.session_state.setdefault("active_page", "home")
    st.session_state.setdefault("selected_sample", None)
    st.session_state.setdefault("active_result", None)
    st.session_state.setdefault("_last_hero_nonce", None)
    st.session_state.setdefault("_last_nav_nonce", None)

    tax = cached_taxonomy()
    trained_metrics = load_json(TRAINED_METRICS_JSON)
    manifest_summary = load_json(MANIFEST_SUMMARY_JSON)
    quality_report = load_json(QUALITY_REPORT_JSON)
    comparison_metrics = load_json(COMPARISON_JSON)
    shortcut_metrics = load_json(SHORTCUT_JSON)
    cnn_benchmark = load_json(CNN_BENCHMARK_JSON)

    page = str(st.session_state["active_page"])

    if page == "home":
        st.markdown(LANDING_OVERRIDE_CSS, unsafe_allow_html=True)
        payload = build_landing_payload(tax, trained_metrics)
        event = render_hero_experience(payload, key="fieldlens_hero")
        if event and event.get("nonce") != st.session_state["_last_hero_nonce"]:
            st.session_state["_last_hero_nonce"] = event.get("nonce")
            act = event.get("action")
            if act == "nav" and event.get("page"):
                st.session_state["active_page"] = str(event["page"])
                st.rerun()
            elif act == "explore":
                st.session_state["explore_domain_init"] = str(event.get("domain", "all"))
                st.session_state["explore_query_init"] = str(event.get("query", ""))
                st.session_state["active_page"] = "explore"
                st.rerun()
        return

    # Workspace pages: Mineral Obsidian design system + persistent liquid-glass nav pill
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    status_lbl = "ACTIVE" if st.session_state.get("active_result") is not None else "IDLE"
    nav_ev = render_nav_pill(active_page=page, status_label=status_lbl, key="fieldlens_nav")
    if nav_ev and nav_ev.get("nonce") != st.session_state["_last_nav_nonce"]:
        st.session_state["_last_nav_nonce"] = nav_ev.get("nonce")
        target = str(nav_ev.get("page", "studio"))
        if target != page:
            st.session_state["active_page"] = target
            st.rerun()

    if page == "studio":
        render_studio_page(tax, trained_metrics, shortcut_metrics)
    elif page == "explore":
        render_explore_page(tax, trained_metrics)
    elif page == "how":
        render_how_page(shortcut_metrics)
    elif page == "models":
        render_models_page(manifest_summary, trained_metrics, comparison_metrics, shortcut_metrics, cnn_benchmark, quality_report)
    else:
        render_about_page(trained_metrics, shortcut_metrics)


if __name__ == "__main__":
    main()
