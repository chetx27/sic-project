"""Aperture Vision — 100% Pure Python + Streamlit Image Classifier.

Combines:
  - OpenCLIP (ViT-B-32, laion2b_s34b_b79k) zero-shot classification (handles mango,
    tropical fruits, roads, crops, animals, and custom user-entered labels).
  - timm ImageNet-22K/1K backbone (ConvNeXt-Base / ConvNeXt-Small / EfficientNetV2-S).
  - True Grad-CAM spatial attribution overlays via pytorch-grad-cam.
  - Exact per-stage latency timings, Shannon entropy, and JSON diagnostic export.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import List, Optional, Tuple

import streamlit as st
from PIL import Image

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
METRICS_JSON = PROJECT_ROOT / "data" / "shortcut_baselines.json"
TRAINED_METRICS_JSON = PROJECT_ROOT / "data" / "trained_model_metrics.json"

SAMPLE_GALLERY: List[Tuple[str, Path]] = [
    ("Mango", SAMPLES_DIR / "mango.jpg"),
    ("Apple", SAMPLES_DIR / "apple.jpg"),
    ("Pothole", SAMPLES_DIR / "pothole.jpg"),
    ("Diseased Crop", SAMPLES_DIR / "diseased_crop.jpg"),
    ("Dog", SAMPLES_DIR / "dog.jpg"),
]

st.set_page_config(
    page_title="Aperture Vision — PyTorch & Grad-CAM",
    layout="wide",
    initial_sidebar_state="expanded",
)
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


def render_bars(items, css_class: str) -> str:
    rows = []
    for pred in items:
        width = max(1.5, min(100.0, pred.percentage))
        rows.append(
            f"""
            <div class="score-row">
              <div class="score-head">
                <span>{pred.label}</span>
                <span class="score-pct">{pred.percentage:.1f}%</span>
              </div>
              <div class="progress-track">
                <div class="{css_class}" style="width: {width:.1f}%"></div>
              </div>
            </div>
            """
        )
    return "".join(rows)


def render_result(
    filename: str,
    result: ClassificationResult,
    overlay,
    cropped_rgb,
) -> None:
    st.markdown(f"### `{filename}`")
    col_left, col_right = st.columns([1.08, 1.0], gap="large")

    with col_left:
        if overlay is not None:
            view_mode = st.radio(
                f"View ({filename})",
                ["Side by Side", "Grad-CAM Overlay", "Cropped RGB"],
                horizontal=True,
                key=f"view_{filename}_{result.latency.total_ms}",
                label_visibility="collapsed",
            )
            if view_mode == "Side by Side":
                c1, c2 = st.columns(2)
                c1.image(cropped_rgb, caption="Preprocessed RGB input", use_container_width=True)
                c2.image(overlay, caption=f"Grad-CAM ({result.timm_top5[0].label})", use_container_width=True)
            elif view_mode == "Grad-CAM Overlay":
                st.image(overlay, caption=f"Grad-CAM targeting top timm class: {result.timm_top5[0].label}", use_container_width=True)
            else:
                st.image(cropped_rgb, caption="Preprocessed RGB input (EXIF-fixed, center-cropped)", use_container_width=True)
        else:
            st.image(cropped_rgb, caption="Preprocessed RGB input", use_container_width=True)
            if result.gradcam_error:
                st.warning(f"Grad-CAM unavailable for this run: {result.gradcam_error}")

        st.caption(
            f"Original: {result.image_width}×{result.image_height} px · Color mode: {result.input_mode} → RGB · "
            f"Backbone: `{result.backbone_id}` · Grad-CAM targets top ImageNet-1K class (`{result.timm_top5[0].label}`)."
        )

        # Latency Breakdown
        lat = result.latency
        st.markdown(
            f"""
            <div class="metric-grid">
              <div class="metric-box"><div class="metric-k">Preprocess</div><div class="metric-v">{lat.preprocess_ms:.0f} ms</div></div>
              <div class="metric-box"><div class="metric-k">timm pass</div><div class="metric-v">{lat.timm_forward_ms:.0f} ms</div></div>
              <div class="metric-box"><div class="metric-k">OpenCLIP</div><div class="metric-v">{lat.clip_forward_ms:.0f} ms</div></div>
              <div class="metric-box"><div class="metric-k">Grad-CAM</div><div class="metric-v">{lat.gradcam_ms:.0f} ms</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        # Primary OpenCLIP Verdict + Real Dataset Reference Preview
        status_html = (
            f'<div class="warn-banner">⚠ Low confidence / uncertain: {result.uncertainty_reason}</div>'
            if result.is_uncertain
            else '<div class="ok-banner">High-confidence match (≥ 60% among active candidate labels).</div>'
        )
        st.markdown(
            f"""
            <div class="glass-card">
              <div class="verdict-label">Top Zero-Shot Match · {result.domain_mode}</div>
              <div class="verdict-title">{result.primary_label.title()}</div>
              <div class="verdict-meta">
                {result.primary_confidence * 100:.1f}% · Entropy {result.clip_entropy_norm:.2f} · Total {result.latency.total_ms:.0f} ms
              </div>
              {status_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if result.reference_image_path:
            ref_file = PROJECT_ROOT / result.reference_image_path
            if ref_file.exists():
                r1, r2 = st.columns([0.36, 0.64], vertical_alignment="center")
                r1.image(str(ref_file), use_container_width=True)
                r2.caption(f"Real dataset reference photo matching `{result.primary_label}` (`{result.reference_image_path}`).")

        # Separate Honest Score Bars
        trained_html = ""
        if result.trained_top5 and result.trained_domain:
            ood_tag = (
                f' · <span style="color:#FCD34D;">OOD dist {result.trained_ood_distance:.3f} (outside 99th pct)</span>'
                if result.trained_is_ood
                else f" · OOD dist {result.trained_ood_distance:.3f}"
            )
            warn_note = (
                f'<div class="warn-banner">{result.trained_warning}</div>'
                if result.trained_warning
                else ""
            )
            trained_html = f"""
            <div class="glass-card">
              <div class="verdict-label">Trained Domain Probe — {result.trained_domain} (temperature-scaled{ood_tag})</div>
              {render_bars(result.trained_top5, "progress-fill-trained")}
              {warn_note}
            </div>
            """

        st.markdown(
            f"""
            {trained_html}
            <div class="glass-card">
              <div class="verdict-label">OpenCLIP Zero-Shot Top-5 ({result.clip_model_id})</div>
              {render_bars(result.clip_top5, "progress-fill-clip")}
            </div>
            <div class="glass-card">
              <div class="verdict-label">timm ImageNet-1K Top-5 (separate scale; excludes mango)</div>
              {render_bars(result.timm_top5, "progress-fill-timm")}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Raw JSON diagnostic report + export
    with st.expander(f"Diagnostic JSON report — {filename}"):
        payload = json.dumps(result.to_json_dict(), indent=2)
        st.code(payload, language="json")
        st.download_button(
            label="Download diagnostic JSON",
            data=payload,
            file_name=f"{Path(filename).stem}_aperture_report.json",
            mime="application/json",
            key=f"dl_{filename}_{result.latency.total_ms}",
        )


def load_shortcut_metrics() -> Optional[dict]:
    for path in (METRICS_JSON, SHORTCUT_JSON):
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def load_trained_metrics() -> Optional[dict]:
    if TRAINED_METRICS_JSON.exists():
        return json.loads(TRAINED_METRICS_JSON.read_text(encoding="utf-8"))
    return None


def main() -> None:
    device = get_best_device()
    dev_text = device_label(device)

    st.markdown(
        f"""
        <div class="ap-header">
          <div>
            <h1 class="ap-title">Aperture Vision</h1>
            <p class="ap-subtitle">
              Pure-Python image classification workbench powered by PyTorch ConvNeXt / EfficientNetV2,
              OpenCLIP zero-shot recognition, and real Grad-CAM attribution overlays.
            </p>
          </div>
          <div class="ap-badges">
            <span class="ap-badge ap-badge-accent">⚡ {dev_text}</span>
            <span class="ap-badge">PyTorch · timm · OpenCLIP</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Model & Inference")
        clip_label = st.selectbox("OpenCLIP Zero-Shot Model", list(OPENCLIP_CHOICES.keys()), index=0)
        clip_model_name, clip_pretrained = OPENCLIP_CHOICES[clip_label]
        backbone_label = st.selectbox("timm Backbone (Grad-CAM)", list(BACKBONE_CHOICES.keys()), index=0)
        backbone_id, input_size = BACKBONE_CHOICES[backbone_label]

        domain_mode = st.selectbox("Zero-shot label set", list(DOMAIN_LABELS.keys()), index=0)
        custom_raw = st.text_input(
            "Custom zero-shot labels (comma-separated)",
            placeholder="e.g., dragonfruit, avocado, kiwi",
        )
        custom_labels = [x.strip() for x in custom_raw.split(",") if x.strip()]

        st.markdown("### Explainability (Grad-CAM)")
        enable_gradcam = st.toggle("Generate Grad-CAM overlay", value=True)
        colormap_name = st.selectbox("Colormap", list(COLORMAPS.keys()), index=0)
        cam_alpha = st.slider("Overlay opacity", min_value=0.10, max_value=0.85, value=0.45, step=0.05)

        st.markdown("---")
        st.caption(
            "First run downloads pretrained weights once and caches them in memory with `@st.cache_resource`. "
            "Outputs for roads and crops are automated estimates, not professional inspections or diagnoses."
        )

    tab_inspect, tab_audit = st.tabs(["Classify & Grad-CAM", "Dataset Audit & Hosting"])

    with tab_inspect:
        # Input bar: Multi-file uploader + Webcam toggle + Sample gallery
        u1, u2 = st.columns([1.4, 0.6])
        with u1:
            uploaded_files = st.file_uploader(
                "Drop one or more images (JPEG, PNG, WEBP, BMP)",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
                accept_multiple_files=True,
            )
        with u2:
            use_cam = st.toggle("Use webcam capture", value=False)
            cam_photo = st.camera_input("Capture frame") if use_cam else None

        st.markdown("#### Quick sample gallery (1-click test)")
        s_cols = st.columns(len(SAMPLE_GALLERY))
        if "selected_sample" not in st.session_state:
            st.session_state["selected_sample"] = None
        for idx, (label, path) in enumerate(SAMPLE_GALLERY):
            with s_cols[idx]:
                if path.exists():
                    st.image(str(path), use_container_width=True)
                if st.button(f"Test {label}", key=f"sample_{label}", use_container_width=True):
                    st.session_state["selected_sample"] = (label, str(path))

        inputs: List[Tuple[str, Image.Image]] = []
        if uploaded_files:
            for uf in uploaded_files:
                try:
                    inputs.append((uf.name, Image.open(io.BytesIO(uf.getvalue()))))
                except Exception as exc:
                    st.error(f"Could not decode `{uf.name}`: {exc}")
        if cam_photo is not None:
            inputs.append(("webcam_capture.jpg", Image.open(io.BytesIO(cam_photo.getvalue()))))
        if not inputs and st.session_state.get("selected_sample"):
            s_lbl, s_path = st.session_state["selected_sample"]
            p = Path(s_path)
            if p.exists():
                inputs.append((f"{s_lbl.lower().replace(' ', '_')}{p.suffix}", Image.open(p)))

        if not inputs:
            st.info(
                "Upload an image, toggle the webcam, or click **Test Mango** above to run PyTorch ConvNeXt + OpenCLIP + Grad-CAM."
            )
        else:
            with st.spinner("Loading PyTorch models (cached after first run)…"):
                timm_bundle = cached_timm(backbone_id, device)
                clip_bundle = cached_openclip(clip_model_name, clip_pretrained, device)
                probes = cached_probes()

            for fname, img in inputs:
                with st.spinner(f"Analyzing `{fname}`…"):
                    result, overlay, cropped_rgb = classify_image(
                        image=img,
                        timm_bundle=timm_bundle,
                        clip_bundle=clip_bundle,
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
                render_result(fname, result, overlay, cropped_rgb)
                st.markdown("---")

    with tab_audit:
        trained_metrics = load_trained_metrics()
        if trained_metrics:
            st.markdown("### Trained Calibrated Linear Probes (Held-Out Test Split)")
            t_rows = []
            for dom, stats in trained_metrics["domains"].items():
                sb = stats.get("shortcut_baselines", {})
                best_sc = max(
                    sb.get("metadata_only", 0.0),
                    sb.get("image_size_only", 0.0),
                    sb.get("mean_rgb_only", 0.0),
                )
                ci = stats["test_accuracy_ci95"]
                t_rows.append(
                    f"<tr>"
                    f"<td><strong>{dom.title()}</strong></td>"
                    f"<td class='num'>{stats['test_accuracy']*100:.1f}% ({ci[0]*100:.1f}–{ci[1]*100:.1f}%)</td>"
                    f"<td class='num'>{stats['test_macro_f1']*100:.1f}%</td>"
                    f"<td class='num'>{stats['ece_raw']:.4f} → {stats['ece_calibrated']:.4f}</td>"
                    f"<td class='num'>{best_sc*100:.1f}%</td>"
                    f"</tr>"
                )
            st.markdown(
                f"""
                <div class="glass-card" style="overflow-x:auto;">
                  <table class="ap-table">
                    <thead>
                      <tr>
                        <th>Domain</th>
                        <th class="num">Test Accuracy (95% CI)</th>
                        <th class="num">Macro F1</th>
                        <th class="num">ECE (Raw → Calibrated)</th>
                        <th class="num">Best Shortcut</th>
                      </tr>
                    </thead>
                    <tbody>{"".join(t_rows)}</tbody>
                  </table>
                </div>
                """,
                unsafe_allow_html=True,
            )
            r_m = trained_metrics.get("router")
            if r_m:
                st.caption(
                    f"Router ({trained_metrics['backbone']}/{trained_metrics['pretrained']} on `{trained_metrics['device_used']}`): "
                    f"test accuracy `{r_m['test_accuracy']*100:.1f}%`, ECE `{r_m['ece_raw']:.4f} → {r_m['ece_calibrated']:.4f}`."
                )

            loco = trained_metrics["domains"].get("roads", {}).get("leave_one_country_out")
            if loco:
                st.markdown("#### Roads Leave-One-Country-Out (Generalization Check)")
                loco_rows = "".join(
                    f"<tr><td>{c}</td><td class='num'>{info['accuracy']*100:.1f}%</td><td class='num'>{info['n_test']}</td></tr>"
                    for c, info in loco.items()
                )
                st.markdown(
                    f"""
                    <div class="glass-card" style="overflow-x:auto;">
                      <table class="ap-table">
                        <thead><tr><th>Held-out Source</th><th class="num">Accuracy</th><th class="num">n</th></tr></thead>
                        <tbody>{loco_rows}</tbody>
                      </table>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("### Measured Dataset Shortcut Audit (`10,499` images)")
        metrics = load_shortcut_metrics()
        if metrics:
            rows_html = []
            for dom, stats in metrics["domains"].items():
                rows_html.append(
                    f"<tr>"
                    f"<td><strong>{dom.title()}</strong></td>"
                    f"<td class='num'>{stats['chance_accuracy']*100:.1f}%</td>"
                    f"<td class='num'>{stats['metadata_only']['accuracy']*100:.1f}%</td>"
                    f"<td class='num'>{stats['image_size_only']['accuracy']*100:.1f}%</td>"
                    f"<td class='num'>{stats['mean_rgb_only']['accuracy']*100:.1f}%</td>"
                    f"</tr>"
                )
            st.markdown(
                f"""
                <div class="glass-card" style="overflow-x:auto;">
                  <table class="ap-table">
                    <thead>
                      <tr>
                        <th>Domain</th>
                        <th class="num">Chance</th>
                        <th class="num">Metadata Only</th>
                        <th class="num">Image Size Only</th>
                        <th class="num">Mean RGB Only</th>
                      </tr>
                    </thead>
                    <tbody>{"".join(rows_html)}</tbody>
                  </table>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(
                f"Manifest SHA-256: `{metrics['manifest_sha256'][:16]}…` · Seed `{metrics['seed']}`. "
                "See `docs/DATA_CARD.md` for licence verification and known biases."
            )
        else:
            st.info("Run `.venv/bin/python scripts/shortcut_baselines.py` to generate shortcut baseline metrics.")

        st.markdown("### Free Hosting (Streamlit Community Cloud)")
        st.markdown(
            """
            1. Push this repo to GitHub (`chetx27/sic-project`, branch `main`).
            2. Open [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
            3. Click **New app**, pick repository `chetx27/sic-project`, branch `main`, main file path **`app.py`**.
            4. Click **Deploy** — Streamlit installs `requirements.txt` and runs live with zero Node/TypeScript build step.
            """
        )


if __name__ == "__main__":
    main()
