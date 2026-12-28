"""Aperture Vision — Pure-Python Streamlit Studio (Balanced UI, Trained Models, Grad-CAM & Agent)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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


def render_studio_result(
    filename: str,
    result: ClassificationResult,
    overlay,
    cropped_rgb,
    trained_metrics: Optional[dict],
    shortcut_metrics: Optional[dict],
    llm_provider: str,
    api_key: str,
) -> None:
    col_stage, col_deck = st.columns([1.18, 1.0], gap="large")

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
                f" · Grad-CAM peak **{cs['peak_quadrant']}** (`x={cs['peak_x_pct']:.0f}%, y={cs['peak_y_pct']:.0f}%`), "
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

    with col_deck:
        # Verdict hero card + matched reference photo cleanly integrated
        badge = (
            '<div class="pill-warn">⚠ Uncertain (&lt; 60% confidence)</div>'
            if result.is_uncertain
            else '<div class="pill-ok">✓ High-confidence match</div>'
        )
        ood_pill = (
            f' <div class="pill-warn">OOD dist {result.trained_ood_distance:.3f}</div>'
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
                r2.caption(f"Matched reference photo (`{result.reference_image_path}`).")

        # Clean single-card model switcher (Trained Model | OpenCLIP | ImageNet-1K)
        tabs = ["OpenCLIP Zero-Shot", "ImageNet-1K"]
        if result.trained_top5:
            tabs.insert(0, "Trained Model")
        chosen = st.radio(
            f"Model panel {filename}",
            tabs,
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

        # Inline Evidence Assistant bar (visible, calm, instant response)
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
            f'<div class="kpi"><div class="kpi-k">Router Acc</div><div class="kpi-v">{r.get("test_accuracy", 0)*100:.1f}%</div></div>'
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

        shared = d.get("crops", {}).get("shared_species_eval")
        if shared and shared.get("accuracy") is not None:
            st.caption(
                f"Crops shared-species control ({', '.join(shared['shared_species'])}): "
                f"accuracy **{shared['accuracy']*100:.1f}%**, macro F1 **{shared['macro_f1']*100:.1f}%**."
            )

        loco = d.get("roads", {}).get("leave_one_country_out")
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

    if comparison_metrics:
        st.markdown("#### 5-Model Architecture Benchmark")
        pick_dom = st.selectbox("Inspect domain benchmark", list(comparison_metrics["domains"].keys()), index=0)
        winner_key = trained_metrics["domains"][pick_dom].get("winner") if trained_metrics else None
        c_rows = []
        for mname, mv in comparison_metrics["domains"][pick_dom].items():
            cls = " class='winner-row'" if mname == winner_key else ""
            c_rows.append(
                f"<tr{cls}><td><code>{mname}</code>{' ★' if mname == winner_key else ''}</td>"
                f"<td class='num'>{mv['val_macro_f1']*100:.1f}%</td>"
                f"<td class='num'>{mv['test_accuracy']*100:.1f}%</td>"
                f"<td class='num'>{mv['test_macro_f1']*100:.1f}%</td>"
                f"<td class='num'>{mv['ece_calibrated']:.4f}</td>"
                f"<td class='num'>{mv.get('brier', 0):.4f}</td></tr>"
            )
        st.markdown(
            f'<div class="card" style="overflow-x:auto;"><table class="ap-table">'
            f"<thead><tr><th>Candidate Model</th><th class='num'>Val F1</th><th class='num'>Test Acc</th>"
            f"<th class='num'>Test F1</th><th class='num'>ECE (Cal)</th><th class='num'>Brier</th></tr></thead>"
            f"<tbody>{''.join(c_rows)}</tbody></table></div>",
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

    if "selected_sample" not in st.session_state:
        st.session_state["selected_sample"] = ("Mango", str(SAMPLES_DIR / "mango.jpg"))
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
        st.caption("Roads & crops outputs are automated estimates, not professional inspections.")

    probe_count = len(list((PROJECT_ROOT / "models" / "classifiers").glob("*.npz")))
    st.markdown(
        f'<div class="studio-hero">'
        f'<div class="brand-row">'
        f'<div class="brand-mark">A</div>'
        f'<div><h1 class="studio-title">Aperture Vision</h1>'
        f'<p class="studio-sub">PyTorch ConvNeXt · OpenCLIP · Grad-CAM · Calibrated Domain Models · Evidence Assistant</p></div>'
        f"</div>"
        f'<div class="chip-row">'
        f'<span class="chip chip-live">⚡ {dev_text}</span>'
        f'<span class="chip">{probe_count} trained models</span>'
        f'<span class="chip">{llm_provider.split()[0]} assistant</span>'
        f"</div></div>",
        unsafe_allow_html=True,
    )

    tab_studio, tab_agent, tab_audit, tab_batch = st.tabs(
        ["Studio", "Evidence Assistant", "Model Audit", "Batch"]
    )

    with tab_studio:
        up_col, cam_col = st.columns([1.5, 0.5], vertical_alignment="center")
        with up_col:
            uploaded = st.file_uploader(
                "Drop image (JPEG, PNG, WEBP, BMP)",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
                label_visibility="collapsed",
            )
        with cam_col:
            use_cam = st.toggle("Webcam capture", value=False)
            cam_photo = st.camera_input("Camera", label_visibility="collapsed") if use_cam else None

        s_cols = st.columns(len(SAMPLE_GALLERY))
        for i, (lbl, path) in enumerate(SAMPLE_GALLERY):
            if s_cols[i].button(lbl, key=f"qs_{lbl}", use_container_width=True):
                st.session_state["selected_sample"] = (lbl, str(path))
                st.session_state["last_inline"] = None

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

        if active_bytes is not None and active_name is not None:
            run_key = (
                active_name, len(active_bytes), backbone_id, clip_model_name,
                domain_mode, custom_raw, enable_gradcam, colormap_name, cam_alpha,
            )
            cached_run = st.session_state.get("cached_run")
            if cached_run and cached_run[0] == run_key:
                _, result, overlay, cropped = cached_run
            else:
                with st.spinner("Running PyTorch + OpenCLIP + Grad-CAM…"):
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
            f"Live LLM via **{llm_provider}**"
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
            "Upload multiple images",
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
                            "openclip": r.primary_label,
                            "openclip_pct": round(r.primary_confidence * 100, 1),
                            "trained": f"{r.trained_domain}/{r.trained_top5[0].label}" if r.trained_top5 else "-",
                            "trained_pct": r.trained_top5[0].percentage if r.trained_top5 else 0.0,
                            "latency_ms": r.latency.total_ms,
                        }
                    )
                except Exception as exc:
                    rows.append({"file": uf.name, "openclip": f"ERROR: {exc}", "openclip_pct": 0.0, "trained": "-", "trained_pct": 0.0, "latency_ms": 0.0})
                prog.progress((idx + 1) / len(batch_files))

            b_html = "".join(
                f"<tr><td>{r['file']}</td><td>{r['openclip']}</td><td class='num'>{r['openclip_pct']:.1f}%</td>"
                f"<td>{r['trained']}</td><td class='num'>{r['latency_ms']:.0f} ms</td></tr>"
                for r in rows
            )
            st.markdown(
                f'<div class="card" style="overflow-x:auto;"><table class="ap-table">'
                f"<thead><tr><th>File</th><th>OpenCLIP</th><th class='num'>Score</th>"
                f"<th>Trained Model</th><th class='num'>Latency</th></tr></thead>"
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
            st.info("Drop 2 or more images here to score them together and export CSV or JSON.")


if __name__ == "__main__":
    main()
