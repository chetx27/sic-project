"""
Optional Streamlit fallback app for academic submission / local Keras demos.

Run with:
    streamlit run app.py

For the full high-end web app with in-browser Hugging Face models, Grad-CAM
inspector, Model Arena, and streaming AI Agents (no separate backend required),
run the Next.js app in `web/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st
from PIL import Image

from src.category_detection import CategoryDetector
from src.prediction import UnifiedImageClassifier

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models" / "classifiers"
REPORTS_DIR = PROJECT_ROOT / "models" / "reports"

st.set_page_config(
    page_title="Multi-Category Vision Studio",
    page_icon="🔬",
    layout="wide",
)

st.title("Multi-Category Image Classifier — Python / Keras Demo")
st.caption(
    "Zero-shot Hugging Face domain routing (SigLIP/CLIP) → specialized MobileNetV2 "
    "classifier → Grad-CAM explainability. For the full AI-agent web platform, see `web/`."
)

# Check which trained models exist (ignore 0-byte placeholders)
CATEGORIES = ["animals", "crops", "fruits", "roads"]
trained_status = {
    cat: (MODELS_DIR / f"{cat}.keras").exists()
    and (MODELS_DIR / f"{cat}.keras").stat().st_size > 0
    for cat in CATEGORIES
}

with st.sidebar:
    st.subheader("Model Status")
    for cat, ready in trained_status.items():
        st.write(f"{'✅' if ready else '⏳'} **{cat.title()}** — {'Ready' if ready else 'Train in Colab'}")

    st.divider()
    routing_mode = st.selectbox("Domain Router", ["Auto (HF SigLIP)", "Auto (HF CLIP)", "Manual Override"])
    manual_category = None
    if routing_mode == "Manual Override":
        manual_category = st.selectbox("Select Domain", CATEGORIES)
    min_conf = st.slider("Routing min confidence", 0.1, 0.9, 0.35, 0.05)
    show_gradcam = st.checkbox("Generate Grad-CAM overlay", value=True)

uploaded = st.file_uploader("Upload an image (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    img = Image.open(uploaded)
    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption="Uploaded Image", use_container_width=True)

    if st.button("Analyze Image", type="primary"):
        backend = "clip" if "CLIP" in routing_mode else "siglip"
        try:
            detector = CategoryDetector(backend=backend, min_confidence=min_conf)
            classifier = UnifiedImageClassifier(models_dir=MODELS_DIR, detector=detector)
            with st.spinner("Running routing, classification, and Grad-CAM..."):
                result = classifier.predict(
                    img,
                    category_override=manual_category,
                    include_gradcam=show_gradcam,
                )

            with col2:
                if result.gradcam_overlay_data_url:
                    st.image(
                        result.gradcam_overlay_data_url,
                        caption="Grad-CAM Attention Overlay",
                        use_container_width=True,
                    )

            if not result.is_supported:
                st.warning(result.rejection_reason or "Unsupported or ambiguous image.")
            else:
                st.success(
                    f"Domain: **{result.category.title()}** ({result.domain_confidence:.1%}) "
                    f"→ Prediction: **{result.predicted_class}** ({result.confidence:.1%}) "
                    f"· `{result.latency_ms:.0f} ms`"
                )
                st.bar_chart({item["label"]: item["probability"] for item in result.top_k})

            with st.expander("Raw JSON Output"):
                st.json(result.to_dict())
        except Exception as exc:
            st.error(str(exc))
            st.info(
                "Tip: Run `notebooks/model_training.ipynb` in Google Colab to generate "
                "trained `.keras` and `_labels.json` files, then copy them into `models/classifiers/`."
            )

bundle_path = REPORTS_DIR / "web_metrics_bundle.json"
if bundle_path.exists():
    st.divider()
    st.subheader("Evaluation Summary")
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    st.json({k: v["metrics"]["accuracy"] for k, v in bundle.get("categories", {}).items() if v.get("metrics")})
