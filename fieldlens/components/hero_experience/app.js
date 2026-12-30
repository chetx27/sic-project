/**
 * FieldLens Hero Experience — Streamlit bidirectional bridge & scroll storytelling.
 */
(function () {
  "use strict";

  const reducedMotion =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function sendToStreamlit(type, payload) {
    window.parent.postMessage(
      Object.assign({ isStreamlitMessage: true, type: type }, payload || {}),
      "*"
    );
  }

  function emitAction(actionObj) {
    sendToStreamlit("streamlit:setComponentValue", { value: actionObj, dataType: "json" });
  }

  const STAGES = [
    {
      num: "01",
      title: "Image Validation & Geometry",
      sub: "EXIF orientation, color-space normalization, safe decoding",
      what: "Uploaded files are validated against size, format, and decode errors before touching any neural network. EXIF rotation is corrected and RGBA/CMYK/grayscale inputs convert cleanly to RGB.",
      why: "Real phone photos often arrive rotated, translucent, or malformed. Clean preprocessing prevents silent inference crashes and geometry distortion.",
      models: "Pillow EXIF/Bicubic pipeline + aspect-preserving 384×384 center crop.",
      limits: "Multi-object bounding-box localization is unavailable offline without local detector weights; FieldLens runs whole-image analysis without inventing boxes.",
    },
    {
      num: "02",
      title: "General Visual Understanding",
      sub: "Shared vision-language & ImageNet-1K representations",
      what: "The image is embedded once by a vision-language backbone (OpenCLIP or SigLIP / SigLIP 2) and once by a convolutional attribution backbone (ConvNeXt or EfficientNetV2).",
      why: "Dense embeddings capture textures, silhouettes, lighting, and context beyond any fixed 19-class dataset vocabulary.",
      models: "OpenCLIP ViT-B-32 / ViT-L-14, SigLIP / SigLIP 2, and timm ConvNeXt / EfficientNetV2.",
      limits: "Embeddings reflect pretraining biases. Rare species, subtle pathologies, and very small cropped targets can lose discriminative signal.",
    },
    {
      num: "03",
      title: "Domain & Lineage Discovery",
      sub: "Two-stage routing across 6 hierarchical YAML domains",
      what: "A calibrated domain router checks whether the image belongs to Animals, Fruits, Crops, or Roads, while coarse taxonomy branches score all 6 domains including Plants and General Objects.",
      why: "Separating broad category detection from fine-grained naming keeps a tropical parrot or wildflower from being forced into Dogs or Mangos.",
      models: "Calibrated router probe (.npz) + cached branch-level text prototypes (40+ branches).",
      limits: "Unusual abstract patterns or low-contrast scenes yield low raw cosine similarity and route honestly to 'Unsupported / low evidence'.",
    },
    {
      num: "04",
      title: "Specialist + Open-World Check",
      sub: "Parallel scoring and conflict detection",
      what: "In-scope photos invoke temperature-scaled specialist heads, while open-world mode evaluates leaf candidates with synonym prompt ensembles. Both answers are compared for meaningful disagreement.",
      why: "Specialist heads excel on their trained classes (e.g., Animals 98.8%), while open-world VLM handles hundreds of unlisted subjects without retraining.",
      models: "Calibrated linear/MLP .npz heads + hierarchical OpenCLIP / SigLIP scorer.",
      limits: "Crops (72.1%) and Roads (68.2%) sit close to shortcut baselines and drop on unseen sources; classifier probabilities and relative zero-shot scores are kept separate.",
    },
    {
      num: "05",
      title: "Result, Outcome & Explanation",
      sub: "5 honest states + Grad-CAM++ activation overlay",
      what: "FieldLens returns one of five outcomes — Confident, Possible identification, Several alternatives, General category only, or Low evidence — alongside a lineage breadcrumb, plain-language explanation, and Grad-CAM++ map.",
      why: "Users deserve to know what the system sees, why it chose a label, and where uncertainty remains instead of seeing a forced percentage.",
      models: "Outcome arbitrator + pytorch-grad-cam (Grad-CAM / Grad-CAM++) + train-split retrieval index.",
      limits: "Grad-CAM shows where the ImageNet-1K backbone fires, NOT causal proof of domain reasoning. Crop and road outputs are never certified diagnoses.",
    },
  ];

  let activeStage = 0;
  let specimenCtrl = null;
  let userLockedMorph = false;
  let lastRenderHash = "";

  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderStages() {
    const listEl = document.getElementById("stage-list");
    const detailEl = document.getElementById("stage-detail");
    if (!listEl || !detailEl) return;

    listEl.innerHTML = STAGES.map(
      (s, i) => `
      <button type="button" class="stage-item${i === activeStage ? " is-active" : ""}" role="tab" aria-selected="${i === activeStage}" data-stage="${i}">
        <span class="stage-num">${s.num}</span>
        <span>
          <span class="stage-name">${esc(s.title)}</span>
          <div class="stage-sub">${esc(s.sub)}</div>
        </span>
        <span class="stage-dot" aria-hidden="true"></span>
      </button>`
    ).join("");

    const st = STAGES[activeStage];
    detailEl.innerHTML = `
      <div class="stage-detail-lbl">Stage ${st.num} · Active Inspection</div>
      <h3>${esc(st.title)}</h3>
      <p>${esc(st.what)}</p>
      <div class="detail-kv"><div class="detail-k">Why it matters</div><div class="detail-v">${esc(st.why)}</div></div>
      <div class="detail-kv"><div class="detail-k">Models &amp; pipeline</div><div class="detail-v">${esc(st.models)}</div></div>
      <div class="detail-kv"><div class="detail-k">Known limitations</div><div class="detail-v">${esc(st.limits)}</div></div>
    `;

    listEl.querySelectorAll(".stage-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeStage = Number(btn.dataset.stage || 0);
        renderStages();
        if (specimenCtrl && activeStage === 4) specimenCtrl.setMode(3, true);
      });
    });
  }

  function renderDataPayload(data) {
    const hash = JSON.stringify({
      d: (data.discovery || []).length,
      a: (data.atlas || []).length,
      l: (data.ledger || []).length,
      t: data.total_concepts,
    });
    if (hash === lastRenderHash) return;
    lastRenderHash = hash;

    const totalEl = document.getElementById("atlas-total");
    if (totalEl && data.total_concepts) totalEl.textContent = String(data.total_concepts);

    const pImg = document.getElementById("studio-preview-img");
    if (pImg && data.preview_image) pImg.src = data.preview_image;

    const discEl = document.getElementById("discovery-grid");
    if (discEl && Array.isArray(data.discovery)) {
      discEl.innerHTML = data.discovery
        .map((item) => {
          const img = item.image ? `<img src="${item.image}" alt="${esc(item.title)} representative visual" loading="lazy" />` : "";
          const limeCls = item.status === "TRAINED" ? " lime" : "";
          return `
            <button type="button" class="spec-panel ${esc(item.span)}" data-explore-domain="${esc(item.domain)}" data-explore-query="${esc(item.query || "")}">
              ${img}
              <div class="spec-meta">
                <span class="spec-tag${limeCls}">${esc(item.badge)}</span>
                <div class="spec-bottom">
                  <h3>${esc(item.title)}</h3>
                  <p>${esc(item.description)}</p>
                  <span class="spec-arrow">Inspect in Atlas →</span>
                </div>
              </div>
            </button>`;
        })
        .join("");

      discEl.querySelectorAll("[data-explore-domain]").forEach((el) => {
        el.addEventListener("click", () => {
          emitAction({
            action: "explore",
            domain: el.dataset.exploreDomain || "all",
            query: el.dataset.exploreQuery || "",
            nonce: Date.now(),
          });
        });
      });
    }

    const atlasEl = document.getElementById("atlas-strip");
    if (atlasEl && Array.isArray(data.atlas)) {
      atlasEl.innerHTML = data.atlas
        .map(
          (c) => `
          <button type="button" class="atlas-item" data-atlas-domain="${esc(c.domain)}">
            <div class="atlas-count">${esc(c.count_label)}</div>
            <div class="atlas-name">${esc(c.title)}</div>
            <div class="atlas-sub">${esc(c.description)}</div>
          </button>`
        )
        .join("");

      atlasEl.querySelectorAll("[data-atlas-domain]").forEach((el) => {
        el.addEventListener("click", () => {
          emitAction({
            action: "explore",
            domain: el.dataset.atlasDomain || "all",
            query: "",
            nonce: Date.now(),
          });
        });
      });
    }

    const ledgerEl = document.getElementById("ledger");
    if (ledgerEl && Array.isArray(data.ledger)) {
      ledgerEl.innerHTML = data.ledger
        .map(
          (row) => `
          <div class="ledger-row">
            <div class="ledger-dom">${esc(row.domain)}</div>
            <div class="ledger-role">${esc(row.role)}</div>
            <div class="ledger-acc${row.accent === "blue" ? " blue" : ""}">${esc(row.metric)}</div>
            <div class="ledger-note">${esc(row.note)}</div>
          </div>`
        )
        .join("");
    }
  }

  function setActiveMorphButton(idx) {
    document.querySelectorAll(".morph-btn").forEach((b) => {
      b.classList.toggle("is-active", Number(b.dataset.morph) === idx);
    });
  }

  function bindUI() {
    document.querySelectorAll("[data-nav]").forEach((btn) => {
      btn.addEventListener("click", () => {
        emitAction({ action: "nav", page: btn.dataset.nav, nonce: Date.now() });
      });
    });

    const scroller = document.getElementById("scroller");
    document.querySelectorAll('[data-action="scroll-top"]').forEach((btn) => {
      btn.addEventListener("click", () => scroller.scrollTo({ top: 0, behavior: reducedMotion ? "auto" : "smooth" }));
    });
    document.querySelectorAll('[data-action="scroll-how"]').forEach((btn) => {
      btn.addEventListener("click", () => {
        const drawer = document.getElementById("mobile-drawer");
        if (drawer) drawer.classList.remove("open");
        const sec = document.getElementById("sec-how");
        if (sec) sec.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth" });
      });
    });

    // Mobile drawer
    const toggle = document.getElementById("menu-toggle");
    const drawer = document.getElementById("mobile-drawer");
    if (toggle && drawer) {
      toggle.addEventListener("click", () => {
        const isOpen = drawer.classList.toggle("open");
        toggle.setAttribute("aria-expanded", String(isOpen));
      });
    }

    // Morph controls
    document.querySelectorAll(".morph-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.morph || 0);
        userLockedMorph = true;
        setActiveMorphButton(idx);
        if (specimenCtrl) specimenCtrl.setMode(idx, false);
      });
    });

    // Scroll-driven specimen morph + progress
    if (scroller) {
      scroller.addEventListener(
        "scroll",
        () => {
          const maxScroll = Math.max(1, scroller.scrollHeight - scroller.clientHeight);
          const p = scroller.scrollTop / maxScroll;
          if (specimenCtrl) {
            specimenCtrl.setScroll(p);
            if (!userLockedMorph) {
              const autoMode = p < 0.14 ? 0 : p < 0.36 ? 1 : p < 0.62 ? 2 : 3;
              specimenCtrl.setMode(autoMode, true);
              setActiveMorphButton(autoMode);
            }
          }
        },
        { passive: true }
      );
    }

    // Reveal animations (progressive enhancement)
    if (!reducedMotion && "IntersectionObserver" in window) {
      document.body.classList.add("js-anim");
      const io = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              entry.target.classList.add("in-view");
              io.unobserve(entry.target);
            }
          });
        },
        { root: scroller, threshold: 0.10 }
      );
      document.querySelectorAll(".reveal").forEach((el) => io.observe(el));
    }
  }

  function init() {
    renderStages();
    bindUI();

    const canvas = document.getElementById("specimen-canvas");
    const hotspots = document.getElementById("hotspots-layer");
    if (canvas && window.initFieldLensSpecimen) {
      specimenCtrl = window.initFieldLensSpecimen(canvas, hotspots, setActiveMorphButton);
    }

    window.addEventListener("message", (event) => {
      const msg = event.data;
      if (!msg || msg.type !== "streamlit:render") return;
      if (msg.args && msg.args.payload) {
        renderDataPayload(msg.args.payload);
      }
      const vh = Math.max(660, (window.parent && window.parent.innerHeight) || 820);
      sendToStreamlit("streamlit:setFrameHeight", { height: vh });
    });

    sendToStreamlit("streamlit:componentReady", { apiVersion: 1 });
    sendToStreamlit("streamlit:setFrameHeight", { height: 820 });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
