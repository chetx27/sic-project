"""Generate publication-ready figures (Fig 1-6) and Markdown tables from E1-E6 JSON results."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SUITE_DIR = Path(__file__).resolve().parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from common import DOMAINS, FIGURES_DIR, PROJECT_ROOT, RESULTS_DIR, ensure_dirs  # noqa: E402

# Colorblind-safe Okabe-Ito palette
OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#1F2933",
    "gray": "#7B8794",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD2D9",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "white",
    }
)


def fig1_model_comparison(all_m: Dict[str, Any], comp_m: Dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=240)
    x = np.arange(len(DOMAINS))
    models = [
        ("metadata_only", "Shortcut: Metadata", OI["gray"], "//"),
        ("mean_rgb_only", "Shortcut: Mean RGB", "#9AA5B1", ".."),
        ("clip_linear", "CLIP Linear", OI["sky"], ""),
        ("convnext_linear", "ConvNeXt Linear", OI["orange"], ""),
        ("fusion_linear", "Fusion Linear", OI["blue"], ""),
        ("fusion_mlp", "Fusion MLP", OI["green"], ""),
        ("saved_winner", "Saved Winner (E1)", OI["vermilion"], ""),
    ]
    w = 0.115
    for idx, (key, label, color, hatch) in enumerate(models):
        vals = []
        for dom in DOMAINS:
            if key in ("metadata_only", "mean_rgb_only"):
                vals.append(all_m["e1_baselines"]["domains"][dom]["shortcut_baselines"].get(key, 0.0) * 100)
            elif key == "saved_winner":
                vals.append(all_m["e1_baselines"]["domains"][dom]["reproduced_macro_f1"] * 100)
            else:
                vals.append(comp_m["domains"][dom][key]["test_macro_f1"] * 100)
        offset = (idx - (len(models) - 1) / 2) * w
        bars = ax.bar(x + offset, vals, width=w * 0.92, label=label, color=color, hatch=hatch, edgecolor="white", linewidth=0.5)
        if key == "saved_winner":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=OI["vermilion"])
    ax.set_xticks(x)
    ax.set_xticklabels([d.title() for d in DOMAINS], fontsize=10, fontweight="bold")
    ax.set_ylabel("Macro-F1 / Accuracy (%)", fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_title("E1: Held-Out Test Performance vs. Trivial Shortcut Baselines (n=1,557)", fontsize=12, fontweight="bold", pad=12)
    ax.legend(ncol=4, fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.10), frameon=False)
    fig.savefig(FIGURES_DIR / "fig1_model_comparison_shortcuts.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def fig2_confusion_matrices(all_m: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.8), dpi=240)
    for ax, dom in zip(axes.flat, DOMAINS):
        d = all_m["e1_baselines"]["domains"][dom]
        cm = np.asarray(d["confusion_matrix"], dtype=np.float64)
        row_norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1.0, None)
        im = ax.imshow(row_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        classes = [c.replace("_", " ") for c in d["classes"]]
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        fs = 6.8 if len(classes) > 5 else 8.8
        ax.set_xticklabels(classes, rotation=35, ha="right", fontsize=fs)
        ax.set_yticklabels(classes, fontsize=fs)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                val = int(cm[r, c])
                if val > 0 or len(classes) <= 4:
                    ax.text(c, r, str(val), ha="center", va="center", fontsize=fs, color="white" if row_norm[r, c] > 0.55 else "#102A43")
        ax.set_title(f"{dom.title()} (Acc={d['reproduced_test_acc']*100:.1f}%, Macro-F1={d['reproduced_macro_f1']*100:.1f}%, n={d['n_test']})", fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    fig.suptitle("E1: Held-Out Test Confusion Matrices (Row-Normalized Shading, Raw Counts)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(FIGURES_DIR / "fig2_confusion_matrices.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def fig3_ood_detection(all_m: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), dpi=240)
    sig_meta = [
        ("msp", "MSP (1-max prob)", OI["gray"], "--"),
        ("energy", "Energy Score", OI["orange"], ":"),
        ("centroid", "Centroid Cos (current)", OI["sky"], "-."),
        ("mahalanobis", "Mahalanobis", OI["purple"], "-"),
        ("knn10", "k-NN (k=10)", OI["blue"], "-"),
        ("combined_all", "Combined Multi-Signal", OI["green"], "-"),
    ]
    # Panel 1: Mean LODO ROC across 4 folds
    ax = axes[0]
    for sk, lbl, col, ls in sig_meta:
        fpr = np.linspace(0, 1, 101)
        tprs = [all_m["e2_unknown_detection"]["protocol_a_lodo"][d]["signals"][sk]["roc_tpr"] for d in DOMAINS]
        mean_tpr = np.mean(tprs, axis=0)
        au = all_m["e2_unknown_detection"]["protocol_a_lodo_mean"][sk]["mean_auroc"]
        ax.plot(fpr, mean_tpr, ls=ls, color=col, lw=2.0 if sk == "combined_all" else 1.5, label=f"{lbl} ({au:.3f})")
    ax.plot([0, 1], [0, 1], "k:", alpha=0.3)
    ax.set_title("Protocol A: Leave-One-Domain-Out\n(Mean ROC, 4 folds)", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("False Positive Rate (ID rejected)")
    ax.set_ylabel("True Positive Rate (OOD caught)")
    ax.legend(fontsize=7.2, loc="lower right")

    # Panel 2: Mean LCO Animals ROC across 3 folds
    ax = axes[1]
    lco_folds = list(all_m["e2_unknown_detection"]["protocol_b_lco_animals"].keys())
    for sk, lbl, col, ls in sig_meta:
        fpr = np.linspace(0, 1, 101)
        tprs = [all_m["e2_unknown_detection"]["protocol_b_lco_animals"][f]["signals"][sk]["roc_tpr"] for f in lco_folds]
        mean_tpr = np.mean(tprs, axis=0)
        au = all_m["e2_unknown_detection"]["protocol_b_lco_mean"][sk]["mean_auroc"]
        ax.plot(fpr, mean_tpr, ls=ls, color=col, lw=2.0 if sk == "combined_all" else 1.5, label=f"{lbl} ({au:.3f})")
    ax.plot([0, 1], [0, 1], "k:", alpha=0.3)
    ax.set_title("Protocol B: Unseen Animal Species\n(Near-OOD Mean ROC, 3 folds)", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("False Positive Rate (Known rejected)")
    ax.set_ylabel("True Positive Rate (Unseen caught)")
    ax.legend(fontsize=7.2, loc="lower right")

    # Panel 3: FPR@95%TPR bar comparison (lower is better)
    ax = axes[2]
    keys = ["msp", "energy", "centroid", "mahalanobis", "knn10", "disagreement_zs", "combined_all"]
    lbls = ["MSP", "Energy", "Centroid", "Maha", "kNN-10", "ZS Dis.", "Combined"]
    y = np.arange(len(keys))
    lodo_fpr = [all_m["e2_unknown_detection"]["protocol_a_lodo_mean"][k]["mean_fpr95"] * 100 for k in keys]
    lco_fpr = [all_m["e2_unknown_detection"]["protocol_b_lco_mean"][k]["mean_fpr95"] * 100 for k in keys]
    ax.barh(y - 0.19, lodo_fpr, height=0.36, color=OI["blue"], label="LODO (Far-OOD)")
    ax.barh(y + 0.19, lco_fpr, height=0.36, color=OI["vermilion"], label="LCO Animals (Near-OOD)")
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("FPR@95%TPR (%)  ↓ lower is better")
    ax.set_title("Unknown Detection Cost\n(False ID Rejects at 95% OOD Catch)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=7.5)

    fig.suptitle("E2: Open-Set / Unknown-Object Detection Across Real Data Splits", fontsize=12.2, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_ood_roc_and_bars.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def fig4_ablation(all_m: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=240)
    ca = all_m["e3_ablation"]["closed_set_ablation"]
    names = ["full_fusion_mlp_cal", "full_fusion_linear_cal", "wo_convnext_clip_linear", "wo_clip_convnext_linear", "wo_temp_fusion_linear_raw"]
    disp = ["Fusion MLP\n+ Temp", "Fusion Lin\n+ Temp", "w/o ConvNeXt\n(CLIP Lin)", "w/o CLIP\n(CNX Lin)", "w/o Temp\n(Fusion Lin)"]
    x = np.arange(len(names))
    f1s = [ca[k]["mean_macro_f1"] * 100 for k in names]
    eces = [ca[k]["mean_ece_15"] * 100 for k in names]

    ax1 = axes[0]
    b1 = ax1.bar(x - 0.18, f1s, width=0.34, color=OI["blue"], label="Mean Macro-F1 (%) ↑")
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    b2 = ax1_r.bar(x + 0.18, eces, width=0.34, color=OI["vermilion"], label="Mean ECE-15 (%) ↓")
    ax1.set_ylim(min(70, min(f1s) - 5), 96)
    ax1_r.set_ylim(0, max(eces) * 1.45)
    ax1.set_xticks(x)
    ax1.set_xticklabels(disp, fontsize=7.6)
    ax1.set_ylabel("Mean Macro-F1 (%)", color=OI["blue"])
    ax1_r.set_ylabel("Mean ECE-15 (%)", color=OI["vermilion"])
    ax1.set_title("Closed-Set Backbone & Calibration Ablation\n(Mean across 4 domains)", fontsize=10, fontweight="bold")
    for b, v in zip(b1, f1s):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", fontsize=7.0, color=OI["blue"], fontweight="bold")
    for b, v in zip(b2, eces):
        ax1_r.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.1f}", ha="center", fontsize=7.0, color=OI["vermilion"], fontweight="bold")

    ax2 = axes[1]
    oa = all_m["e3_ablation"]["ood_ablation"]
    okeys = ["combined_all_signals", "wo_disagreement_dist_conf", "knn10_only", "mahalanobis_only", "centroid_only_current", "msp_only", "energy_only", "disagreement_js_only"]
    odisp = ["Combined All", "w/o Disag.", "kNN-10", "Mahalanobis", "Centroid (cur)", "MSP", "Energy", "ZS Disag."]
    y = np.arange(len(okeys))
    ax2.barh(y - 0.18, [oa[k]["lodo"]["mean_auroc"] for k in okeys], height=0.34, color=OI["green"], label="LODO (Far-OOD)")
    ax2.barh(y + 0.18, [oa[k]["lco"]["mean_auroc"] for k in okeys], height=0.34, color=OI["orange"], label="LCO Animals (Near-OOD)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(odisp, fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlim(0.20, 1.04)
    ax2.set_xlabel("Mean AUROC ↑")
    ax2.set_title("Unknown-Detection Signal Ablation", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)

    fig.suptitle("E3: Component Ablation Study", fontsize=12.2, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_ablation_study.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def fig5_calibration(all_m: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.2), dpi=240)
    for idx, dom in enumerate(DOMAINS):
        ax = axes.flat[idx]
        methods = all_m["e5_calibration"]["domains"][dom]["methods"]
        ax.plot([0, 1], [0, 1], "k--", alpha=0.35, lw=1.2, label="Ideal")
        for mkey, lbl, col in (
            ("uncalibrated", "Uncalibrated", OI["gray"]),
            ("temperature_scaling", "Temp Scale", OI["blue"]),
            ("vector_scaling", "Vector Scale", OI["orange"]),
            ("dirichlet", "Dirichlet", OI["green"]),
        ):
            bins = methods[mkey]["bins_10"]
            if bins:
                xs = [b["avg_confidence"] for b in bins]
                ys = [b["accuracy"] for b in bins]
                ece = methods[mkey]["ece_15"]
                ax.plot(xs, ys, marker="o", markersize=4.0, lw=1.6, color=col, label=f"{lbl} ({ece:.3f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        cp = all_m["e5_calibration"]["domains"][dom]["conformal_90"]
        ax.set_title(f"{dom.title()} · CP90 cov={cp['empirical_coverage']:.2f}, sz={cp['avg_set_size']:.2f}", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.legend(fontsize=7.2, loc="upper left")

    # Summary bar panel: ECE-15 across all calibration methods
    ax_e = axes.flat[4]
    mkeys = ["uncalibrated", "temperature_scaling", "vector_scaling", "dirichlet", "isotonic_ovr"]
    mlbls = ["Raw", "Temp", "Vector", "Dirichlet", "Isotonic"]
    x = np.arange(len(DOMAINS))
    w = 0.16
    colors = [OI["gray"], OI["blue"], OI["orange"], OI["green"], OI["purple"]]
    for mi, (mk, ml, col) in enumerate(zip(mkeys, mlbls, colors)):
        vals = [all_m["e5_calibration"]["domains"][d]["methods"][mk]["ece_15"] for d in DOMAINS]
        ax_e.bar(x + (mi - 2) * w, vals, width=w * 0.92, label=ml, color=col)
    ax_e.set_xticks(x)
    ax_e.set_xticklabels([d.title() for d in DOMAINS], fontsize=8.5)
    ax_e.set_ylabel("ECE (15-bin) ↓")
    ax_e.set_title("ECE-15 Comparison Across Methods", fontsize=9.5, fontweight="bold")
    ax_e.legend(fontsize=7.1, ncol=2)

    # NLL summary panel
    ax_n = axes.flat[5]
    for mi, (mk, ml, col) in enumerate(zip(mkeys, mlbls, colors)):
        vals = [all_m["e5_calibration"]["domains"][d]["methods"][mk]["nll"] for d in DOMAINS]
        ax_n.bar(x + (mi - 2) * w, vals, width=w * 0.92, label=ml, color=col)
    ax_n.set_xticks(x)
    ax_n.set_xticklabels([d.title() for d in DOMAINS], fontsize=8.5)
    ax_n.set_ylabel("Negative Log-Likelihood ↓")
    ax_n.set_title("NLL Comparison Across Methods", fontsize=9.5, fontweight="bold")
    ax_n.legend(fontsize=7.1, ncol=2)

    fig.suptitle("E5: Reliability Diagrams, Calibration Error (ECE-15), NLL & Split Conformal Coverage", fontsize=12.4, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES_DIR / "fig5_calibration_reliability.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def fig6_robustness(all_m: Dict[str, Any]) -> None:
    conds = all_m["e4_robustness"]["conditions"]
    families = [
        ("blur", "Gaussian Blur\n(σ=1.5, 3.0)", OI["blue"]),
        ("low_light", "Low Light\n(0.5×, 0.25×)", OI["purple"]),
        ("high_bright", "High Brightness\n(1.5×, 2.0×)", OI["orange"]),
        ("jpeg", "JPEG Quality\n(Q=30, Q=10)", OI["vermilion"]),
        ("resolution", "Low Resolution\n(64px, 32px)", OI["green"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), dpi=240)
    xs = [0, 1, 2]
    xlbls = ["Clean", "Mild (s1)", "Severe (s2)"]

    for fam, lbl, col in families:
        keys = ["clean", f"{fam}_s1", f"{fam}_s2"]
        axes[0].plot(xs, [conds[k]["mean_macro_f1"] * 100 for k in keys], marker="o", lw=2.0, color=col, label=lbl.replace("\n", " "))
        axes[1].plot(xs, [conds[k]["mean_confidence"] * 100 for k in keys], marker="o", lw=2.0, color=col, label=lbl.replace("\n", " "))
        axes[2].plot(xs, [conds[k]["mean_ece_10"] * 100 for k in keys], marker="o", lw=2.0, color=col, label=lbl.replace("\n", " "))

    axes[0].set_title("Mean Macro-F1 (%) ↑", fontsize=10, fontweight="bold")
    axes[1].set_title("Mean Confidence (%)", fontsize=10, fontweight="bold")
    axes[2].set_title("Mean ECE-10 (%) ↓", fontsize=10, fontweight="bold")
    for ax in axes:
        ax.set_xticks(xs)
        ax.set_xticklabels(xlbls, fontsize=9)
    axes[0].set_ylabel("Percent (%)")
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, fontsize=8.0, loc="lower center", bbox_to_anchor=(0.5, -0.07), frameon=False)

    fig.suptitle(f"E4: Corruption Robustness Curves ({all_m['e4_robustness']['n_images']} Stratified Held-Out Test Images)", fontsize=12.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_robustness_curves.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def write_summary_tables(all_m: Dict[str, Any], e6_m: Dict[str, Any] | None) -> None:
    rep = all_m["reproducibility"]
    lines = [
        "# FieldLens Research Benchmark Results (E1–E6)",
        "",
        f"- **Generated:** `{all_m['generated_at']}`",
        f"- **Device:** `{rep['device']}` | **Seed:** `{rep['seed']}` | **Manifest SHA-256:** `{rep['manifest_sha256']}`",
        f"- **Split:** `{rep['n_train']}` train / `{rep['n_val']}` validation / `{rep['n_test']}` test (`{rep['n_total']}` total)",
        f"- **Backbones:** `{rep['clip_backbone']}`, `{rep['clip_alt_backbone']}`, `{rep['convnext_backbone']}` ({rep['convnext_size']}px)",
        "",
        "## E1 — Baseline Reproduction & Shortcut Comparison",
        "",
        "| Domain | Saved Winner | Head | Repro Acc (95% CI) | Saved Acc | Macro-F1 | Best Shortcut | ECE-10 | Brier |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for dom in DOMAINS:
        d = all_m["e1_baselines"]["domains"][dom]
        sb = d["shortcut_baselines"]
        best_sc = max((sb.get(k, 0.0), k) for k in ("metadata_only", "image_size_only", "mean_rgb_only"))
        ci = d["reproduced_test_acc_ci95"]
        lines.append(
            f"| {dom.title()} | `{d['winner']}` | `{d['feature_mode']}/{d['model_kind']}` | "
            f"**{d['reproduced_test_acc']*100:.2f}%** [{ci[0]*100:.1f}, {ci[1]*100:.1f}] | "
            f"{d['saved_test_acc']*100:.2f}% | {d['reproduced_macro_f1']*100:.2f}% | "
            f"{best_sc[0]*100:.1f}% (`{best_sc[1]}`) | {d['ece_10']:.4f} | {d['brier']:.4f} |"
        )
    rs = all_m["e1_baselines"]["routed_system_19class"]
    uf = all_m["e1_baselines"]["unified_19class"].get("unified_fusion_linear")
    uc = all_m["e1_baselines"]["unified_19class"]["unified_clip_linear"]
    lines.extend([
        "",
        f"- **End-to-end Routed System (Router + 4 Specialists):** `{rs['overall_test_acc']*100:.2f}%` acc / `{rs['overall_macro_f1']*100:.2f}%` macro-F1 (router accuracy `{all_m['e1_baselines']['router']['reproduced_test_acc']*100:.2f}%`).",
        f"- **Unified 19-Class CLIP Linear:** `{uc['overall_test_acc']*100:.2f}%` acc / `{uc['overall_macro_f1']*100:.2f}%` macro-F1.",
    ])
    if uf:
        lines.append(f"- **Unified 19-Class Fusion Linear:** `{uf['overall_test_acc']*100:.2f}%` acc / `{uf['overall_macro_f1']*100:.2f}%` macro-F1.")
    lines.extend([
        "",
        "## E2 — Unknown-Object / Open-Set Detection",
        "",
        "| OOD Signal | LODO AUROC ↑ | LODO FPR95 ↓ | LODO FAR@95ID ↓ | LCO Animals AUROC ↑ | LCO FPR95 ↓ | LCO FAR@95ID ↓ |",
        "|---|---|---|---|---|---|---|",
    ])
    for sk in ("msp", "entropy", "energy", "centroid", "mahalanobis", "knn10", "disagreement_zs", "combined_dist_conf", "combined_all"):
        a = all_m["e2_unknown_detection"]["protocol_a_lodo_mean"][sk]
        b = all_m["e2_unknown_detection"]["protocol_b_lco_mean"][sk]
        lines.append(
            f"| `{sk}` | {a['mean_auroc']:.4f} | {a['mean_fpr95']:.4f} | {a['mean_far_at_95id']:.4f} | "
            f"{b['mean_auroc']:.4f} | {b['mean_fpr95']:.4f} | {b['mean_far_at_95id']:.4f} |"
        )
    gc = all_m["e2_unknown_detection"]["protocol_c_cross_vlm_and_synthetic"]["raw_clip_gate_0_20"]
    dv = all_m["e2_unknown_detection"]["protocol_c_cross_vlm_and_synthetic"].get("dual_vlm_domain_check", {})
    lines.extend([
        "",
        f"- **Raw CLIP cosine gate (`< 0.20`):** ID false-reject = `{gc['id_test_below_0_20_false_reject_rate']*100:.2f}%`, synthetic reject = `{gc['synthetic_below_0_20_reject_rate']*100:.2f}%`, AUROC = `{gc['auroc_id_vs_synthetic']:.4f}`.",
    ])
    if dv:
        lines.append(f"- **Dual-VLM zero-shot domain check:** ViT-B-32 `{dv['b32_zero_shot_acc']*100:.2f}%`, ViT-L-14 `{dv['l14_zero_shot_acc']*100:.2f}%`, agreement `{dv['agreement_rate']*100:.2f}%`.")

    lines.extend([
        "",
        "## E3 — Component Ablation Study (4-Domain Mean)",
        "",
        "| Variant | Mean Macro-F1 ↑ | Mean ECE-15 ↓ | Mean Brier ↓ | Mean NLL ↓ |",
        "|---|---|---|---|---|",
    ])
    for k, v in all_m["e3_ablation"]["closed_set_ablation"].items():
        lines.append(f"| `{k}` | {v['mean_macro_f1']*100:.2f}% | {v['mean_ece_15']:.4f} | {v['mean_brier']:.4f} | {v['mean_nll']:.4f} |")

    lines.extend([
        "",
        f"## E4 — Robustness Under Corruptions (n={all_m['e4_robustness']['n_images']} Stratified Test Images)",
        "",
        "| Condition | Mean Acc | Mean Macro-F1 | Mean Conf | Mean ECE-10 |",
        "|---|---|---|---|---|",
    ])
    for cname, v in all_m["e4_robustness"]["conditions"].items():
        lines.append(f"| `{cname}` | {v['mean_accuracy']*100:.2f}% | {v['mean_macro_f1']*100:.2f}% | {v['mean_confidence']*100:.2f}% | {v['mean_ece_10']:.4f} |")

    lines.extend([
        "",
        "## E5 — Calibration Comparison (ECE-15 ↓) & Split Conformal (α=0.10)",
        "",
        "| Domain | Raw ECE-15 | Temp Scale (T) | Vector Scale | Dirichlet | Isotonic OvR | CP90 Coverage | CP90 Avg Set |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for d in list(DOMAINS) + ["router"]:
        dd = all_m["e5_calibration"]["domains"][d]
        ms = dd["methods"]
        cp = dd["conformal_90"]
        lines.append(
            f"| {d.title()} | {ms['uncalibrated']['ece_15']:.4f} | "
            f"{ms['temperature_scaling']['ece_15']:.4f} (T={ms['temperature_scaling']['T']:.2f}) | "
            f"{ms['vector_scaling']['ece_15']:.4f} | {ms['dirichlet']['ece_15']:.4f} | "
            f"{ms['isotonic_ovr']['ece_15']:.4f} | {cp['empirical_coverage']*100:.1f}% | {cp['avg_set_size']:.2f} |"
        )

    if e6_m:
        n_e6 = int(e6_m.get("n_total", 40))
        lines.extend([
            "",
            f"## E6 — Classifier-Aligned Explainability (n={n_e6} Test Images)",
            "",
            "| Domain | Head Explained | Del AUC (IMNet++) ↓ | Del AUC (Al-GC) ↓ | Del AUC (Al-GC++) ↓ | Ins AUC (IMNet++) ↑ | Ins AUC (Al-GC++) ↑ | ρ (IMNet vs Al) | IoU@25% |",
            "|---|---|---|---|---|---|---|---|---|",
        ])
        for d in DOMAINS:
            dd = e6_m["domains"][d]
            lines.append(
                f"| {d.title()} | {dd['head_type']} | "
                f"{dd['mean_del_auc']['imagenet_gcampp']:.4f} | {dd['mean_del_auc']['aligned_gcam']:.4f} | {dd['mean_del_auc']['aligned_gcampp']:.4f} | "
                f"{dd['mean_ins_auc']['imagenet_gcampp']:.4f} | {dd['mean_ins_auc']['aligned_gcampp']:.4f} | "
                f"{dd['mean_spearman_imnet_vs_aligned']:.4f} | {dd['mean_iou25_imnet_vs_aligned']:.4f} |"
            )
        ov = e6_m["overall"]
        lines.append(
            f"| **Overall** | mean (n={n_e6}) | **{ov['mean_del_auc']['imagenet_gcampp']:.4f}** | "
            f"**{ov['mean_del_auc']['aligned_gcam']:.4f}** | **{ov['mean_del_auc']['aligned_gcampp']:.4f}** | "
            f"**{ov['mean_ins_auc']['imagenet_gcampp']:.4f}** | **{ov['mean_ins_auc']['aligned_gcampp']:.4f}** | — | — |"
        )

    (RESULTS_DIR / "SUMMARY_TABLES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    all_m = json.loads((RESULTS_DIR / "all_metrics.json").read_text(encoding="utf-8"))
    comp_m = json.loads((PROJECT_ROOT / "data" / "model_comparison.json").read_text(encoding="utf-8"))
    e6_path = RESULTS_DIR / "e6_metrics.json"
    e6_m = json.loads(e6_path.read_text(encoding="utf-8")) if e6_path.exists() else None

    fig1_model_comparison(all_m, comp_m)
    fig2_confusion_matrices(all_m)
    fig3_ood_detection(all_m)
    fig4_ablation(all_m)
    fig5_calibration(all_m)
    fig6_robustness(all_m)
    write_summary_tables(all_m, e6_m)
    print(f"Saved Figures 1-6 and SUMMARY_TABLES.md in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
