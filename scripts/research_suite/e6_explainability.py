"""E6: Classifier-aligned explainability vs separate ImageNet-1K Grad-CAM++.

Uses the cached CLIP ViT-B-32 embeddings + ConvNeXt-Base (224px) directly on MPS:
  - Animals (fusion_linear) and Roads (fusion_mlp) use the EXACT saved production
    weights in models/classifiers/*.npz with each image's CLIP vector held fixed
    while differentiating through ConvNeXt-Base stages[-1].
  - Crops and Fruits saved production heads are CLIP-only (512-d), so we fit
    transparent auxiliary convnext_linear heads on a balanced train subset
    (40 images/class) strictly to compare classifier-aligned vs ImageNet-1K CAM.

Quantitative faithfulness evaluation (n=40 stratified held-out test images, 10/domain):
  - Deletion AUC (lower is better)
  - Insertion AUC (higher is better)
  - Spearman rank correlation & IoU@top-25% between ImageNet-1K CAM++ and Aligned CAM++
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from torchvision import transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SUITE_DIR = Path(__file__).resolve().parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from common import (  # noqa: E402
    CACHE_DIR,
    CLIP_BACKBONE,
    CNX_BACKBONE,
    CNX_SIZE,
    DOMAINS,
    FIGURES_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PROJECT_ROOT,
    RESULTS_DIR,
    SEED,
    ensure_dirs,
    get_device,
    l2_norm,
    load_manifest,
    load_probe,
    load_rgb,
    save_json,
    set_seed,
)

TRANSFORM = transforms.Compose(
    [
        transforms.Resize(int(round(CNX_SIZE / 0.875)), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(CNX_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)

CROP_VIS_TF = transforms.Compose(
    [
        transforms.Resize(int(round(CNX_SIZE / 0.875)), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(CNX_SIZE),
    ]
)


class AlignedDomainWrapper(nn.Module):
    """Differentiable ConvNeXt-Base + exact domain classifier head wrapper."""

    def __init__(self, cnx_backbone: nn.Module, probe: Dict[str, Any]):
        super().__init__()
        self.backbone = cnx_backbone
        self.feature_mode = probe["feature_mode"]
        self.model_kind = probe["model_kind"]
        self.temperature = float(probe["temperature"])
        self.clip_vec = None
        if self.model_kind == "linear":
            self.register_buffer("coef", torch.tensor(probe["coef"], dtype=torch.float32))
            self.register_buffer("intercept", torch.tensor(probe["intercept"], dtype=torch.float32))
        else:
            self.register_buffer("w1", torch.tensor(probe["w1"], dtype=torch.float32))
            self.register_buffer("b1", torch.tensor(probe["b1"], dtype=torch.float32))
            self.register_buffer("ln_w", torch.tensor(probe["ln_w"], dtype=torch.float32))
            self.register_buffer("ln_b", torch.tensor(probe["ln_b"], dtype=torch.float32))
            self.register_buffer("w2", torch.tensor(probe["w2"], dtype=torch.float32))
            self.register_buffer("b2", torch.tensor(probe["b2"], dtype=torch.float32))

    def set_clip_vec(self, vec: np.ndarray) -> None:
        v = vec / max(float(np.linalg.norm(vec)), 1e-8)
        self.clip_vec = torch.tensor(v, dtype=torch.float32, device=next(self.backbone.parameters()).device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        if self.feature_mode == "fusion":
            c = self.clip_vec.unsqueeze(0).expand(feat.shape[0], -1)
            z = torch.cat([c, feat], dim=-1)
            z = z / z.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        else:
            z = feat
        if self.model_kind == "linear":
            logits = F.linear(z, self.coef, self.intercept)
        else:
            h = F.linear(z, self.w1, self.b1)
            h = F.layer_norm(h, (h.shape[-1],), self.ln_w, self.ln_b, eps=1e-5)
            h = F.gelu(h)
            logits = F.linear(h, self.w2, self.b2)
        return logits / self.temperature


def compute_cam(cam_cls, model: nn.Module, target_layer: nn.Module, input_t: torch.Tensor, target_idx: int) -> np.ndarray:
    with cam_cls(model=model, target_layers=[target_layer]) as cam:
        out = cam(input_tensor=input_t, targets=[ClassifierOutputTarget(int(target_idx))])[0]
    out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
    mn, mx = float(out.min()), float(out.max())
    return (out - mn) / (mx - mn) if mx > mn else np.zeros_like(out)


def deletion_insertion_curves(
    wrapper: AlignedDomainWrapper,
    img_u8: np.ndarray,
    heatmap: np.ndarray,
    target_class: int,
    device: str,
    n_steps: int = 9,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    h, w, _ = img_u8.shape
    blurred_u8 = cv2.GaussianBlur(img_u8, (31, 31), 11.0)
    order = np.argsort(-heatmap.reshape(-1))
    fracs = np.linspace(0.0, 1.0, n_steps)
    del_imgs, ins_imgs = [], []
    total_px = h * w
    for fr in fracs:
        k = int(round(fr * total_px))
        mask = np.zeros(total_px, dtype=bool)
        if k > 0:
            mask[order[:k]] = True
        mask = mask.reshape(h, w, 1)
        del_imgs.append(np.where(mask, blurred_u8, img_u8))
        ins_imgs.append(np.where(mask, img_u8, blurred_u8))

    def _batch(arr_list: List[np.ndarray]) -> np.ndarray:
        t = torch.stack([TRANSFORM(Image.fromarray(a)) for a in arr_list]).to(device)
        with torch.no_grad():
            p = torch.softmax(wrapper(t), dim=-1)[:, target_class]
        return p.cpu().numpy().astype(np.float64)

    dc = _batch(del_imgs)
    ic = _batch(ins_imgs)
    fn_trap = getattr(np, "trapezoid", None) or np.trapz
    return dc, ic, float(fn_trap(dc, fracs)), float(fn_trap(ic, fracs))


def iou_top_pct(a: np.ndarray, b: np.ndarray, pct: float = 0.25) -> float:
    ma = a >= np.quantile(a, 1.0 - pct)
    mb = b >= np.quantile(b, 1.0 - pct)
    union = float((ma | mb).sum())
    return float((ma & mb).sum() / union) if union > 0 else 0.0


def center_border_ratio(cam: np.ndarray) -> float:
    h, w = cam.shape
    mask = np.zeros((h, w), dtype=bool)
    mask[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = True
    return float(cam[mask].mean()) / max(float(cam[~mask].mean()), 1e-4)


def fit_aux_convnext_probe(rows: List[Dict[str, str]], feat_model: nn.Module, dom: str, device: str, per_class: int = 40) -> Dict[str, Any]:
    rng = np.random.default_rng(SEED)
    classes = sorted({r["label"] for r in rows if r["domain"] == dom and r["split"] == "train"})
    tr_idx: List[int] = []
    for c in classes:
        cand = [i for i, r in enumerate(rows) if r["domain"] == dom and r["split"] == "train" and r["label"] == c]
        tr_idx.extend(sorted(rng.choice(cand, size=min(per_class, len(cand)), replace=False).tolist()))
    cmap = {c: k for k, c in enumerate(classes)}
    y_tr = np.array([cmap[rows[i]["label"]] for i in tr_idx], dtype=np.int64)
    chunks = []
    for s in range(0, len(tr_idx), 16):
        b = torch.stack([TRANSFORM(load_rgb(PROJECT_ROOT / rows[i]["path"])) for i in tr_idx[s : s + 16]]).to(device)
        with torch.no_grad():
            f = feat_model(b)
            f = f / f.norm(dim=-1, keepdim=True)
        chunks.append(f.cpu().numpy().astype(np.float32))
    x_tr = l2_norm(np.concatenate(chunks, axis=0))
    clf = LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced", random_state=SEED).fit(x_tr, y_tr)
    coef = clf.coef_.astype(np.float32)
    intercept = clf.intercept_.astype(np.float32)
    if coef.shape[0] == 1 and len(classes) == 2:
        coef = np.concatenate([-coef / 2.0, coef / 2.0], axis=0)
        intercept = np.array([-intercept[0] / 2.0, intercept[0] / 2.0], dtype=np.float32)
    return {"model_kind": "linear", "feature_mode": "convnext", "classes": classes, "temperature": 1.0, "coef": coef, "intercept": intercept}


def main() -> None:
    set_seed(SEED)
    ensure_dirs()
    device = get_device()
    rows, manifest_sha = load_manifest()
    t0 = time.perf_counter()
    print(f"=== E6: Classifier-Aligned Explainability ({device}) ===", flush=True)

    clip_path = CACHE_DIR / f"clip_{CLIP_BACKBONE}_{manifest_sha[:12]}.npz"
    clip_all = np.load(clip_path)["embeddings"].astype(np.float32)

    imnet_model = timm.create_model(CNX_BACKBONE, pretrained=True).eval().to(device)
    imnet_layer = imnet_model.stages[-1]
    feat_model = timm.create_model(CNX_BACKBONE, pretrained=True, num_classes=0).eval().to(device)
    feat_layer = feat_model.stages[-1]

    rng = np.random.default_rng(SEED)
    n_per_dom = 10
    samples_by_dom = {
        dom: sorted(rng.choice([i for i, r in enumerate(rows) if r["domain"] == dom and r["split"] == "test"], size=n_per_dom, replace=False).tolist())
        for dom in DOMAINS
    }

    metrics_out: Dict[str, Any] = {
        "schema_version": "1.0",
        "device": device,
        "n_per_domain": n_per_dom,
        "n_total": n_per_dom * len(DOMAINS),
        "domains": {},
        "notes": (
            "Animals (fusion_linear) and Roads (fusion_mlp) differentiate the EXACT saved production weights "
            "through ConvNeXt-Base stages[-1] with each image's CLIP vector held fixed. "
            "Crops and Fruits saved heads are CLIP-only (512-d), so E6 fits auxiliary convnext_linear heads "
            "on a balanced 40-image/class train subset strictly for spatial attribution evaluation."
        ),
    }

    vis_rows = []
    agg_del = {"imagenet_gcampp": [], "aligned_gcam": [], "aligned_gcampp": [], "random": []}
    agg_ins = {"imagenet_gcampp": [], "aligned_gcam": [], "aligned_gcampp": [], "random": []}
    g_del = {"imagenet_gcampp": [], "aligned_gcam": [], "aligned_gcampp": []}
    g_ins = {"imagenet_gcampp": [], "aligned_gcam": [], "aligned_gcampp": []}

    for dom in DOMAINS:
        saved_probe = load_probe(dom)
        is_exact = saved_probe["feature_mode"] in ("fusion", "convnext")
        probe = saved_probe if is_exact else fit_aux_convnext_probe(rows, feat_model, dom, device, per_class=40)
        wrapper = AlignedDomainWrapper(feat_model, probe).eval().to(device)
        d_st = {
            "head_type": f"exact saved ({saved_probe['feature_mode']}_{saved_probe['model_kind']})" if is_exact else "aux convnext_linear (40/cls train; saved head is CLIP-only)",
            "del_auc": {k: [] for k in agg_del},
            "ins_auc": {k: [] for k in agg_ins},
            "rho": [],
            "iou": [],
            "cbr_im": [],
            "cbr_al": [],
        }
        for pos, row_idx in enumerate(samples_by_dom[dom]):
            r = rows[row_idx]
            pil_rgb = load_rgb(PROJECT_ROOT / r["path"])
            img_u8 = np.asarray(CROP_VIS_TF(pil_rgb), dtype=np.uint8)
            img_f = img_u8.astype(np.float32) / 255.0
            inp_t = TRANSFORM(pil_rgb).unsqueeze(0).to(device)
            if probe["feature_mode"] == "fusion":
                wrapper.set_clip_vec(clip_all[row_idx])
            with torch.no_grad():
                dom_pred = int(wrapper(inp_t)[0].argmax().item())
                im_pred = int(imnet_model(inp_t)[0].argmax().item())
            cam_im = compute_cam(GradCAMPlusPlus, imnet_model, imnet_layer, inp_t, im_pred)
            cam_gc = compute_cam(GradCAM, wrapper, feat_layer, inp_t, dom_pred)
            cam_pp = compute_cam(GradCAMPlusPlus, wrapper, feat_layer, inp_t, dom_pred)
            cam_rd = rng.random(cam_im.shape).astype(np.float32)
            for mk, hm in (("imagenet_gcampp", cam_im), ("aligned_gcam", cam_gc), ("aligned_gcampp", cam_pp), ("random", cam_rd)):
                dc, ic, da, ia = deletion_insertion_curves(wrapper, img_u8, hm, dom_pred, device, n_steps=9)
                d_st["del_auc"][mk].append(da)
                d_st["ins_auc"][mk].append(ia)
                agg_del[mk].append(da)
                agg_ins[mk].append(ia)
                if mk in g_del:
                    g_del[mk].append(dc)
                    g_ins[mk].append(ic)
            rho = float(spearmanr(cam_im.reshape(-1), cam_pp.reshape(-1)).statistic)
            iou = iou_top_pct(cam_im, cam_pp, 0.25)
            d_st["rho"].append(0.0 if np.isnan(rho) else rho)
            d_st["iou"].append(iou)
            d_st["cbr_im"].append(center_border_ratio(cam_im))
            d_st["cbr_al"].append(center_border_ratio(cam_pp))
            if pos == 0:
                vis_rows.append((
                    dom.title(),
                    f"True: {r['label']} | Pred: {probe['classes'][dom_pred]}",
                    img_u8,
                    show_cam_on_image(img_f, cam_im, use_rgb=True, image_weight=0.52),
                    show_cam_on_image(img_f, cam_gc, use_rgb=True, image_weight=0.52),
                    show_cam_on_image(img_f, cam_pp, use_rgb=True, image_weight=0.52),
                    {"rho": 0.0 if np.isnan(rho) else rho, "iou": iou},
                ))
        metrics_out["domains"][dom] = {
            "head_type": d_st["head_type"],
            "mean_del_auc": {k: round(float(np.mean(v)), 4) for k, v in d_st["del_auc"].items()},
            "mean_ins_auc": {k: round(float(np.mean(v)), 4) for k, v in d_st["ins_auc"].items()},
            "mean_spearman_imnet_vs_aligned": round(float(np.mean(d_st["rho"])), 4),
            "mean_iou25_imnet_vs_aligned": round(float(np.mean(d_st["iou"])), 4),
            "mean_cbr_imnet": round(float(np.mean(d_st["cbr_im"])), 4),
            "mean_cbr_aligned": round(float(np.mean(d_st["cbr_al"])), 4),
        }
        print(f"  {dom:8s}: Del IMNet={metrics_out['domains'][dom]['mean_del_auc']['imagenet_gcampp']:.3f} AlGC={metrics_out['domains'][dom]['mean_del_auc']['aligned_gcam']:.3f} AlGC++={metrics_out['domains'][dom]['mean_del_auc']['aligned_gcampp']:.3f} | Ins IMNet={metrics_out['domains'][dom]['mean_ins_auc']['imagenet_gcampp']:.3f} AlGC++={metrics_out['domains'][dom]['mean_ins_auc']['aligned_gcampp']:.3f} | rho={metrics_out['domains'][dom]['mean_spearman_imnet_vs_aligned']:.3f}", flush=True)

    metrics_out["overall"] = {
        "mean_del_auc": {k: round(float(np.mean(v)), 4) for k, v in agg_del.items()},
        "mean_ins_auc": {k: round(float(np.mean(v)), 4) for k, v in agg_ins.items()},
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    save_json(RESULTS_DIR / "e6_metrics.json", metrics_out)

    fig = plt.figure(figsize=(13.2, 10.6), dpi=220, facecolor="white")
    gs = fig.add_gridspec(5, 4, height_ratios=[1, 1, 1, 1, 1.05], hspace=0.34, wspace=0.14)
    titles = ["Original (224×224)", "ImageNet-1K Grad-CAM++\n(Unaligned baseline)", "Aligned Grad-CAM\n(Domain logit)", "Aligned Grad-CAM++\n(Domain logit)"]
    for ri, (dt, cap, orig, oim, ogc, opp, sd) in enumerate(vis_rows):
        for ci, arr in enumerate((orig, oim, ogc, opp)):
            ax = fig.add_subplot(gs[ri, ci])
            ax.imshow(arr)
            ax.set_xticks([])
            ax.set_yticks([])
            if ri == 0:
                ax.set_title(titles[ci], fontsize=10, fontweight="bold", pad=8)
            if ci == 0:
                ax.set_ylabel(f"{dt}\n{cap}", fontsize=8.5, fontweight="bold")
            if ci == 3:
                ax.text(0.03, 0.05, f"ρ={sd['rho']:.2f} | IoU={sd['iou']:.2f}", transform=ax.transAxes, fontsize=7.5, color="white", bbox=dict(boxstyle="round,pad=0.22", facecolor="black", alpha=0.68, edgecolor="none"))
    fracs = np.linspace(0, 100, 9)
    pal = {"imagenet_gcampp": "#E69F00", "aligned_gcam": "#0072B2", "aligned_gcampp": "#009E73"}
    lbls = {"imagenet_gcampp": "ImageNet-1K Grad-CAM++", "aligned_gcam": "Aligned Grad-CAM", "aligned_gcampp": "Aligned Grad-CAM++"}
    ax_d, ax_i = fig.add_subplot(gs[4, 0:2]), fig.add_subplot(gs[4, 2:4])
    for mk in ("imagenet_gcampp", "aligned_gcam", "aligned_gcampp"):
        ax_d.plot(fracs, np.mean(g_del[mk], axis=0), marker="o", markersize=3.5, lw=2.0, color=pal[mk], label=f"{lbls[mk]} (AUC={metrics_out['overall']['mean_del_auc'][mk]:.3f})")
        ax_i.plot(fracs, np.mean(g_ins[mk], axis=0), marker="o", markersize=3.5, lw=2.0, color=pal[mk], label=f"{lbls[mk]} (AUC={metrics_out['overall']['mean_ins_auc'][mk]:.3f})")
    ax_d.set_title("Deletion Faithfulness (↓ lower is better)", fontsize=10, fontweight="bold")
    ax_d.set_xlabel("% top-attributed pixels blurred")
    ax_d.set_ylabel("Target class prob")
    ax_d.grid(alpha=0.25)
    ax_d.legend(fontsize=7.6)
    ax_i.set_title("Insertion Faithfulness (↑ higher is better)", fontsize=10, fontweight="bold")
    ax_i.set_xlabel("% top-attributed pixels revealed")
    ax_i.set_ylabel("Target class prob")
    ax_i.grid(alpha=0.25)
    ax_i.legend(fontsize=7.6)
    fig.suptitle(f"E6: Separate ImageNet-1K Grad-CAM++ vs Classifier-Aligned Attribution (n={metrics_out['n_total']} test images)", fontsize=12.5, fontweight="bold", y=0.985)
    fig.savefig(FIGURES_DIR / "fig7_explainability_alignment.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved fig7_explainability_alignment.png & e6_metrics.json ({metrics_out['overall']['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
