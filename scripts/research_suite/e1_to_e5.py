"""FieldLens reproducible research experiments E1-E5 (optimized for 6.7 GB AMD MPS).

Uses cached OpenCLIP ViT-B-32 embeddings for all 10,499 images + targeted
ConvNeXt-Base (224px) extraction for exact production animals/roads val+test
reproduction (1,941 imgs), plus dual-VLM ViT-L-14 (bs=8) on 200 test images,
and balanced E4 corruption robustness (n=50/domain = 200 test images x 11
conditions) evaluated with the exact saved models/classifiers/*.npz weights.
"""

from __future__ import annotations

import io
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

SUITE_DIR = Path(__file__).resolve().parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from common import (  # noqa: E402
    CACHE_DIR,
    CLIP_ALT_BACKBONE,
    CLIP_ALT_PRETRAINED,
    CLIP_BACKBONE,
    CLIP_PRETRAINED,
    CNX_BACKBONE,
    CNX_SIZE,
    DOMAINS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PROJECT_ROOT,
    RESULTS_DIR,
    SEED,
    bootstrap_ci,
    compute_calibration_metrics,
    compute_ood_metrics,
    ensure_dirs,
    get_device,
    get_probe_features,
    l2_norm,
    load_manifest,
    load_probe,
    load_rgb,
    probe_logits,
    save_json,
    set_seed,
    softmax,
)


def extract_or_load_research_embeddings(rows: List[Dict[str, str]], manifest_sha: str, device: str) -> Dict[str, Any]:
    ensure_dirs()
    tag = manifest_sha[:12]
    clip_path = CACHE_DIR / f"clip_{CLIP_BACKBONE}_{tag}.npz"
    assert clip_path.exists(), f"Expected cached CLIP B-32 embeddings at {clip_path}"
    clip_all = np.load(clip_path)["embeddings"].astype(np.float32)
    print(f"[cache] CLIP ViT-B-32 all: {clip_all.shape}")

    # Exact ConvNeXt-Base embeddings for ALL animals/roads val+test (1,941 imgs)
    # + crops/fruits test (587 imgs) = 2,528 imgs -> ALL 1,557 test imgs have ConvNeXt too!
    cnx_sub_path = CACHE_DIR / f"cnx_vt_subset_{tag}.npz"
    target_indices = [
        i
        for i, r in enumerate(rows)
        if (r["domain"] in ("animals", "roads") and r["split"] in ("validation", "test"))
        or (r["domain"] in ("crops", "fruits") and r["split"] == "test")
    ]
    if cnx_sub_path.exists():
        z = np.load(cnx_sub_path)
        cnx_idx = z["indices"].astype(np.int64)
        cnx_mat = z["embeddings"].astype(np.float32)
        print(f"[cache] ConvNeXt-Base val/test subset: {cnx_mat.shape}")
    else:
        import timm
        from torchvision import transforms

        print(f"[extract] ConvNeXt-Base ({CNX_SIZE}px) subset ({len(target_indices)} imgs, bs=16) on {device}...")
        model = timm.create_model(CNX_BACKBONE, pretrained=True, num_classes=0).eval().to(device)
        tf = transforms.Compose(
            [
                transforms.Resize(int(round(CNX_SIZE / 0.875)), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(CNX_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        chunks = []
        t0 = time.perf_counter()
        bs = 16
        for s in range(0, len(target_indices), bs):
            bidx = target_indices[s : s + bs]
            batch = torch.stack([tf(load_rgb(PROJECT_ROOT / rows[i]["path"])) for i in bidx]).to(device)
            with torch.no_grad():
                f = model(batch)
                f = f / f.norm(dim=-1, keepdim=True)
            chunks.append(f.cpu().numpy().astype(np.float32))
            done = min(s + bs, len(target_indices))
            if done % 256 == 0 or done == len(target_indices):
                print(f"  ConvNeXt {done}/{len(target_indices)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        cnx_idx = np.array(target_indices, dtype=np.int64)
        cnx_mat = np.concatenate(chunks, axis=0)
        np.savez_compressed(cnx_sub_path, indices=cnx_idx, embeddings=cnx_mat)
        del model
        if device == "mps":
            torch.mps.empty_cache()

    cnx_lookup = {int(row_i): pos for pos, row_i in enumerate(cnx_idx)}
    return {"clip": clip_all, "cnx_mat": cnx_mat, "cnx_lookup": cnx_lookup, "cnx_indices": cnx_idx}


def get_cnx_rows(emb: Dict[str, Any], idxs: List[int]) -> np.ndarray:
    return emb["cnx_mat"][[emb["cnx_lookup"][int(i)] for i in idxs]]


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    rows = np.arange(len(val_y))
    for t in np.linspace(0.2, 5.0, 97):
        p = softmax(val_logits, float(t))
        nll = float(-np.mean(np.log(np.clip(p[rows, val_y], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return round(best_t, 4)


def fit_vector_scaling(val_logits: np.ndarray, val_y: np.ndarray, l2_reg: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    k = val_logits.shape[1]
    rows = np.arange(len(val_y))

    def loss_fn(params: np.ndarray) -> float:
        a, b = params[:k], params[k:]
        z = val_logits * a + b
        z = z - z.max(axis=1, keepdims=True)
        lse = np.log(np.sum(np.exp(z), axis=1))
        return float(-np.mean(z[rows, val_y] - lse)) + l2_reg * float(np.sum((a - 1.0) ** 2) + np.sum(b**2))

    res = minimize(loss_fn, np.concatenate([np.ones(k), np.zeros(k)]), method="L-BFGS-B")
    return res.x[:k], res.x[k:]


def fit_dirichlet_calibrator(val_probs: np.ndarray, val_y: np.ndarray, C: float = 1.0) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=2000, random_state=SEED).fit(np.log(np.clip(val_probs, 1e-12, 1.0)), val_y)


def fit_isotonic_ovr(val_probs: np.ndarray, val_y: np.ndarray, n_classes: int) -> List[IsotonicRegression]:
    regs = []
    for c in range(n_classes):
        ir = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
        ir.fit(val_probs[:, c], (val_y == c).astype(np.float64))
        regs.append(ir)
    return regs


def apply_isotonic_ovr(probs: np.ndarray, regs: List[IsotonicRegression]) -> np.ndarray:
    out = np.clip(np.column_stack([r.predict(probs[:, c]) for c, r in enumerate(regs)]), 1e-6, None)
    return out / out.sum(axis=1, keepdims=True)


def split_conformal(val_probs: np.ndarray, val_y: np.ndarray, test_probs: np.ndarray, alpha: float = 0.10) -> Dict[str, Any]:
    n = len(val_y)
    val_scores = 1.0 - val_probs[np.arange(n), val_y]
    q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    q_hat = float(np.quantile(val_scores, q_level, method="higher"))
    sets = (1.0 - test_probs) <= q_hat
    empty = sets.sum(axis=1) == 0
    if empty.any():
        sets[empty, test_probs[empty].argmax(axis=1)] = True
    return {"q_hat": round(q_hat, 4), "alpha": alpha, "sets": sets}


def normalized_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return (-np.sum(p * np.log(p), axis=1)) / max(np.log(probs.shape[1]), 1e-8)


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0)
    q = np.clip(q, 1e-12, 1.0)
    m = 0.5 * (p + q)
    return np.clip(0.5 * (np.sum(p * np.log(p / m), axis=1) + np.sum(q * np.log(q / m), axis=1)) / np.log(2.0), 0.0, 1.0)


def fit_centroid_and_mahalanobis(x_tr: np.ndarray, y_tr: np.ndarray, n_classes: int, shrink: float = 0.10):
    xn = l2_norm(x_tr).astype(np.float64)
    d = xn.shape[1]
    centroids = np.zeros((n_classes, d), dtype=np.float64)
    centered = []
    for c in range(n_classes):
        xc = xn[y_tr == c]
        mu = xc.mean(axis=0)
        centroids[c] = mu / max(np.linalg.norm(mu), 1e-8)
        centered.append(xc - xc.mean(axis=0))
    cov_raw = np.vstack(centered)
    cov = np.cov(cov_raw, rowvar=False)
    diag_mean = np.trace(cov) / d
    prec = np.linalg.inv((1.0 - shrink) * cov + shrink * diag_mean * np.eye(d))
    return centroids, prec


def score_centroid_dist(x: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    return 1.0 - np.max(l2_norm(x).astype(np.float64) @ centroids.T, axis=1)


def score_mahalanobis(x: np.ndarray, centroids: np.ndarray, prec: np.ndarray) -> np.ndarray:
    xn = l2_norm(x).astype(np.float64)
    dists = []
    for c in range(len(centroids)):
        diff = xn - centroids[c]
        dists.append(np.sum((diff @ prec) * diff, axis=1))
    return np.sqrt(np.clip(np.min(np.stack(dists, axis=1), axis=1), 0.0, None))


def score_knn_dist(x_eval: np.ndarray, x_tr: np.ndarray, k: int = 10) -> np.ndarray:
    sims = l2_norm(x_eval).astype(np.float32) @ l2_norm(x_tr).astype(np.float32).T
    ke = min(k, sims.shape[1])
    return 1.0 - np.partition(sims, -ke, axis=1)[:, -ke:].mean(axis=1)


def zscore_combine(
    val_id_sigs: Dict[str, np.ndarray],
    id_sigs: Dict[str, np.ndarray],
    ood_sigs: Dict[str, np.ndarray],
    keys: Tuple[str, ...],
) -> Tuple[np.ndarray, np.ndarray]:
    id_sum = np.zeros(len(id_sigs[keys[0]]), dtype=np.float64)
    ood_sum = np.zeros(len(ood_sigs[keys[0]]), dtype=np.float64)
    for k in keys:
        mu = float(val_id_sigs[k].mean())
        sd = float(max(val_id_sigs[k].std(), 1e-6))
        id_sum += (id_sigs[k] - mu) / sd
        ood_sum += (ood_sigs[k] - mu) / sd
    return id_sum / len(keys), ood_sum / len(keys)


def corrupt_image(img: Image.Image, kind: str, severity: int) -> Image.Image:
    if kind == "clean":
        return img
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=1.5 if severity == 1 else 3.0))
    if kind == "low_light":
        return ImageEnhance.Brightness(img).enhance(0.50 if severity == 1 else 0.25)
    if kind == "high_bright":
        return ImageEnhance.Brightness(img).enhance(1.50 if severity == 1 else 2.00)
    if kind == "jpeg":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=30 if severity == 1 else 10)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "resolution":
        sz = 64 if severity == 1 else 32
        return img.resize((sz, sz), Image.BICUBIC).resize(img.size, Image.BICUBIC)
    raise ValueError(f"Unknown corruption: {kind}")


def encode_clip_texts(texts: List[str], backbone: str, pretrained: str, device: str) -> np.ndarray:
    import open_clip

    m, _, _ = open_clip.create_model_and_transforms(backbone, pretrained=pretrained)
    m.eval().to(device)
    tok = open_clip.get_tokenizer(backbone)
    with torch.no_grad():
        t = m.encode_text(tok(texts).to(device))
        t = (t / t.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)
    del m
    if device == "mps":
        torch.mps.empty_cache()
    return t


def run_e1_baselines(rows: List[Dict[str, str]], emb: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== E1: Auditing & Reproducing Existing Baselines + Unified 19-Class ===")
    saved = json.loads((PROJECT_ROOT / "data" / "trained_model_metrics.json").read_text(encoding="utf-8"))
    clip_all = emb["clip"]
    out: Dict[str, Any] = {"domains": {}, "router": {}, "unified_19class": {}}

    # Router
    rp = load_probe("router")
    te_idx = [i for i, r in enumerate(rows) if r["split"] == "test"]
    rmap = {c: k for k, c in enumerate(rp["classes"])}
    y_r = np.array([rmap[rows[i]["domain"]] for i in te_idx], dtype=np.int64)
    r_probs = softmax(probe_logits(l2_norm(clip_all[te_idx]), rp), rp["temperature"])
    r_pred = r_probs.argmax(axis=1)
    r_cal = compute_calibration_metrics(r_probs, y_r)
    out["router"] = {
        "reproduced_test_acc": round(float(accuracy_score(y_r, r_pred)), 4),
        "reproduced_macro_f1": round(float(f1_score(y_r, r_pred, average="macro")), 4),
        "saved_test_acc": saved["router"]["test_accuracy"],
        "ece_10": r_cal["ece_10"],
        "brier": r_cal["brier"],
        "n_test": len(te_idx),
    }
    print(f"  Router: repro={out['router']['reproduced_test_acc']} saved={out['router']['saved_test_acc']}")

    unified_classes = []
    class_to_global: Dict[Tuple[str, str], int] = {}
    spec_correct = 0

    for dom in DOMAINS:
        probe = load_probe(dom)
        cmap = {c: k for k, c in enumerate(probe["classes"])}
        for c in probe["classes"]:
            class_to_global[(dom, c)] = len(unified_classes)
            unified_classes.append(f"{dom}/{c}")
        d_te = [i for i, r in enumerate(rows) if r["domain"] == dom and r["split"] == "test"]
        y_te = np.array([cmap[rows[i]["label"]] for i in d_te], dtype=np.int64)
        c_te = clip_all[d_te]
        n_te = get_cnx_rows(emb, d_te) if probe["feature_mode"] in ("fusion", "convnext") else np.zeros((len(d_te), 1), dtype=np.float32)
        x_te = get_probe_features(c_te, n_te, probe["feature_mode"])
        probs = softmax(probe_logits(x_te, probe), probe["temperature"])
        preds = probs.argmax(axis=1)
        acc = float(accuracy_score(y_te, preds))
        mf1 = float(f1_score(y_te, preds, average="macro"))
        cal = compute_calibration_metrics(probs, y_te)
        prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(y_te, preds, labels=list(range(len(probe["classes"]))), zero_division=0)
        cm = confusion_matrix(y_te, preds, labels=list(range(len(probe["classes"])))).tolist()
        sd = saved["domains"][dom]
        spec_correct += int((preds == y_te).sum())

        out["domains"][dom] = {
            "artifact": f"models/classifiers/{dom}.npz",
            "winner": sd["winner"],
            "feature_mode": probe["feature_mode"],
            "model_kind": probe["model_kind"],
            "temperature": round(probe["temperature"], 4),
            "n_test": len(d_te),
            "reproduced_test_acc": round(acc, 4),
            "reproduced_test_acc_ci95": bootstrap_ci((preds == y_te).astype(float)),
            "reproduced_macro_f1": round(mf1, 4),
            "saved_test_acc": sd["test_accuracy"],
            "saved_macro_f1": sd["test_macro_f1"],
            "delta_acc": round(acc - float(sd["test_accuracy"]), 4),
            "ece_10": cal["ece_10"],
            "ece_15": cal["ece_15"],
            "brier": cal["brier"],
            "nll": cal["nll"],
            "classes": probe["classes"],
            "per_class": [
                {"class": probe["classes"][k], "precision": round(float(prec_c[k]), 4), "recall": round(float(rec_c[k]), 4), "f1": round(float(f1_c[k]), 4), "support": int(sup_c[k])}
                for k in range(len(probe["classes"]))
            ],
            "confusion_matrix": cm,
            "shortcut_baselines": sd.get("shortcut_baselines", {}),
        }
        print(f"  {dom:8s}: repro={acc:.4f} (saved={sd['test_accuracy']}) delta={acc - float(sd['test_accuracy']):+.4f} F1={mf1:.4f} ECE10={cal['ece_10']:.4f}")

    # Unified 19-class CLIP-linear head (all 7,400 train -> 1,542 val -> 1,557 test)
    tr_idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
    va_idx = [i for i, r in enumerate(rows) if r["split"] == "validation"]
    y_tr = np.array([class_to_global[(rows[i]["domain"], rows[i]["label"])] for i in tr_idx], dtype=np.int64)
    y_va = np.array([class_to_global[(rows[i]["domain"], rows[i]["label"])] for i in va_idx], dtype=np.int64)
    y_te19 = np.array([class_to_global[(rows[i]["domain"], rows[i]["label"])] for i in te_idx], dtype=np.int64)

    x_clip = l2_norm(clip_all)
    best_c, best_vf1, best_clf = 1.0, -1.0, None
    for c in (0.2, 0.5, 1.0, 2.0, 5.0):
        clf = LogisticRegression(C=c, max_iter=2500, class_weight="balanced", random_state=SEED).fit(x_clip[tr_idx], y_tr)
        vf1 = float(f1_score(y_va, clf.predict(x_clip[va_idx]), average="macro"))
        if vf1 > best_vf1:
            best_vf1, best_c, best_clf = vf1, c, clf
    assert best_clf is not None
    t19 = fit_temperature(best_clf.decision_function(x_clip[va_idx]), y_va)
    p19 = softmax(best_clf.decision_function(x_clip[te_idx]), t19)
    pr19 = p19.argmax(axis=1)
    cal19 = compute_calibration_metrics(p19, y_te19)
    dom_bd = {d: round(float(accuracy_score(y_te19[np.array([rows[i]["domain"] == d for i in te_idx])], pr19[np.array([rows[i]["domain"] == d for i in te_idx])])), 4) for d in DOMAINS}
    out["unified_19class"]["unified_clip_linear"] = {
        "best_C": best_c,
        "temperature": t19,
        "overall_test_acc": round(float(accuracy_score(y_te19, pr19)), 4),
        "overall_macro_f1": round(float(f1_score(y_te19, pr19, average="macro")), 4),
        "ece_10": cal19["ece_10"],
        "ece_15": cal19["ece_15"],
        "brier": cal19["brier"],
        "per_domain_acc": dom_bd,
    }
    print(f"  Unified 19-cls CLIP linear: acc={out['unified_19class']['unified_clip_linear']['overall_test_acc']:.4f} F1={out['unified_19class']['unified_clip_linear']['overall_macro_f1']:.4f}")

    # End-to-end routed system (exact saved router + specialists)
    routed_preds = []
    for pos, i in enumerate(te_idx):
        pred_dom = rp["classes"][int(r_pred[pos])]
        dp = load_probe(pred_dom)
        c_row = clip_all[i : i + 1]
        n_row = get_cnx_rows(emb, [i]) if dp["feature_mode"] in ("fusion", "convnext") else np.zeros((1, 1), dtype=np.float32)
        xd = get_probe_features(c_row, n_row, dp["feature_mode"])
        lp = int(probe_logits(xd, dp).argmax(axis=1)[0])
        routed_preds.append(class_to_global[(pred_dom, dp["classes"][lp])])
    routed_arr = np.array(routed_preds, dtype=np.int64)
    out["routed_system_19class"] = {
        "overall_test_acc": round(float(accuracy_score(y_te19, routed_arr)), 4),
        "overall_macro_f1": round(float(f1_score(y_te19, routed_arr, average="macro")), 4),
        "oracle_specialist_acc": round(spec_correct / len(te_idx), 4),
    }
    print(f"  Routed 19-cls system: acc={out['routed_system_19class']['overall_test_acc']:.4f} F1={out['routed_system_19class']['overall_macro_f1']:.4f}")
    return out


def run_e2_unknown_detection(rows: List[Dict[str, str]], emb: Dict[str, Any], device: str) -> Dict[str, Any]:
    print("\n=== E2: Unknown-Object / Open-Set Detection (CLIP B-32 10,499 + Saved Fusion Heads + Dual-VLM) ===")
    clip_all = l2_norm(emb["clip"])
    signals = ("msp", "entropy", "energy", "centroid", "mahalanobis", "knn10", "disagreement_zs", "combined_dist_conf", "combined_all")
    out: Dict[str, Any] = {"protocol_a_lodo": {}, "protocol_b_lco_animals": {}, "protocol_c_cross_vlm_and_synthetic": {}}

    # Precompute zero-shot text prototypes for ALL 19 classes (independent scoring mechanism for disagreement!)
    all_pairs = sorted({(r["domain"], r["label"]) for r in rows})
    zs_prompts = [f"a photograph of a {lbl.replace('_', ' ').lower()}" for _, lbl in all_pairs]
    zs_text_all = encode_clip_texts(zs_prompts, CLIP_BACKBONE, CLIP_PRETRAINED, device)
    pair_to_zs_idx = {p: i for i, p in enumerate(all_pairs)}

    def _run_ood_fold(tr_idx, va_idx, id_te_idx, ood_te_idx, classes, y_fn):
        cmap = {c: k for k, c in enumerate(classes)}
        y_tr = np.array([cmap[y_fn(rows[i])] for i in tr_idx], dtype=np.int64)
        y_va = np.array([cmap[y_fn(rows[i])] for i in va_idx], dtype=np.int64)
        x_tr, x_va, x_id, x_oo = clip_all[tr_idx], clip_all[va_idx], clip_all[id_te_idx], clip_all[ood_te_idx]

        clf = LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced", random_state=SEED).fit(x_tr, y_tr)

        def _lg(x):
            z = clf.decision_function(x)
            return np.stack([-z / 2.0, z / 2.0], axis=1) if z.ndim == 1 else z

        temp = fit_temperature(_lg(x_va), y_va)
        cent, prec = fit_centroid_and_mahalanobis(x_tr, y_tr, len(classes))
        zs_mat = zs_text_all[[pair_to_zs_idx[c] if isinstance(c, tuple) else pair_to_zs_idx[("animals", c)] for c in classes]]

        def _sigs(x):
            lg = _lg(x)
            p = softmax(lg, temp)
            p_zs = softmax((x @ zs_mat.T) * 20.0, 1.0)
            return {
                "msp": 1.0 - p.max(axis=1),
                "entropy": normalized_entropy(p),
                "energy": -temp * logsumexp(lg / max(temp, 1e-6), axis=1),
                "centroid": score_centroid_dist(x, cent),
                "mahalanobis": score_mahalanobis(x, cent, prec),
                "knn10": score_knn_dist(x, x_tr, k=10),
                "disagreement_zs": js_divergence(p, p_zs),
            }

        s_va, s_id, s_oo = _sigs(x_va), _sigs(x_id), _sigs(x_oo)
        s_id["combined_dist_conf"], s_oo["combined_dist_conf"] = zscore_combine(s_va, s_id, s_oo, ("centroid", "msp", "energy"))
        s_id["combined_all"], s_oo["combined_all"] = zscore_combine(s_va, s_id, s_oo, ("msp", "energy", "centroid", "mahalanobis", "knn10", "disagreement_zs"))
        fold_m = {sk: compute_ood_metrics(s_id[sk], s_oo[sk], n_boot=300, seed=SEED) for sk in signals}
        return temp, fold_m

    # Protocol A: Leave-One-Domain-Out (4 folds)
    lodo_agg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ood_dom in DOMAINS:
        id_doms = [d for d in DOMAINS if d != ood_dom]
        tr_idx = [i for i, r in enumerate(rows) if r["domain"] in id_doms and r["split"] == "train"]
        va_idx = [i for i, r in enumerate(rows) if r["domain"] in id_doms and r["split"] == "validation"]
        id_te_idx = [i for i, r in enumerate(rows) if r["domain"] in id_doms and r["split"] == "test"]
        ood_te_idx = [i for i, r in enumerate(rows) if r["domain"] == ood_dom and r["split"] == "test"]
        classes = sorted({(rows[i]["domain"], rows[i]["label"]) for i in tr_idx})
        temp, fm = _run_ood_fold(tr_idx, va_idx, id_te_idx, ood_te_idx, classes, lambda r: (r["domain"], r["label"]))
        for sk in signals:
            lodo_agg[sk].append(fm[sk])
        out["protocol_a_lodo"][ood_dom] = {"n_id_test": len(id_te_idx), "n_ood_test": len(ood_te_idx), "temperature": temp, "signals": fm}
        print(f"  LODO {ood_dom:8s}: MSP={fm['msp']['auroc']:.3f} cent={fm['centroid']['auroc']:.3f} maha={fm['mahalanobis']['auroc']:.3f} kNN={fm['knn10']['auroc']:.3f} JS={fm['disagreement_zs']['auroc']:.3f} ALL={fm['combined_all']['auroc']:.3f} (FPR95={fm['combined_all']['fpr95']:.3f})")

    out["protocol_a_lodo_mean"] = {
        sk: {
            "mean_auroc": round(float(np.mean([x["auroc"] for x in v])), 4),
            "mean_fpr95": round(float(np.mean([x["fpr95"] for x in v])), 4),
            "mean_aupr_ood": round(float(np.mean([x["aupr_ood"] for x in v])), 4),
            "mean_far_at_95id": round(float(np.mean([x["far_at_95id"] for x in v])), 4),
        }
        for sk, v in lodo_agg.items()
    }

    # Protocol B: Leave-Classes-Out Animals (Near-OOD, 3 folds)
    animal_classes = sorted({r["label"] for r in rows if r["domain"] == "animals"})
    lco_folds = [
        ("fold1_e_sp_b", ["Elephant", "Spider", "Butterfly"]),
        ("fold2_ca_ch_sq", ["Cat", "Chicken", "Squirrel"]),
        ("fold3_co_h_sh", ["Cow", "Horse", "Sheep"]),
    ]
    lco_agg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for fname, unseen in lco_folds:
        known = [c for c in animal_classes if c not in unseen]
        tr_idx = [i for i, r in enumerate(rows) if r["domain"] == "animals" and r["label"] in known and r["split"] == "train"]
        va_idx = [i for i, r in enumerate(rows) if r["domain"] == "animals" and r["label"] in known and r["split"] == "validation"]
        id_te_idx = [i for i, r in enumerate(rows) if r["domain"] == "animals" and r["label"] in known and r["split"] == "test"]
        ood_te_idx = [i for i, r in enumerate(rows) if r["domain"] == "animals" and r["label"] in unseen and r["split"] == "test"]
        temp, fm = _run_ood_fold(tr_idx, va_idx, id_te_idx, ood_te_idx, known, lambda r: r["label"])
        for sk in signals:
            lco_agg[sk].append(fm[sk])
        out["protocol_b_lco_animals"][fname] = {"unseen_classes": unseen, "n_id_test": len(id_te_idx), "n_ood_test": len(ood_te_idx), "temperature": temp, "signals": fm}
        print(f"  LCO {fname:14s}: MSP={fm['msp']['auroc']:.3f} cent={fm['centroid']['auroc']:.3f} maha={fm['mahalanobis']['auroc']:.3f} kNN={fm['knn10']['auroc']:.3f} JS={fm['disagreement_zs']['auroc']:.3f} ALL={fm['combined_all']['auroc']:.3f} (FPR95={fm['combined_all']['fpr95']:.3f})")

    out["protocol_b_lco_mean"] = {
        sk: {
            "mean_auroc": round(float(np.mean([x["auroc"] for x in v])), 4),
            "mean_fpr95": round(float(np.mean([x["fpr95"] for x in v])), 4),
            "mean_aupr_ood": round(float(np.mean([x["aupr_ood"] for x in v])), 4),
            "mean_far_at_95id": round(float(np.mean([x["far_at_95id"] for x in v])), 4),
        }
        for sk, v in lco_agg.items()
    }

    # Protocol C: Saved production heads (incl. exact Fusion!) vs cross-domain + 8 synthetic + raw <0.20 gate + dual-VLM
    import open_clip
    import timm
    from torchvision import transforms

    rng = np.random.default_rng(SEED)
    syn_imgs = {
        "solid_black": Image.new("RGB", (256, 256), (0, 0, 0)),
        "solid_white": Image.new("RGB", (256, 256), (255, 255, 255)),
        "gaussian_noise": Image.fromarray(np.clip(rng.normal(128, 55, (256, 256, 3)), 0, 255).astype(np.uint8)),
        "uniform_noise": Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)),
        "stripes_hv": Image.fromarray(np.repeat(((np.arange(256)[:, None] // 8 + np.arange(256)[None, :] // 8) % 2 * 255)[:, :, None], 3, axis=2).astype(np.uint8)),
        "gradient": Image.fromarray(np.stack([np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (256, 1)), np.tile(np.linspace(255, 0, 256, dtype=np.uint8)[:, None], (1, 256)), np.full((256, 256), 120, dtype=np.uint8)], axis=2)),
        "checkerboard": Image.fromarray(np.repeat((((np.arange(256)[:, None] // 16) ^ (np.arange(256)[None, :] // 16)) & 1)[:, :, None] * 255, 3, axis=2).astype(np.uint8)),
        "color_bars": Image.fromarray(np.repeat(np.array([[255, 0, 0], [255, 255, 0], [0, 255, 0], [0, 255, 255], [0, 0, 255], [255, 0, 255], [255, 255, 255], [0, 0, 0]], dtype=np.uint8), 32, axis=0)[None, :, :].repeat(256, axis=0)),
    }
    syn_names = list(syn_imgs.keys())
    dom_prompts = ["a photograph of an animal", "a photograph of a plant leaf or crop", "a photograph of a fruit", "a photograph of a road or street"]

    clip_m, _, clip_pre = open_clip.create_model_and_transforms(CLIP_BACKBONE, pretrained=CLIP_PRETRAINED)
    clip_m.eval().to(device)
    tok_b32 = open_clip.get_tokenizer(CLIP_BACKBONE)
    with torch.no_grad():
        sf = clip_m.encode_image(torch.stack([clip_pre(syn_imgs[k]) for k in syn_names]).to(device))
        syn_clip = (sf / sf.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)
        tp = clip_m.encode_text(tok_b32(dom_prompts).to(device))
        tp = (tp / tp.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)
    del clip_m
    if device == "mps":
        torch.mps.empty_cache()

    cnx_m = timm.create_model(CNX_BACKBONE, pretrained=True, num_classes=0).eval().to(device)
    cnx_tf = transforms.Compose([transforms.Resize(int(round(CNX_SIZE / 0.875)), interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(CNX_SIZE), transforms.ToTensor(), transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])
    with torch.no_grad():
        nf = cnx_m(torch.stack([cnx_tf(syn_imgs[k]) for k in syn_names]).to(device))
        syn_cnx = (nf / nf.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)
    del cnx_m
    if device == "mps":
        torch.mps.empty_cache()

    te_idx = [i for i, r in enumerate(rows) if r["split"] == "test"]
    id_max_cos = np.max(clip_all[te_idx] @ tp.T, axis=1)
    syn_max_cos = np.max(syn_clip @ tp.T, axis=1)
    out["protocol_c_cross_vlm_and_synthetic"]["raw_clip_gate_0_20"] = {
        "id_test_below_0_20_false_reject_rate": round(float(np.mean(id_max_cos < 0.20)), 4),
        "id_test_cos_p05_p50_p95": [round(float(v), 4) for v in np.quantile(id_max_cos, [0.05, 0.50, 0.95])],
        "synthetic_below_0_20_reject_rate": round(float(np.mean(syn_max_cos < 0.20)), 4),
        "synthetic_details": {syn_names[i]: round(float(syn_max_cos[i]), 4) for i in range(len(syn_names))},
        "auroc_id_vs_synthetic": compute_ood_metrics(1.0 - id_max_cos, 1.0 - syn_max_cos, n_boot=200)["auroc"],
    }

    prod_stress = {}
    for dom in DOMAINS:
        probe = load_probe(dom)
        xf_syn = get_probe_features(syn_clip, syn_cnx, probe["feature_mode"])
        p_syn = softmax(probe_logits(xf_syn, probe), probe["temperature"])
        d_syn = score_centroid_dist(xf_syn, probe["centroids"])
        id_idx = [i for i, r in enumerate(rows) if r["split"] == "test" and r["domain"] == dom]
        cr_idx = [i for i, r in enumerate(rows) if r["split"] == "test" and r["domain"] != dom]
        xf_id = get_probe_features(clip_all[id_idx], get_cnx_rows(emb, id_idx), probe["feature_mode"])
        xf_cr = get_probe_features(clip_all[cr_idx], get_cnx_rows(emb, cr_idx), probe["feature_mode"])
        p_id = softmax(probe_logits(xf_id, probe), probe["temperature"])
        p_cr = softmax(probe_logits(xf_cr, probe), probe["temperature"])
        d_id = score_centroid_dist(xf_id, probe["centroids"])
        d_cr = score_centroid_dist(xf_cr, probe["centroids"])

        m_c = compute_ood_metrics(d_id, d_cr, n_boot=200)
        m_p = compute_ood_metrics(1.0 - p_id.max(axis=1), 1.0 - p_cr.max(axis=1), n_boot=200)
        prod_stress[dom] = {
            "ood_max_cos_dist_threshold": round(probe["ood_max_cos_dist"], 4),
            "syn_far_msp_ge_055": round(float(np.mean(p_syn.max(axis=1) >= 0.55)), 4),
            "syn_far_msp_and_centroid": round(float(np.mean((p_syn.max(axis=1) >= 0.55) & (d_syn <= probe["ood_max_cos_dist"]))), 4),
            "cross_domain_far_msp_ge_055": round(float(np.mean(p_cr.max(axis=1) >= 0.55)), 4),
            "cross_domain_far_msp_and_centroid": round(float(np.mean((p_cr.max(axis=1) >= 0.55) & (d_cr <= probe["ood_max_cos_dist"]))), 4),
            "auroc_cross_centroid": m_c["auroc"],
            "auroc_cross_msp": m_p["auroc"],
            "fpr95_cross_centroid": m_c["fpr95"],
            "fpr95_cross_msp": m_p["fpr95"],
        }
        print(f"  Saved {dom:8s} stress: syn_FAR(MSP)={prod_stress[dom]['syn_far_msp_ge_055']:.2f} syn_FAR(+cent)={prod_stress[dom]['syn_far_msp_and_centroid']:.2f} | cross_AUROC(cent)={m_c['auroc']:.3f} vs MSP={m_p['auroc']:.3f}")
    out["protocol_c_cross_vlm_and_synthetic"]["saved_probe_stress"] = prod_stress

    # Dual-VLM check (CLIP B-32 vs CLIP L-14, bs=8 so AMD MPS stays well under 6.7 GB)
    sub_idx = []
    for dom in DOMAINS:
        cand = [i for i, r in enumerate(rows) if r["split"] == "test" and r["domain"] == dom]
        sub_idx.extend(sorted(rng.choice(cand, size=50, replace=False).tolist()))
    print(f"  Encoding Dual-VLM {CLIP_ALT_BACKBONE} on {len(sub_idx)} test imgs (bs=8)...")
    l14_m, _, l14_pre = open_clip.create_model_and_transforms(CLIP_ALT_BACKBONE, pretrained=CLIP_ALT_PRETRAINED)
    l14_m.eval().to(device)
    tok_l14 = open_clip.get_tokenizer(CLIP_ALT_BACKBONE)
    l14_chunks = []
    for s in range(0, len(sub_idx), 8):
        b = torch.stack([l14_pre(load_rgb(PROJECT_ROOT / rows[i]["path"])) for i in sub_idx[s : s + 8]]).to(device)
        with torch.no_grad():
            f = l14_m.encode_image(b)
            f = f / f.norm(dim=-1, keepdim=True)
        l14_chunks.append(f.cpu().numpy().astype(np.float32))
    l14_emb = np.concatenate(l14_chunks, axis=0)
    with torch.no_grad():
        tl = l14_m.encode_text(tok_l14(dom_prompts).to(device))
        tp_l14 = (tl / tl.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)
    del l14_m
    if device == "mps":
        torch.mps.empty_cache()

    b32_dp = softmax((clip_all[sub_idx] @ tp.T) * 20.0)
    l14_dp = softmax((l14_emb @ tp_l14.T) * 20.0)
    y_dom = np.array([DOMAINS.index(rows[i]["domain"]) for i in sub_idx], dtype=np.int64)
    out["protocol_c_cross_vlm_and_synthetic"]["dual_vlm_domain_check"] = {
        "n_images": len(sub_idx),
        "b32_zero_shot_acc": round(float(accuracy_score(y_dom, b32_dp.argmax(axis=1))), 4),
        "l14_zero_shot_acc": round(float(accuracy_score(y_dom, l14_dp.argmax(axis=1))), 4),
        "agreement_rate": round(float(np.mean(b32_dp.argmax(axis=1) == l14_dp.argmax(axis=1))), 4),
        "mean_js_divergence": round(float(js_divergence(b32_dp, l14_dp).mean()), 4),
    }
    print(f"  Dual-VLM (n={len(sub_idx)}): B-32={out['protocol_c_cross_vlm_and_synthetic']['dual_vlm_domain_check']['b32_zero_shot_acc']:.4f} L-14={out['protocol_c_cross_vlm_and_synthetic']['dual_vlm_domain_check']['l14_zero_shot_acc']:.4f} agree={out['protocol_c_cross_vlm_and_synthetic']['dual_vlm_domain_check']['agreement_rate']:.4f}")
    return out


def run_e3_ablation(rows: List[Dict[str, str]], emb: Dict[str, Any], e1: Dict[str, Any], e2: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== E3: Component Ablation Study ===")
    comp_m = json.loads((PROJECT_ROOT / "data" / "model_comparison.json").read_text(encoding="utf-8"))
    # Include both exact 4-domain mean from full-dataset 5-model comparison + CLIP-only raw vs temp
    closed_ablation: Dict[str, Any] = {}
    for label, key in (
        ("full_fusion_mlp_cal", "fusion_mlp"),
        ("full_fusion_linear_cal", "fusion_linear"),
        ("wo_convnext_clip_linear", "clip_linear"),
        ("wo_clip_convnext_linear", "convnext_linear"),
    ):
        f1s = [comp_m["domains"][d][key]["test_macro_f1"] for d in DOMAINS]
        eces = [comp_m["domains"][d][key]["ece_calibrated"] for d in DOMAINS]
        briers = [comp_m["domains"][d][key]["brier"] for d in DOMAINS]
        nlls = [comp_m["domains"][d][key]["nll_calibrated"] for d in DOMAINS]
        closed_ablation[label] = {
            "source": "data/model_comparison.json (10,499 full-split benchmark)",
            "mean_macro_f1": round(float(np.mean(f1s)), 4),
            "mean_ece_15": round(float(np.mean(eces)), 4),
            "mean_brier": round(float(np.mean(briers)), 4),
            "mean_nll": round(float(np.mean(nlls)), 4),
        }
    # Add wo_temperature_scaling row directly from raw vs calibrated of fusion_linear
    closed_ablation["wo_temp_fusion_linear_raw"] = {
        "source": "data/model_comparison.json (raw uncalibrated fusion_linear)",
        "mean_macro_f1": closed_ablation["full_fusion_linear_cal"]["mean_macro_f1"],
        "mean_ece_15": round(float(np.mean([comp_m["domains"][d]["fusion_linear"]["ece_raw"] for d in DOMAINS])), 4),
        "mean_brier": closed_ablation["full_fusion_linear_cal"]["mean_brier"],
        "mean_nll": round(float(np.mean([comp_m["domains"][d]["fusion_linear"]["nll_raw"] for d in DOMAINS])), 4),
    }
    ood_ablation = {
        "combined_all_signals": {"lodo": e2["protocol_a_lodo_mean"]["combined_all"], "lco": e2["protocol_b_lco_mean"]["combined_all"]},
        "wo_disagreement_dist_conf": {"lodo": e2["protocol_a_lodo_mean"]["combined_dist_conf"], "lco": e2["protocol_b_lco_mean"]["combined_dist_conf"]},
        "knn10_only": {"lodo": e2["protocol_a_lodo_mean"]["knn10"], "lco": e2["protocol_b_lco_mean"]["knn10"]},
        "mahalanobis_only": {"lodo": e2["protocol_a_lodo_mean"]["mahalanobis"], "lco": e2["protocol_b_lco_mean"]["mahalanobis"]},
        "centroid_only_current": {"lodo": e2["protocol_a_lodo_mean"]["centroid"], "lco": e2["protocol_b_lco_mean"]["centroid"]},
        "msp_only": {"lodo": e2["protocol_a_lodo_mean"]["msp"], "lco": e2["protocol_b_lco_mean"]["msp"]},
        "energy_only": {"lodo": e2["protocol_a_lodo_mean"]["energy"], "lco": e2["protocol_b_lco_mean"]["energy"]},
        "disagreement_js_only": {"lodo": e2["protocol_a_lodo_mean"]["disagreement_zs"], "lco": e2["protocol_b_lco_mean"]["disagreement_zs"]},
    }
    for k, v in closed_ablation.items():
        print(f"  {k:28s}: F1={v['mean_macro_f1']:.4f} ECE={v['mean_ece_15']:.4f} NLL={v['mean_nll']:.4f}")
    return {"closed_set_ablation": closed_ablation, "router_ablation": {"routed_specialists_19cls": e1["routed_system_19class"], "wo_router_unified_clip": e1["unified_19class"]["unified_clip_linear"]}, "ood_ablation": ood_ablation}


def run_e4_robustness(rows: List[Dict[str, str]], device: str) -> Dict[str, Any]:
    print("\n=== E4: Corruption Robustness (n=50/domain = 200 test imgs x 11 conditions, exact saved .npz heads) ===")
    import open_clip
    import timm
    from torchvision import transforms

    rng = np.random.default_rng(SEED)
    selected: List[Dict[str, str]] = []
    for dom in DOMAINS:
        cand = [r for r in rows if r["domain"] == dom and r["split"] == "test"]
        chosen = sorted(rng.choice(len(cand), size=50, replace=False).tolist())
        selected.extend(cand[k] for k in chosen)

    corruptions = [("clean", 0), ("blur", 1), ("blur", 2), ("low_light", 1), ("low_light", 2), ("high_bright", 1), ("high_bright", 2), ("jpeg", 1), ("jpeg", 2), ("resolution", 1), ("resolution", 2)]
    clean_pils = [load_rgb(PROJECT_ROOT / r["path"]) for r in selected]
    probes = {d: load_probe(d) for d in DOMAINS}
    fusion_mask = np.array([r["domain"] in ("animals", "roads") for r in selected])
    fusion_idxs = np.where(fusion_mask)[0].tolist()

    # Pass 1: CLIP ViT-B-32 across all 11 conditions (200 imgs each)
    clip_m, _, clip_pre = open_clip.create_model_and_transforms(CLIP_BACKBONE, pretrained=CLIP_PRETRAINED)
    clip_m.eval().to(device)
    t0 = time.perf_counter()
    clip_by_cond: Dict[str, np.ndarray] = {}
    for kind, sev in corruptions:
        cname = "clean" if kind == "clean" else f"{kind}_s{sev}"
        imgs = clean_pils if kind == "clean" else [corrupt_image(im, kind, sev) for im in clean_pils]
        chunks = []
        for s in range(0, len(imgs), 50):
            b = torch.stack([clip_pre(im) for im in imgs[s : s + 50]]).to(device)
            with torch.no_grad():
                f = clip_m.encode_image(b)
                f = f / f.norm(dim=-1, keepdim=True)
            chunks.append(f.cpu().numpy().astype(np.float32))
        clip_by_cond[cname] = np.concatenate(chunks, axis=0)
    del clip_m
    if device == "mps":
        torch.mps.empty_cache()
    print(f"  CLIP robustness forwards done in {time.perf_counter()-t0:.1f}s", flush=True)

    # Pass 2: ConvNeXt-Base across animals & roads only (100 imgs x 11 conditions, exact fusion heads!)
    cnx_m = timm.create_model(CNX_BACKBONE, pretrained=True, num_classes=0).eval().to(device)
    cnx_tf = transforms.Compose([transforms.Resize(int(round(CNX_SIZE / 0.875)), interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(CNX_SIZE), transforms.ToTensor(), transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])
    t1 = time.perf_counter()
    cnx_by_cond: Dict[str, np.ndarray] = {}
    for kind, sev in corruptions:
        cname = "clean" if kind == "clean" else f"{kind}_s{sev}"
        sub_pils = [clean_pils[i] if kind == "clean" else corrupt_image(clean_pils[i], kind, sev) for i in fusion_idxs]
        chunks = []
        for s in range(0, len(sub_pils), 16):
            b = torch.stack([cnx_tf(im) for im in sub_pils[s : s + 16]]).to(device)
            with torch.no_grad():
                f = cnx_m(b)
                f = f / f.norm(dim=-1, keepdim=True)
            chunks.append(f.cpu().numpy().astype(np.float32))
        cnx_full = np.zeros((len(selected), 1024), dtype=np.float32)
        cnx_full[fusion_idxs] = np.concatenate(chunks, axis=0)
        cnx_by_cond[cname] = cnx_full
        print(f"  ConvNeXt {cname:15s} done ({time.perf_counter()-t1:.1f}s)", flush=True)
    del cnx_m
    if device == "mps":
        torch.mps.empty_cache()

    results: Dict[str, Any] = {"n_images": len(selected), "n_per_domain": 50, "conditions": {}}
    for kind, sev in corruptions:
        cname = "clean" if kind == "clean" else f"{kind}_s{sev}"
        dom_out = {}
        accs, f1s, confs, eces = [], [], [], []
        for dom in DOMAINS:
            mask = np.array([r["domain"] == dom for r in selected])
            probe = probes[dom]
            cmap = {c: k for k, c in enumerate(probe["classes"])}
            y = np.array([cmap[selected[i]["label"]] for i in np.where(mask)[0]], dtype=np.int64)
            x = get_probe_features(clip_by_cond[cname][mask], cnx_by_cond[cname][mask], probe["feature_mode"])
            probs = softmax(probe_logits(x, probe), probe["temperature"])
            preds = probs.argmax(axis=1)
            acc = float(accuracy_score(y, preds))
            mf1 = float(f1_score(y, preds, average="macro"))
            cal = compute_calibration_metrics(probs, y)
            mc = float(probs.max(axis=1).mean())
            dom_out[dom] = {"accuracy": round(acc, 4), "macro_f1": round(mf1, 4), "mean_conf": round(mc, 4), "ece_10": cal["ece_10"], "brier": cal["brier"]}
            accs.append(acc)
            f1s.append(mf1)
            confs.append(mc)
            eces.append(cal["ece_10"])
        results["conditions"][cname] = {
            "kind": kind,
            "severity": sev,
            "mean_accuracy": round(float(np.mean(accs)), 4),
            "mean_macro_f1": round(float(np.mean(f1s)), 4),
            "mean_confidence": round(float(np.mean(confs)), 4),
            "mean_ece_10": round(float(np.mean(eces)), 4),
            "domains": dom_out,
        }
        print(f"  {cname:15s}: acc={np.mean(accs):.4f} F1={np.mean(f1s):.4f} conf={np.mean(confs):.4f} ECE10={np.mean(eces):.4f}")
    return results


def run_e5_calibration(rows: List[Dict[str, str]], emb: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== E5: Calibration Methods + Split Conformal Prediction (ALL 5 saved .npz models) ===")
    clip_all = emb["clip"]
    out: Dict[str, Any] = {"domains": {}}
    for name in list(DOMAINS) + ["router"]:
        probe = load_probe(name)
        cmap = {c: k for k, c in enumerate(probe["classes"])}
        if name == "router":
            va_idx = [i for i, r in enumerate(rows) if r["split"] == "validation"]
            te_idx = [i for i, r in enumerate(rows) if r["split"] == "test"]
            y_va = np.array([cmap[rows[i]["domain"]] for i in va_idx], dtype=np.int64)
            y_te = np.array([cmap[rows[i]["domain"]] for i in te_idx], dtype=np.int64)
        else:
            va_idx = [i for i, r in enumerate(rows) if r["domain"] == name and r["split"] == "validation"]
            te_idx = [i for i, r in enumerate(rows) if r["domain"] == name and r["split"] == "test"]
            y_va = np.array([cmap[rows[i]["label"]] for i in va_idx], dtype=np.int64)
            y_te = np.array([cmap[rows[i]["label"]] for i in te_idx], dtype=np.int64)

        n_va = get_cnx_rows(emb, va_idx) if probe["feature_mode"] in ("fusion", "convnext") else np.zeros((len(va_idx), 1), dtype=np.float32)
        n_te = get_cnx_rows(emb, te_idx) if probe["feature_mode"] in ("fusion", "convnext") else np.zeros((len(te_idx), 1), dtype=np.float32)
        x_va = get_probe_features(clip_all[va_idx], n_va, probe["feature_mode"])
        x_te = get_probe_features(clip_all[te_idx], n_te, probe["feature_mode"])
        va_lg, te_lg = probe_logits(x_va, probe), probe_logits(x_te, probe)
        n_cls = len(probe["classes"])

        p_raw, p_va_raw = softmax(te_lg, 1.0), softmax(va_lg, 1.0)
        t_opt = fit_temperature(va_lg, y_va)
        p_temp, p_va_temp = softmax(te_lg, t_opt), softmax(va_lg, t_opt)
        a_v, b_v = fit_vector_scaling(va_lg, y_va, l2_reg=0.05)
        p_vec = softmax(te_lg * a_v + b_v, 1.0)
        p_dir = fit_dirichlet_calibrator(p_va_raw, y_va, C=1.0).predict_proba(np.log(np.clip(p_raw, 1e-12, 1.0)))
        p_iso = apply_isotonic_ovr(p_raw, fit_isotonic_ovr(p_va_raw, y_va, n_cls))

        methods = {
            "uncalibrated": compute_calibration_metrics(p_raw, y_te),
            "temperature_scaling": {**compute_calibration_metrics(p_temp, y_te), "T": t_opt},
            "vector_scaling": compute_calibration_metrics(p_vec, y_te),
            "dirichlet": compute_calibration_metrics(p_dir, y_te),
            "isotonic_ovr": compute_calibration_metrics(p_iso, y_te),
        }
        cp = split_conformal(p_va_temp, y_va, p_temp, alpha=0.10)
        cov = float(np.mean(cp["sets"][np.arange(len(y_te)), y_te]))
        avg_sz = float(cp["sets"].sum(axis=1).mean())
        out["domains"][name] = {
            "n_val": len(va_idx),
            "n_test": len(te_idx),
            "saved_temperature": round(probe["temperature"], 4),
            "methods": methods,
            "conformal_90": {"target_coverage": 0.90, "empirical_coverage": round(cov, 4), "avg_set_size": round(avg_sz, 4), "q_hat": cp["q_hat"]},
        }
        print(f"  {name:8s}: raw={methods['uncalibrated']['ece_15']:.4f} T({t_opt:.2f})={methods['temperature_scaling']['ece_15']:.4f} Vec={methods['vector_scaling']['ece_15']:.4f} Dir={methods['dirichlet']['ece_15']:.4f} Iso={methods['isotonic_ovr']['ece_15']:.4f} | CP90 cov={cov:.3f} sz={avg_sz:.2f}")
    return out


def main() -> None:
    set_seed(SEED)
    ensure_dirs()
    device = get_device()
    rows, manifest_sha = load_manifest()
    t_start = time.perf_counter()
    print(f"FieldLens Research Suite E1-E5 | device={device} | n={len(rows)} | manifest={manifest_sha[:12]}", flush=True)

    emb = extract_or_load_research_embeddings(rows, manifest_sha, device)
    e1 = run_e1_baselines(rows, emb)
    e2 = run_e2_unknown_detection(rows, emb, device)
    e3 = run_e3_ablation(rows, emb, e1, e2)
    e5 = run_e5_calibration(rows, emb)
    e4 = run_e4_robustness(rows, device)

    all_out = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "reproducibility": {
            "seed": SEED,
            "device": device,
            "manifest_sha256": manifest_sha,
            "clip_backbone": f"{CLIP_BACKBONE}/{CLIP_PRETRAINED}",
            "clip_alt_backbone": f"{CLIP_ALT_BACKBONE}/{CLIP_ALT_PRETRAINED}",
            "convnext_backbone": CNX_BACKBONE,
            "convnext_size": CNX_SIZE,
            "n_total": len(rows),
            "n_train": sum(1 for r in rows if r["split"] == "train"),
            "n_val": sum(1 for r in rows if r["split"] == "validation"),
            "n_test": sum(1 for r in rows if r["split"] == "test"),
        },
        "e1_baselines": e1,
        "e2_unknown_detection": e2,
        "e3_ablation": e3,
        "e4_robustness": e4,
        "e5_calibration": e5,
    }
    save_json(RESULTS_DIR / "all_metrics.json", all_out)
    print(f"\nDONE! Saved research_results/all_metrics.json in {all_out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
