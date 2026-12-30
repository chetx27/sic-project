"""Smart Reference Matching — reuses existing train-only retrieval index & history.

Does NOT create a separate database and does NOT save user images automatically.
Clearly distinguishes visual cosine similarity from confirmed class identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from history_store import list_predictions

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ReferenceMatch:
    path: str
    domain: str
    label: str
    source: str
    similarity: float
    exists_locally: bool
    is_approved_history: bool = False


def match_approved_references(
    neighbors: Optional[list],
    *,
    domain_filter: str = "all",
    min_similarity: float = 0.0,
    top_k: int = 5,
    include_approved_history_labels: bool = True,
) -> Tuple[List[ReferenceMatch], List[str]]:
    """Filter existing retrieval neighbors and cross-reference approved human labels (read-only)."""
    matches: List[ReferenceMatch] = []
    if neighbors:
        for nb in neighbors:
            if domain_filter != "all" and str(nb.domain).lower() != domain_filter.lower():
                continue
            if float(nb.similarity) < float(min_similarity):
                continue
            matches.append(
                ReferenceMatch(
                    path=str(nb.path),
                    domain=str(nb.domain),
                    label=str(nb.label).replace("_", " "),
                    source=str(nb.source),
                    similarity=round(float(nb.similarity), 4),
                    exists_locally=bool(getattr(nb, "exists_locally", (PROJECT_ROOT / str(nb.path)).exists())),
                )
            )
            if len(matches) >= top_k:
                break

    # Read-only lookup of human-approved history labels matching the top predicted label
    approved_notes: List[str] = []
    if include_approved_history_labels and matches:
        target_lbl = matches[0].label.lower()
        hist = list_predictions(limit=100)
        for r in hist:
            if r.get("feedback_status") in ("accepted", "corrected", "retrain_candidate"):
                h_lbl = str(r.get("human_label") or r.get("primary_label") or "").lower().replace("_", " ")
                if h_lbl == target_lbl:
                    approved_notes.append(f"#{r['id']} {r['filename']} ({r['feedback_status']})")
                if len(approved_notes) >= 3:
                    break
    return matches, approved_notes


def compute_query_matches(
    query_vec: np.ndarray,
    retrieval_bundle,
    *,
    domain_filter: str = "all",
    top_k: int = 6,
) -> List[ReferenceMatch]:
    """Query the existing train-only retrieval_index.npz directly with optional domain filter."""
    if retrieval_bundle is None:
        return []
    emb, meta = retrieval_bundle
    q = query_vec.astype(np.float32)
    q = q / max(float(np.linalg.norm(q)), 1e-8)
    sims = emb @ q
    paths, domains, labels, sources = meta["paths"], meta["domains"], meta["labels"], meta["sources"]
    idxs = np.argsort(sims)[::-1]
    out: List[ReferenceMatch] = []
    for i in idxs:
        dom = str(domains[int(i)])
        if domain_filter != "all" and dom.lower() != domain_filter.lower():
            continue
        rel = str(paths[int(i)])
        out.append(
            ReferenceMatch(
                path=rel,
                domain=dom,
                label=str(labels[int(i)]).replace("_", " "),
                source=str(sources[int(i)]),
                similarity=round(float(sims[int(i)]), 4),
                exists_locally=(PROJECT_ROOT / rel).exists(),
            )
        )
        if len(out) >= top_k:
            break
    return out
