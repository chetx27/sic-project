"""Hierarchical YAML taxonomy loader and lookup utilities for FieldLens."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TAXONOMY_DIR = PROJECT_ROOT / "configs" / "taxonomy"

VALID_SUPPORT_STATUSES = ("TRAINED", "ZERO-SHOT", "EXPERIMENTAL", "NOT_YET_SUPPORTED")


@dataclass(frozen=True)
class TaxonNode:
    id: str
    domain: str
    canonical_name: str
    parent: Optional[str]
    synonyms: Tuple[str, ...] = field(default_factory=tuple)
    scientific_name: Optional[str] = None
    description: str = ""
    recognition_methods: Tuple[str, ...] = field(default_factory=tuple)
    training_data: str = ""
    support_status: str = "ZERO-SHOT"
    specialist_label: Optional[str] = None
    specialist_domain: Optional[str] = None


class Taxonomy:
    """In-memory hierarchical taxonomy graph loaded from configs/taxonomy/*.yaml."""

    def __init__(self, nodes: Sequence[TaxonNode], domain_meta: Dict[str, Dict[str, str]]) -> None:
        self.nodes: Dict[str, TaxonNode] = {n.id: n for n in nodes}
        self.domain_meta = domain_meta
        self.children: Dict[Optional[str], List[TaxonNode]] = {}
        self.by_specialist: Dict[tuple[str, str], TaxonNode] = {}
        for n in nodes:
            self.children.setdefault(n.parent, []).append(n)
            if n.specialist_domain and n.specialist_label:
                self.by_specialist[(n.specialist_domain.lower(), n.specialist_label.lower())] = n

    def get(self, node_id: str) -> Optional[TaxonNode]:
        return self.nodes.get(node_id)

    def lineage(self, node_id: str) -> List[TaxonNode]:
        """Return root -> node chain (guards against accidental cycles)."""
        chain: List[TaxonNode] = []
        seen = set()
        curr = self.nodes.get(node_id)
        while curr is not None and curr.id not in seen:
            chain.append(curr)
            seen.add(curr.id)
            curr = self.nodes.get(curr.parent) if curr.parent else None
        chain.reverse()
        return chain

    def lineage_text(self, node_id: str) -> str:
        return " → ".join(n.canonical_name for n in self.lineage(node_id))

    def search(
        self,
        query: str = "",
        domain: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[TaxonNode]:
        q = query.strip().lower()
        out: List[TaxonNode] = []
        for n in self.nodes.values():
            if domain and domain != "all" and n.domain != domain:
                continue
            if status and status != "all" and n.support_status != status:
                continue
            if q:
                hay = " ".join(
                    [
                        n.canonical_name,
                        n.description,
                        n.scientific_name or "",
                        " ".join(n.synonyms),
                        n.domain,
                    ]
                ).lower()
                if q not in hay:
                    continue
            out.append(n)
        return sorted(out, key=lambda n: (n.support_status != "TRAINED", n.domain, n.canonical_name))

    def trained_nodes(self) -> List[TaxonNode]:
        return [n for n in self.nodes.values() if n.support_status == "TRAINED"]

    def zero_shot_candidates(self, domain: Optional[str] = None) -> List[TaxonNode]:
        """Return specific nodes that support open-vocabulary recognition (excludes NOT_YET_SUPPORTED)."""
        out: List[TaxonNode] = []
        for n in self.nodes.values():
            if "zero-shot" not in n.recognition_methods:
                continue
            if n.support_status == "NOT_YET_SUPPORTED":
                continue
            if domain and n.domain != domain:
                continue
            if n.parent is None:
                continue
            out.append(n)
        return out

    def branch_roots(self) -> List[TaxonNode]:
        """Return top-level and stable second-level branches for coarse open-world routing."""
        out: List[TaxonNode] = []
        for n in self.nodes.values():
            if "zero-shot" not in n.recognition_methods:
                continue
            if n.support_status in ("NOT_YET_SUPPORTED", "EXPERIMENTAL"):
                continue
            if n.parent is None or (n.parent in self.nodes and self.nodes[n.parent].parent is None):
                out.append(n)
        return out

    def status_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {k: 0 for k in VALID_SUPPORT_STATUSES}
        for n in self.nodes.values():
            counts[n.support_status] = counts.get(n.support_status, 0) + 1
        return counts



def load_taxonomy(taxonomy_dir: Path = TAXONOMY_DIR) -> Taxonomy:
    """Load and validate all taxonomy YAML files."""
    if not taxonomy_dir.exists():
        return Taxonomy([], {})
    nodes: List[TaxonNode] = []
    domain_meta: Dict[str, Dict[str, str]] = {}
    for path in sorted(taxonomy_dir.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        dom = str(raw.get("domain", path.stem))
        domain_meta[dom] = {
            "title": str(raw.get("title", dom.title())),
            "description": str(raw.get("description", "")),
            "source_file": path.name,
        }
        for item in raw.get("nodes", []):
            status = str(item.get("support_status", "ZERO-SHOT")).upper()
            if status not in VALID_SUPPORT_STATUSES:
                raise ValueError(f"Invalid support_status '{status}' in {path.name} for '{item.get('id')}'")
            nodes.append(
                TaxonNode(
                    id=str(item["id"]),
                    domain=dom,
                    canonical_name=str(item["canonical_name"]),
                    parent=str(item["parent"]) if item.get("parent") is not None else None,
                    synonyms=tuple(str(s) for s in item.get("synonyms", [])),
                    scientific_name=str(item["scientific_name"]) if item.get("scientific_name") else None,
                    description=str(item.get("description", "")),
                    recognition_methods=tuple(str(m) for m in item.get("recognition_methods", [])),
                    training_data=str(item.get("training_data", "")),
                    support_status=status,
                    specialist_label=str(item["specialist_label"]) if item.get("specialist_label") else None,
                    specialist_domain=str(item["specialist_domain"]) if item.get("specialist_domain") else None,
                )
            )
    return Taxonomy(nodes, domain_meta)


def resolve_preview_image(node: TaxonNode, project_root: Path = PROJECT_ROOT) -> Optional[Path]:
    """Return a real dataset sample preview ONLY for trained classes that actually have one."""
    if node.specialist_domain and node.specialist_label:
        p = project_root / "samples" / "classes" / node.specialist_domain / f"{node.specialist_label}.jpg"
        if p.exists():
            return p
    return None
