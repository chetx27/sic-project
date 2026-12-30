"""Reusable bidirectional Streamlit UI components for FieldLens."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit.components.v1 as components

_COMPONENTS_ROOT = Path(__file__).resolve().parent

_hero_component = components.declare_component(
    "fieldlens_hero_experience",
    path=str(_COMPONENTS_ROOT / "hero_experience"),
)
_nav_pill_component = components.declare_component(
    "fieldlens_nav_pill",
    path=str(_COMPONENTS_ROOT / "nav_pill"),
)
_studio_canvas_component = components.declare_component(
    "fieldlens_studio_canvas",
    path=str(_COMPONENTS_ROOT / "studio_canvas"),
)
_copy_button_component = components.declare_component(
    "fieldlens_copy_button",
    path=str(_COMPONENTS_ROOT / "copy_button"),
)
_text_flipping_board_component = components.declare_component(
    "fieldlens_text_flipping_board",
    path=str(_COMPONENTS_ROOT / "text_flipping_board"),
)
_text_hover_effect_component = components.declare_component(
    "fieldlens_text_hover_effect",
    path=str(_COMPONENTS_ROOT / "text_hover_effect"),
)
_background_ripple_component = components.declare_component(
    "fieldlens_background_ripple_effect",
    path=str(_COMPONENTS_ROOT / "background_ripple_effect"),
)
_pointer_highlight_component = components.declare_component(
    "fieldlens_pointer_highlight",
    path=str(_COMPONENTS_ROOT / "pointer_highlight"),
)
_globe_component = components.declare_component(
    "fieldlens_globe",
    path=str(_COMPONENTS_ROOT / "globe"),
)


def render_hero_experience(payload: Dict[str, Any], key: str = "fieldlens_hero") -> Optional[Dict[str, Any]]:
    """Render the full-viewport WebGL 3D hero & scroll storytelling experience."""
    val = _hero_component(payload=payload, default=None, key=key)
    return val if isinstance(val, dict) else None


def render_nav_pill(active_page: str, status_label: str = "IDLE", key: str = "fieldlens_nav") -> Optional[Dict[str, Any]]:
    """Render the persistent liquid-glass navigation pill across workspace pages."""
    val = _nav_pill_component(active_page=active_page, status_label=status_label, default=None, key=key)
    return val if isinstance(val, dict) else None


def render_studio_canvas(
    *,
    original_uri: str,
    heatmap_uri: str = "",
    boxes_uri: str = "",
    caption: str = "",
    default_mode: str = "overlay",
    key: str = "fieldlens_canvas",
) -> None:
    """Render the interactive GPU zoom/pan/blend Studio image canvas."""
    _studio_canvas_component(
        original_uri=original_uri,
        heatmap_uri=heatmap_uri,
        boxes_uri=boxes_uri,
        caption=caption,
        default_mode=default_mode,
        default=None,
        key=key,
    )


def render_copy_button(text: str, label: str = "Copy result", key: str = "fieldlens_copy") -> None:
    """Render a one-tap copy-to-clipboard button (works on desktop & mobile)."""
    _copy_button_component(text=text, label=label, default=None, key=key)


def render_text_flipping_board(
    messages: Optional[List[str]] = None,
    *,
    duration: Optional[float] = None,
    interval_ms: int = 6000,
    theme: str = "dark",
    key: str = "fieldlens_flip_board",
) -> None:
    """Render the interactive 6x22 split-flap board (zero-CDN HTML/CSS/JS port)."""
    payload: Dict[str, Any] = {
        "messages": list(messages) if messages else [],
        "interval_ms": int(interval_ms),
        "theme": "light" if theme == "light" else "dark",
    }
    if duration is not None:
        payload["duration"] = float(duration)
    _text_flipping_board_component(default=None, key=key, **payload)


def render_text_hover_effect(
    text: str = "OPTICS",
    *,
    duration: float = 0.0,
    automatic: bool = False,
    theme: str = "dark",
    svg_id: str = "fl-studio-hover-svg",
    key: str = "fieldlens_hover_bg",
) -> None:
    """Attach cursor-tracking Aceternity TextHoverEffect behavior to the Studio SVG backdrop."""
    _text_hover_effect_component(
        text=str(text),
        duration=float(duration),
        automatic=bool(automatic),
        theme="light" if theme == "light" else "dark",
        svg_id=str(svg_id),
        default=None,
        key=key,
    )


def render_background_ripple_effect(
    *,
    rows: int = 8,
    cols: int = 27,
    cell_size: int = 56,
    eyebrow: str = "System Walkthrough · Decision Logic",
    title: str = "From pixels to",
    title_em: str = "honest answers",
    title_suffix: str = ".",
    subtitle: str = (
        'How FieldLens decides between specialist classification, open-world matching, '
        'disagreement warnings, and saying "I am not sure." For benchmark accuracy and dataset audits, open Models.'
    ),
    hint: str = "Click any tile to ripple",
    theme: str = "dark",
    key: str = "fieldlens_ripple",
) -> None:
    """Render the interactive Aceternity BackgroundRippleEffect banner."""
    _background_ripple_component(
        rows=int(rows),
        cols=int(cols),
        cell_size=int(cell_size),
        eyebrow=str(eyebrow),
        title=str(title),
        title_em=str(title_em),
        title_suffix=str(title_suffix),
        subtitle=str(subtitle),
        hint=str(hint),
        theme="light" if theme == "light" else "dark",
        default=None,
        key=key,
    )


def render_pointer_highlight_header(
    *,
    eyebrow: str = "Empirical Lab · Weights & Audits",
    prefix: str = "Measured",
    highlight: str = "signal",
    suffix: str = "vs. shortcuts.",
    subtitle: str = (
        "Quantitative inspection of active weights, real accuracy gaps above trivial baselines, "
        "confidence-gating trade-offs, and manifest provenance."
    ),
    theme: str = "dark",
    key: str = "fieldlens_pointer_highlight",
) -> None:
    """Render the Models header with Aceternity PointerHighlight animation."""
    _pointer_highlight_component(
        eyebrow=str(eyebrow),
        prefix=str(prefix),
        highlight=str(highlight),
        suffix=str(suffix),
        subtitle=str(subtitle),
        theme="light" if theme == "light" else "dark",
        default=None,
        key=key,
    )


def render_globe(
    *,
    markers: Optional[List[Dict[str, Any]]] = None,
    arcs: Optional[List[Dict[str, Any]]] = None,
    title: str = "Where our road dataset comes from",
    subtitle: str = (
        "1,500 road-damage images in data/manifest.csv come from six RDD2022 countries. "
        "Drag to rotate or hover a marker."
    ),
    note: str = "Approximate country centers for RDD2022 provenance — not live user traffic or deployment telemetry.",
    theme: str = "dark",
    key: str = "fieldlens_globe",
) -> None:
    """Render the interactive zero-CDN 3D dataset provenance Globe."""
    _globe_component(
        markers=markers if markers is not None else [],
        arcs=arcs if arcs is not None else [],
        title=str(title),
        subtitle=str(subtitle),
        note=str(note),
        theme="light" if theme == "light" else "dark",
        default=None,
        key=key,
    )
