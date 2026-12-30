"""Reusable bidirectional Streamlit UI components for FieldLens."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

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
