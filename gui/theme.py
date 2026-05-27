"""
gui/theme.py — Project FORGE visual identity.

All color constants and font definitions live here. Every other module
imports from this file; no inline hex strings anywhere else.

Font loading strategy
---------------------
DSEG7 Classic and JetBrains Mono ship in assets/fonts/.  We attempt to
register them with Tk at startup via a pure-Tcl incantation that works on
Tk 8.6+ (the ``font`` + ``loadfont`` route that tkextrafont uses internally,
minus the scikit-build dependency).  If loading fails for any reason (no
display, older Tk, font file missing), we fall back to system monospace with
zero user impact — the UI is intentionally monospace-only, so the fallback
looks correct.

Call ``apply_dark_theme(root)`` once, right after creating the CTk root.
"""

from __future__ import annotations

import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from typing import Any

import customtkinter as ctk

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent
_ASSETS = _HERE.parent / "assets" / "fonts" / "fonts-DSEG_v046"

_DSEG7_TTF  = _ASSETS / "DSEG7-Classic"  / "DSEG7Classic-Regular.ttf"
_DSEG7B_TTF = _ASSETS / "DSEG7-Classic"  / "DSEG7Classic-Bold.ttf"

# JetBrains Mono isn't bundled; rely on system install or fallback.
_JETBRAINS_FAMILY = "JetBrains Mono"
_DSEG7_FAMILY     = "DSEG7 Classic"
_FALLBACK_MONO    = "monospace"

# ---------------------------------------------------------------------------
# Color constants
# ---------------------------------------------------------------------------

BG_DEEP        = "#1a1612"   # Main window background
BG_PANEL       = "#231d18"   # Panel / card background
BG_ELEVATED    = "#2c241e"   # Buttons, inputs, slightly elevated surfaces
TEXT_PRIMARY   = "#d4a64a"   # Warm amber — primary text and labels
TEXT_SECONDARY = "#a07a35"   # Dimmer amber for secondary information
TEXT_MUTED     = "#5a4830"   # Very dim amber for disabled / footnotes
ACCENT_ACTIVE  = "#7eb368"   # Phosphor green — active / positive states
ACCENT_WARN    = "#8b3a3a"   # Faded burgundy — opponent moves, warnings
ACCENT_INFO    = "#4a6f8a"   # Muted slate blue — informational
GRID_LINE      = "#3a2f25"   # Subtle 1-px dividers

# Board piece colors — brightened from base accents to ensure unambiguous
# visibility against BG_DEEP and BG_ELEVATED.  P2 in particular needs to be
# clearly distinct from the empty-cell BG_ELEVATED.
PIECE_P1       = "#e8b955"   # Brightened amber for Player 1 pieces
PIECE_P2       = "#b04848"   # Brightened burgundy for Player 2 pieces
PIECE_OUTLINE  = "#d4a64a"   # Thin outline drawn around every piece

# Matplotlib-compatible aliases (same values, used by visualizer.py)
MPL_BG        = BG_DEEP
MPL_AXES_BG   = BG_PANEL
MPL_TEXT      = TEXT_PRIMARY
MPL_GRID      = GRID_LINE
MPL_P1_COLOR  = PIECE_P1        # Player 1 pieces
MPL_P2_COLOR  = PIECE_P2        # Player 2 pieces
MPL_POLICY    = ACCENT_ACTIVE   # Policy bar charts
MPL_LOSS      = ACCENT_INFO     # Loss curves

# ---------------------------------------------------------------------------
# Font resolution
# ---------------------------------------------------------------------------

# Resolved at runtime by apply_dark_theme(); before that, hold the preferred
# family name so other modules can reference constants safely.
_dseg7_resolved:    str = _DSEG7_FAMILY
_jetbrains_resolved: str = _JETBRAINS_FAMILY


def _try_load_ttf(tk_root: tk.Tk, ttf_path: Path) -> bool:
    """Attempt to register a TTF with Tk's internal font system.

    Uses ``tk fontchooser`` / ``font families`` introspection after calling
    the undocumented but stable ``font create ... -file`` Tcl 8.6 command
    available on most Linux Tk builds.  Returns True on success.
    """
    if not ttf_path.exists():
        return False
    try:
        # On Tk ≥ 8.6.6 with fontconfig, this works on Linux:
        tk_root.tk.call("font", "create", ttf_path.stem, "-file", str(ttf_path))
        return True
    except Exception:
        pass
    # Second attempt: some builds expose a loadfont command via Tile/Img
    try:
        tk_root.tk.eval(f'catch {{font load {{{str(ttf_path)}}}}}')
    except Exception:
        pass
    return False


def _resolve_fonts(tk_root: tk.Tk) -> None:
    """Load custom TTFs and resolve fallbacks.  Must be called with a live root."""
    global _dseg7_resolved, _jetbrains_resolved

    # Attempt DSEG7 load
    for ttf in (_DSEG7_TTF, _DSEG7B_TTF):
        _try_load_ttf(tk_root, ttf)

    available = set(tkfont.families(tk_root))

    _dseg7_resolved    = _DSEG7_FAMILY     if _DSEG7_FAMILY     in available else _FALLBACK_MONO
    _jetbrains_resolved = _JETBRAINS_FAMILY if _JETBRAINS_FAMILY in available else _FALLBACK_MONO


# ---------------------------------------------------------------------------
# Font tuples  (family, size, weight)
# Note: these are intentionally NOT module-level constants so they survive
# being read before apply_dark_theme() is called.  Access via the helper.
# ---------------------------------------------------------------------------

def FONT_DISPLAY(size: int = 20) -> tuple[str, int, str]:
    """DSEG7 Classic (or mono fallback) — used for numeric readouts."""
    return (_dseg7_resolved, size, "normal")


def FONT_HEADER(size: int = 13) -> tuple[str, int, str]:
    """JetBrains Mono bold (or mono fallback) — section labels."""
    return (_jetbrains_resolved, size, "bold")


def FONT_BODY(size: int = 11) -> tuple[str, int, str]:
    """JetBrains Mono regular (or mono fallback) — body text."""
    return (_jetbrains_resolved, size, "normal")


# ---------------------------------------------------------------------------
# Widget style presets
# ---------------------------------------------------------------------------

STYLES: dict[str, dict[str, Any]] = {
    "button": {
        "fg_color":         BG_ELEVATED,
        "hover_color":      BG_PANEL,
        "text_color":       TEXT_PRIMARY,
        "border_color":     GRID_LINE,
        "border_width":     1,
        "corner_radius":    4,
    },
    "button_active": {
        "fg_color":         ACCENT_ACTIVE,
        "hover_color":      "#6ca058",
        "text_color":       BG_DEEP,
        "border_color":     ACCENT_ACTIVE,
        "border_width":     1,
        "corner_radius":    4,
    },
    "button_warn": {
        "fg_color":         ACCENT_WARN,
        "hover_color":      "#7a2f2f",
        "text_color":       TEXT_PRIMARY,
        "border_color":     ACCENT_WARN,
        "border_width":     1,
        "corner_radius":    4,
    },
    "panel": {
        "fg_color":         BG_PANEL,
        "border_color":     GRID_LINE,
        "border_width":     1,
        "corner_radius":    4,
    },
    "entry": {
        "fg_color":         BG_ELEVATED,
        "border_color":     GRID_LINE,
        "border_width":     1,
        "text_color":       TEXT_PRIMARY,
        "corner_radius":    4,
    },
    "label": {
        "text_color":       TEXT_PRIMARY,
        "fg_color":         "transparent",
    },
    "label_secondary": {
        "text_color":       TEXT_SECONDARY,
        "fg_color":         "transparent",
    },
    "label_muted": {
        "text_color":       TEXT_MUTED,
        "fg_color":         "transparent",
    },
    "scrolled_text": {
        "fg_color":         BG_DEEP,
        "border_color":     GRID_LINE,
        "border_width":     1,
        "text_color":       TEXT_SECONDARY,
        "corner_radius":    4,
    },
    "slider": {
        "button_color":     TEXT_PRIMARY,
        "button_hover_color": ACCENT_ACTIVE,
        "progress_color":   TEXT_SECONDARY,
        "fg_color":         BG_ELEVATED,
    },
    "dropdown": {
        # CTkOptionMenu does NOT accept border_color/border_width — those
        # kwargs are unsupported on this widget class.  Keep this dict
        # restricted to params the widget will actually accept.
        "fg_color":         BG_ELEVATED,
        "button_color":     BG_ELEVATED,
        "button_hover_color": BG_PANEL,
        "dropdown_fg_color": BG_PANEL,
        "dropdown_hover_color": BG_ELEVATED,
        "text_color":       TEXT_PRIMARY,
        "dropdown_text_color": TEXT_PRIMARY,
        "corner_radius":    4,
    },
    "checkbox": {
        "fg_color":         ACCENT_ACTIVE,
        "hover_color":      "#6ca058",
        "checkmark_color":  BG_DEEP,
        "border_color":     GRID_LINE,
        "text_color":       TEXT_PRIMARY,
    },
    "progressbar": {
        "fg_color":         BG_ELEVATED,
        "progress_color":   ACCENT_ACTIVE,
        "border_color":     GRID_LINE,
        "border_width":     1,
        "corner_radius":    4,
    },
}


# ---------------------------------------------------------------------------
# Matplotlib style helper
# ---------------------------------------------------------------------------

def apply_mpl_style(fig: "matplotlib.figure.Figure") -> None:  # type: ignore[name-defined]
    """Apply FORGE palette to a Matplotlib figure in-place.

    Tick labels are bumped to 9 pt and any existing legend gets 9 pt text
    so the chart annotations are readable at the embedded figure size.
    """
    fig.patch.set_facecolor(MPL_BG)
    for ax in fig.get_axes():
        ax.set_facecolor(MPL_AXES_BG)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
        ax.xaxis.label.set_color(TEXT_SECONDARY)
        ax.yaxis.label.set_color(TEXT_SECONDARY)
        ax.title.set_color(TEXT_PRIMARY)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_LINE)
        ax.grid(color=GRID_LINE, linewidth=0.5, linestyle="--", alpha=0.6)
        leg = ax.get_legend()
        if leg is not None:
            for txt in leg.get_texts():
                txt.set_fontsize(9)
                txt.set_color(TEXT_SECONDARY)


# ---------------------------------------------------------------------------
# Theme application
# ---------------------------------------------------------------------------

def apply_dark_theme(root: ctk.CTk) -> None:
    """Configure customtkinter and Tk for the FORGE dark palette.

    Call once immediately after constructing the CTk root window.
    """
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("dark-blue")  # closest built-in base

    # Override CTk's internal theme colors at the Tk level so widgets
    # created before set_widget_scaling() calls still inherit the palette.
    root.configure(fg_color=BG_DEEP)

    # Resolve custom fonts now that we have a live Tk instance
    _resolve_fonts(root)

    # Configure Tk's option database so plain tk widgets (Canvas, Text) also
    # inherit the dark palette without extra per-widget configuration.
    root.option_add("*Background",   BG_DEEP)
    root.option_add("*Foreground",   TEXT_PRIMARY)
    root.option_add("*Font",         f"{{{_jetbrains_resolved}}} 11")
    root.option_add("*selectBackground", BG_ELEVATED)
    root.option_add("*selectForeground", TEXT_PRIMARY)
