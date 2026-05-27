#!/usr/bin/env python3
"""
scripts/launch_gui.py — Entry point for the Project FORGE GUI.

Usage (from project root):
    python3 scripts/launch_gui.py

Environment:
    System Python 3 (no venv required).
    PyTorch expected at ~/.local/lib/python3.10/site-packages/ or system site-packages.
    CUDA is optional; the GUI degrades gracefully to CPU if unavailable.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path so 'core' and 'gui' resolve correctly.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Dependency check: fail fast with a helpful message rather than a traceback.
# ---------------------------------------------------------------------------
_REQUIRED = {
    "customtkinter": "python3 -m pip install --user customtkinter",
    "matplotlib":    "python3 -m pip install --user matplotlib",
    "numpy":         "python3 -m pip install --user numpy",
}
_MISSING = []
for _mod, _hint in _REQUIRED.items():
    try:
        __import__(_mod)
    except ImportError:
        _MISSING.append((_mod, _hint))

if _MISSING:
    print("[ERROR] Missing dependencies:")
    for _mod, _hint in _MISSING:
        print(f"  {_mod}  →  {_hint}")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------
from gui.main_window import MainWindow


def main() -> None:
    app = MainWindow()
    app.mainloop()


if __name__ == "__main__":
    main()
