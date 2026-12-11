"""Where bundled files live, both from a git checkout and inside the PyInstaller build."""
import sys
from pathlib import Path

if getattr(sys, "frozen", False):  # PyInstaller onefile unpacks data here
    ROOT = Path(sys._MEIPASS)  # type: ignore[attr-defined]
else:
    ROOT = Path(__file__).resolve().parents[2]  # repo root

ASSETS = ROOT / "assets"
