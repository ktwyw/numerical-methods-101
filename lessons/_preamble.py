import importlib.util
import math  # noqa: F401
from pathlib import Path
import subprocess
import sys

if importlib.util.find_spec("nm101") is None or not hasattr(__import__("nm101"), "plotting"):
    root_candidates = [Path.cwd(), Path.cwd().parent, Path.cwd().parent.parent]
    installed_local = False
    for candidate in root_candidates:
        if (candidate / "src" / "nm101").is_dir():
            sys.path.insert(0, str(candidate / "src"))
            installed_local = True
            break
    if not installed_local:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "git+https://github.com/ktwyw/numerical-methods-101.git",
            ]
        )

from IPython.display import Image, display
import matplotlib.pyplot as plt
import numpy as np

import nm101
from nm101.plotting import COLORS, apply_style, figure, panel_label, slope_triangle

apply_style()

ROOT = Path.cwd()
for _candidate in (ROOT, ROOT.parent, ROOT.parent.parent):
    if (_candidate / "pyproject.toml").is_file():
        ROOT = _candidate
        break
FIGURES = ROOT / "_build" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


def print_table(rows, headers) -> None:
    """Print an aligned plain-text table without requiring pandas."""
    str_rows = [[str(cell) for cell in row] for row in rows]
    widths = [
        max(len(str(headers[j])), *(len(r[j]) for r in str_rows)) if str_rows else len(str(headers[j]))
        for j in range(len(headers))
    ]
    header_line = "  ".join(str(headers[j]).rjust(widths[j]) for j in range(len(headers)))
    rule_line = "  ".join("-" * widths[j] for j in range(len(headers)))
    print(header_line)
    print(rule_line)
    for r in str_rows:
        print("  ".join(r[j].rjust(widths[j]) for j in range(len(headers))))


def show_figure(fig, stem: str) -> None:
    """Save a 200-dpi PNG figure and display it inline in the notebook cell output."""
    png_path = FIGURES / f"{stem}.png"
    fig.savefig(png_path, dpi=200)
    display(Image(filename=str(png_path)))
    plt.close(fig)


print(f"nm101 {nm101.__version__} ready")
