"""Generate the 15-tile visual sophomore method map `docs/images/methods_atlas.png` from `nm101.datasets.atlas()`."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from nm101 import datasets  # noqa: E402
from nm101.plotting import COLORS  # noqa: E402

PART_COLORS = {
    "I": COLORS["cobalt"],
    "II": COLORS["teal"],
    "III": COLORS["amber"],
    "IV": COLORS["plum"],
    "V": COLORS["coral"],
}

PART_LABELS = {
    "I": "Part I: Errors & Roots",
    "II": "Part II: Linear Systems",
    "III": "Part III: Fitting & Splines",
    "IV": "Part IV: Calculus & 1D Opt",
    "V": "Part V: ODEs, BVPs & Heat PDE",
}


def _short_scipy(raw: str) -> str:
    first = raw.split(",")[0].strip()
    if "solve_ivp" in raw and "RK45" in raw:
        return "scipy.integrate.solve_ivp (RK45)"
    if "Crank-Nicolson" in raw:
        return "engnumeric.pde.heat_1d"
    return first


def main() -> None:
    items = datasets.atlas()
    out_dir = ROOT / "docs" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    ncols, nrows = 3, 5
    fig, ax = plt.subplots(figsize=(13.6, 8.8))
    ax.set_xlim(0, ncols)
    ax.set_ylim(0, nrows + 0.58)
    ax.axis("off")

    ax.text(
        0.03,
        nrows + 0.36,
        "Numerical Methods 101 — The 15 Core Sophomore Algorithms (One Method per Lesson)",
        fontsize=13.0,
        fontweight="bold",
        color=COLORS["navy"],
        va="center",
    )

    for idx, (part_key, label) in enumerate(PART_LABELS.items()):
        lx = 0.03 + idx * 0.595
        rect = patches.FancyBboxPatch(
            (lx, nrows + 0.03),
            0.56,
            0.19,
            boxstyle="round,pad=0.02,rounding_size=0.04",
            facecolor=PART_COLORS[part_key],
            edgecolor="none",
            alpha=0.93,
        )
        ax.add_patch(rect)
        ax.text(lx + 0.28, nrows + 0.125, label, color="white", fontsize=7.8, fontweight="bold", ha="center", va="center")

    for k, entry in enumerate(items):
        row = nrows - 1 - (k // ncols)
        col = k % ncols
        x0 = col + 0.035
        y0 = row + 0.055
        w, h = 0.93, 0.89
        pcol = PART_COLORS[str(entry["part"])]

        card = patches.FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.045",
            facecolor="#f8fafc",
            edgecolor=pcol,
            linewidth=1.5,
        )
        ax.add_patch(card)

        header = patches.FancyBboxPatch(
            (x0, y0 + h - 0.22),
            w,
            0.22,
            boxstyle="round,pad=0.01,rounding_size=0.04",
            facecolor=pcol,
            edgecolor="none",
        )
        ax.add_patch(header)

        ax.text(
            x0 + 0.035,
            y0 + h - 0.11,
            f"#{entry['number']:02d}  Lesson {entry['lesson']} (Part {entry['part']})",
            color="white",
            fontsize=8.3,
            fontweight="bold",
            va="center",
        )

        wrapped_title = textwrap.fill(str(entry["name"]), width=36)
        ax.text(
            x0 + 0.035,
            y0 + h - 0.31,
            wrapped_title,
            color=COLORS["ink"],
            fontsize=8.5,
            fontweight="bold",
            va="top",
            linespacing=1.22,
        )

        loop_fn = str(entry["nm101_fn"]).split(",")[0].strip()
        ax.text(
            x0 + 0.035,
            y0 + 0.23,
            f"Loop : nm101.{loop_fn}",
            color=COLORS["navy"],
            fontsize=7.4,
            family="monospace",
            va="center",
        )
        ax.text(
            x0 + 0.035,
            y0 + 0.09,
            f"Ref  : {_short_scipy(str(entry['scipy_fn']))}",
            color=COLORS["muted"],
            fontsize=7.3,
            family="monospace",
            va="center",
        )

    out_path = out_dir / "methods_atlas.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
