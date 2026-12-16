"""Lazy-loaded Matplotlib publication plotting helpers (`josey2024` palette, boxed axes, inward ticks)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

COLORS: dict[str, str] = {
    "navy": "#082a54",
    "cobalt": "#1b5886",
    "cerulean": "#3989ac",
    "sky": "#6bb8cc",
    "amber": "#e09f3e",
    "coral": "#d86c43",
    "crimson": "#b22222",
    "plum": "#7a3b69",
    "teal": "#2a7f62",
    "ink": "#1f242b",
    "muted": "#6c757d",
    "grid": "#d9dee3",
}


def apply_style() -> None:
    """Apply clean publication rcParams (4-spine boxed axes, inward ticks, readable sophomore font sizes)."""
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 160,
            "font.size": 9.5,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.edgecolor": COLORS["ink"],
            "axes.linewidth": 0.85,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "axes.grid": True,
            "grid.color": COLORS["grid"],
            "grid.linestyle": ":",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.8,
        }
    )


def figure(nrows: int = 1, ncols: int = 2, figsize: tuple[float, float] | None = None):
    """Create a publication figure with at most 2 panels per row."""
    if ncols > 2:
        raise ValueError("Use at most 2 panels per row so figures remain clear on laptops and tablets.")
    apply_style()
    if figsize is None:
        width = 5.4 if ncols == 1 else 9.6
        height = 3.7 * nrows
        figsize = (width, height)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, constrained_layout=True)
    return fig, axes


def panel_label(ax, tag: str, title: str = "") -> None:
    """Set a clean left-aligned panel title such as `(a) Bisection bracket halving`."""
    full = f"{tag} {title}".strip()
    ax.set_title(full, loc="left", fontweight="bold", pad=6)


def slope_triangle(
    ax,
    x0: float,
    y0: float,
    slope: float,
    width_decades: float = 0.7,
    label: str = "",
    above: bool = True,
    color: str | None = None,
) -> None:
    """Draw a log-log reference slope triangle of exponent `slope` starting at `(x0, y0)`.

    Uses point-offset annotation so the label keeps a crisp pixel gap above the top horizontal leg
    (`above=True`) or below the bottom horizontal leg (`above=False`) on both narrow and 18-decade log axes.
    """
    col = color or COLORS["muted"]
    x1 = x0 * (10.0**width_decades)
    y1 = y0 * ((x1 / x0) ** slope)
    y_top = max(y0, y1)
    y_bot = min(y0, y1)
    if above:
        if y1 >= y0:
            xs = [x0, x0, x1, x0]
            ys = [y0, y1, y1, y0]
        else:
            xs = [x0, x1, x1, x0]
            ys = [y0, y0, y1, y0]
        anchor_y = y_top
        offset_pt = (0, 4)
        va = "bottom"
    else:
        if y1 >= y0:
            xs = [x0, x1, x1, x0]
            ys = [y0, y0, y1, y0]
        else:
            xs = [x0, x0, x1, x0]
            ys = [y0, y1, y1, y0]
        anchor_y = y_bot
        offset_pt = (0, -4)
        va = "top"
    ax.plot(xs, ys, color=col, lw=0.95, ls="-")
    if label:
        ax.annotate(
            label,
            xy=(float(np.sqrt(x0 * x1)), float(anchor_y)),
            xytext=offset_pt,
            textcoords="offset points",
            color=col,
            fontsize=8.0,
            ha="center",
            va=va,
        )
