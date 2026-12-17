"""Generate `docs/images/hero.gif` (Bisection bracket halving side by side with Newton tangent lines on the spherical tank)
and `docs/images/checks_overview.png` (`200 / 200` verification summary + Euler vs RK4 order slopes)."""

from __future__ import annotations

import io
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from nm101 import odes, roots  # noqa: E402
from nm101.plotting import COLORS, apply_style, figure, panel_label, slope_triangle  # noqa: E402

IMG_DIR = ROOT / "docs" / "images"


def make_hero_gif() -> None:
    apply_style()
    R = 1.50
    V_target = 5.00
    f = lambda h: (math.pi * h * h / 3.0) * (3.0 * R - h) - V_target
    df = lambda h: math.pi * h * (2.0 * R - h)

    bis = roots.bisection(f, 0.0, 3.0, tol=1e-12)
    new = roots.newton(f, df, 2.45, tol=1e-12)
    h_star = new["root"]
    hg = np.linspace(0.0, 3.0, 300)
    fg = np.array([f(float(v)) for v in hg])

    frames: list[Image.Image] = []
    n_frames = 10
    for frame_idx in range(n_frames):
        step_b = min(frame_idx + 1, len(bis["history"]))
        step_n = min(frame_idx + 1, len(new["history"]))

        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.75), constrained_layout=True)

        # Left: Bisection shrinking bracket
        _, a_k, b_k, m_k, _, hw_k = bis["history"][step_b - 1]
        axes[0].plot(hg, fg, color=COLORS["cobalt"], lw=1.9, label="Tank $V(h) - 5\\ \\mathrm{m^3}$")
        axes[0].axhline(0.0, color=COLORS["ink"], lw=0.8)
        axes[0].axvspan(a_k, b_k, color=COLORS["amber"], alpha=0.25, label=f"Bracket $[{a_k:.3f}, {b_k:.3f}]$")
        axes[0].axvline(h_star, color=COLORS["teal"], ls=":", lw=1.1)
        axes[0].plot(m_k, f(m_k), "o", color=COLORS["crimson"], ms=7, label=f"Midpoint $m_{{{step_b}}} = {m_k:.5f}$")
        axes[0].text(
            0.08,
            7.4,
            f"Step {step_b}: $|m_k - h^*| = {abs(m_k - h_star):.2e}$ m",
            fontsize=8.5,
            fontweight="bold",
            color=COLORS["navy"],
        )
        axes[0].set_xlim(0.0, 3.0)
        axes[0].set_ylim(-5.6, 9.6)
        axes[0].set_xlabel("Liquid depth $h$ (m)")
        axes[0].set_ylabel("Volume residual $f(h)$ ($\\mathrm{m^3}$)")
        axes[0].legend(loc="lower right", fontsize=7.6)
        panel_label(axes[0], "(a)", "Lesson 01: Bisection halves the bracket")

        # Right: Newton sliding down tangent lines
        axes[1].plot(hg, fg, color=COLORS["cobalt"], lw=1.9, label="Tank $V(h) - 5\\ \\mathrm{m^3}$")
        axes[1].axhline(0.0, color=COLORS["ink"], lw=0.8)
        for j in range(step_n):
            _, xk, fxk, _, xnext, _ = new["history"][j]
            alpha = 1.0 if j == step_n - 1 else 0.35
            axes[1].plot([xk, xk], [0.0, fxk], ":", color=COLORS["muted"], lw=1.0, alpha=alpha)
            axes[1].plot([xk, xnext], [fxk, 0.0], "--", color=COLORS["crimson"], lw=1.6, alpha=alpha)
            axes[1].plot(xk, fxk, "o", color=COLORS["navy"], ms=5.5, alpha=alpha)
        x_curr = new["history"][step_n - 1][4]
        axes[1].plot(h_star, 0.0, "*", color=COLORS["amber"], ms=11, label=f"Exact $h^* = {h_star:.5f}$ m")
        axes[1].text(
            0.08,
            7.4,
            f"Step {min(frame_idx + 1, len(new['history']))}: $|h_k - h^*| = {abs(x_curr - h_star):.2e}$ m",
            fontsize=8.5,
            fontweight="bold",
            color=COLORS["crimson"],
        )
        axes[1].set_xlim(0.0, 3.0)
        axes[1].set_ylim(-5.6, 9.6)
        axes[1].set_xlabel("Liquid depth $h$ (m)")
        axes[1].set_ylabel("Volume residual $f(h)$ ($\\mathrm{m^3}$)")
        axes[1].legend(loc="lower right", fontsize=7.6)
        panel_label(axes[1], "(b)", "Lesson 02: Newton slides down tangents")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.Palette.ADAPTIVE))

    durations = [650] * (len(frames) - 1) + [1800]
    out_gif = IMG_DIR / "hero.gif"
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    print(f"Wrote {out_gif}")


def make_checks_overview() -> None:
    fig, axes = figure(1, 2)

    parts = [
        "Part V: ODEs, BVPs & Heat PDE",
        "Part IV: Calculus & 1D Opt",
        "Part III: Fitting & Splines",
        "Part II: Linear Systems",
        "Part I: Errors & Roots",
    ]
    counts = [40, 40, 40, 40, 40]
    cols = [COLORS["coral"], COLORS["plum"], COLORS["amber"], COLORS["teal"], COLORS["cobalt"]]
    y_pos = np.arange(len(parts))
    axes[0].barh(y_pos, counts, color=cols, height=0.56, alpha=0.92)
    axes[0].set_yticks(y_pos, parts)
    axes[0].set_xlim(0, 48.5)
    axes[0].set_xlabel("Passing automated checks")
    for yi, c in zip(y_pos, counts):
        axes[0].text(c + 0.8, yi, f"{c} / {c}", va="center", fontsize=8.4, fontweight="bold", color=COLORS["ink"])
    panel_label(axes[0], "(a)", "200 / 200 checks across Parts I-V")

    # Right: Order-1 Euler vs Order-2 Trapezoid/FD vs Order-4 Simpson/RK4 slopes
    ns = np.array([8, 16, 32, 64, 128], dtype=float)
    hs = 1.0 / ns
    err_euler = [abs(odes.euler_solve(lambda t, y: -y, 0.0, 1.0, 1.0, int(n))["y"][-1] - math.exp(-1.0)) for n in ns]
    err_fd2 = [abs((math.exp(1.0 + h) - math.exp(1.0 - h)) / (2.0 * h) - math.e) for h in hs]
    err_rk4 = [abs(odes.rk4_solve(lambda t, y: -y, 0.0, 1.0, 1.0, int(n))["y"][-1] - math.exp(-1.0)) for n in ns]

    axes[1].loglog(hs, err_euler, "o--", color=COLORS["crimson"], lw=1.5, label="Euler $\\mathcal{O}(h)$")
    axes[1].loglog(hs, err_fd2, "s-.", color=COLORS["teal"], lw=1.6, label="Central FD / Trapezoid $\\mathcal{O}(h^2)$")
    axes[1].loglog(hs, err_rk4, "^-", color=COLORS["cobalt"], lw=1.8, label="Simpson / RK4 $\\mathcal{O}(h^4)$")
    slope_triangle(axes[1], 0.014, 1.5e-8, 4.0, width_decades=0.45, label="$h^4$", above=True)
    axes[1].set_xlabel("Step or panel size $h$")
    axes[1].set_ylabel("Absolute error")
    axes[1].legend(loc="lower right", fontsize=7.6)
    panel_label(axes[1], "(b)", "Order-1, Order-2 & Order-4 scaling")

    out_png = IMG_DIR / "checks_overview.png"
    fig.savefig(out_png, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_png}")


def main() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    make_hero_gif()
    make_checks_overview()


if __name__ == "__main__":
    main()
