# %% [markdown]
# # Lesson 13: 1D Boundary-Value Problems by Finite Differences
#
# **Part V — Differential Equations & What Comes Next** | **Prerequisites:** Lessons 03 & 08 | **Study Time:** ~50 min | **Worked Solutions:** [13_solutions.ipynb](../solutions/13_solutions.ipynb)
#
# ## 1. Learning Objectives and Engineering Problem
#
# **Engineering Problem:** An aluminum cooling pin fin ( $L = 0.10\ \text{m}$, diameter $D = 0.005\ \text{m}$,
# $k = 200\ \text{W}/(\text{m}\cdot\text{K})$ ) protrudes from a hot electronics base at
# $T(0) = 100\ ^\circ\text{C}$ into $T_\infty = 25\ ^\circ\text{C}$ cooling air ( $h_c = 40\ \text{W}/(\text{m}^2\cdot\text{K})$ ).
# Why can we **not** just march from $x = 0$ to $x = L$ with Euler or `RK4`? Because we do *not* know
# the starting slope $\mathrm{d}T / \mathrm{d}x$ at the base — instead, one condition sits at the
# **left boundary** ( $x = 0$ ) and the other sits at the **right boundary** ( $x = L$, e.g. an insulated
# tip $\mathrm{d}T/\mathrm{d}x(L) = 0$ or fixed tip temperature).
#
# Replacing $\mathrm{d}^2 T / \mathrm{d}x^2$ at every grid point by Lesson 08's central difference turns
# the **Boundary-Value Problem (BVP)** into a fast **tridiagonal linear system** (Lesson 03).
#
# By the end of this lesson you will be able to:
# 1. Distinguish an **Initial-Value Problem (IVP)** (all conditions at $t = 0$ ) from a **Boundary-Value
#    Problem (BVP)** (conditions split across $x = 0$ and $x = L$ ).
# 2. Discretize $\mathrm{d}^2 T / \mathrm{d}x^2 - m^2 (T - T_\infty) = 0$ on a uniform grid, handle an
#    insulated tip $\mathrm{d}T/\mathrm{d}x(L) = 0$ with a symmetric ghost point $T_{N+1} = T_{N-1}$,
#    and solve the tridiagonal system in a 15-line Thomas `for` loop.
# 3. Verify $\mathcal{O}(\Delta x^2)$ grid convergence against the exact $\cosh$ fin profile and
#    `scipy.integrate.solve_bvp`.
#
# ## 2. Physical Principles and Geometric Picture
#
# Balancing axial conduction $k A_c \mathrm{d}^2 T/\mathrm{d}x^2$ against perimeter convection
# $h_c P (T - T_\infty)$ along a circular pin fin ( $P / A_c = 4 / D$ ) defines the fin parameter
# $m = \sqrt{4 h_c / (k D)}$ ( $\text{m}^{-1}$ ):
#
# $$
# \frac{\mathrm{d}^2 T}{\mathrm{d}x^2} - m^2 (T - T_{\infty}) = 0, \qquad
# T(0) = T_b, \qquad \left.\frac{\mathrm{d}T}{\mathrm{d}x}\right|_{x = L} = 0,
# \qquad T_{\text{exact}}(x) = T_{\infty} + (T_b - T_{\infty})\frac{\cosh\bigl(m(L - x)\bigr)}{\cosh(m L)}. \tag{13.1}
# $$
#
# Placing $N + 1$ grid nodes $x_i = i \Delta x$ ( $\Delta x = L / N$ ) and substituting Lesson 08's
# central second difference $(T_{i-1} - 2 T_i + T_{i+1}) / \Delta x^2$ gives one linear equation at
# each node $i = 1, \dots, N$:
#
# $$
# -T_{i-1} + \bigl(2 + m^2 \Delta x^2\bigr) T_i - T_{i+1} = m^2 \Delta x^2 T_{\infty}. \tag{13.2}
# $$
#
# At the insulated tip $i = N$, setting $(T_{N+1} - T_{N-1}) / (2\Delta x) = 0$ gives the **ghost-node
# mirror rule** $T_{N+1} = T_{N-1}$, so row $N$ simply becomes $-2 T_{N-1} + (2 + m^2 \Delta x^2) T_N = m^2 \Delta x^2 T_\infty$.
#
# | Symbol | Meaning | Pin-Fin Values |
# | :--- | :--- | :--- |
# | $L, D$ | Fin length and diameter | $0.10\ \text{m}$; $0.005\ \text{m}$ |
# | $k, h_c$ | Aluminum conductivity and air convection coefficient | $200\ \text{W}/(\text{m}\cdot\text{K})$; $40\ \text{W}/(\text{m}^2\cdot\text{K})$ |
# | $m = \sqrt{4 h_c / (k D)}$ | Fin spatial decay parameter | $\sqrt{160} \approx 12.6491\ \text{m}^{-1}$ |
#
# ### By-Hand 2-Interval ( $N = 2$, $\Delta x = 0.05\ \text{m}$ ) Walkthrough
#
# Here $(m \Delta x)^2 = 160 \times 0.0025 = 0.40$, so the diagonal is $2 + 0.40 = 2.40$ and
# $m^2\Delta x^2 T_\infty = 0.40 \times 25 = 10.0$:
# 1. **Node 1 (**$x = 0.05\ \text{m}$, $T_0 = 100$**):** $2.40 T_1 - T_2 = 10.0 + 100.0 = 110.0$.
# 2. **Insulated tip Node 2** ( $x = 0.10\ \text{m}$ ): $-2.0 T_1 + 2.40 T_2 = 10.0$.
# 3. **Solve the** $2 \times 2$ **system:** Multiply row 1 by $2 / 2.4$ and add to row 2:
#    $(2.40 - 2.0/2.40) T_2 = 10 + 110(2/2.4) \implies 1.5667 T_2 = 101.6667 \implies T_2 = 64.89\ ^\circ\text{C}$
#    (exact tip temperature is $64.18\ ^\circ\text{C}$ — already within $0.7\ ^\circ\text{C}$ using just **two** intervals).
#
# ## 3. Inside the Algorithm: A Plain-Loop Function
#
# Because every equation in (13.2) touches only $(T_{i-1}, T_i, T_{i+1})$, **Thomas's tridiagonal loop**
# eliminates the single sub-diagonal entry per row in $\mathcal{O}(N)$ operations without storing any zeros:

# %%
import math

L_FIN = 0.10
M_FIN = math.sqrt(4.0 * 40.0 / (200.0 * 0.005))  # sqrt(160) ~ 12.6491 1/m
T_BASE, T_AMB = 100.0, 25.0


def fin_exact(x):
    x_arr = np.asarray(x, dtype=float)
    return T_AMB + (T_BASE - T_AMB) * np.cosh(M_FIN * (L_FIN - x_arr)) / np.cosh(M_FIN * L_FIN)


def simple_thomas_fin(n_intervals: int) -> tuple[np.ndarray, np.ndarray]:
    """Assemble and solve the insulated-tip pin-fin BVP in plain O(N) loops."""
    dx = L_FIN / n_intervals
    mdx2 = (M_FIN * dx) ** 2

    # Build the 3 tridiagonal vectors for unknowns T_1 .. T_N
    lower = -np.ones(n_intervals - 1, dtype=float)
    lower[-1] = -2.0  # Ghost-node symmetry T_{N+1} = T_{N-1} at insulated tip
    diag = np.full(n_intervals, 2.0 + mdx2, dtype=float)
    upper = -np.ones(n_intervals - 1, dtype=float)
    rhs = np.full(n_intervals, mdx2 * T_AMB, dtype=float)
    rhs[0] = rhs[0] + T_BASE

    # Forward sweep + back-substitution (Thomas algorithm)
    for i in range(1, n_intervals):
        factor = lower[i - 1] / diag[i - 1]
        diag[i] = diag[i] - factor * upper[i - 1]
        rhs[i] = rhs[i] - factor * rhs[i - 1]

    t_unk = np.zeros(n_intervals, dtype=float)
    t_unk[-1] = rhs[-1] / diag[-1]
    for i in range(n_intervals - 2, -1, -1):
        t_unk[i] = (rhs[i] - upper[i] * t_unk[i + 1]) / diag[i]

    x = np.linspace(0.0, L_FIN, n_intervals + 1)
    return x, np.r_[T_BASE, t_unk]


x2, T2 = simple_thomas_fin(2)
print(f"2-interval tip T(L) = {T2[-1]:.4f} degC (hand = {305.0 / 4.7:.4f}, exact = {float(fin_exact(L_FIN)):.4f})")
assert abs(T2[-1] - 305.0 / 4.7) < 1e-12

# %% [markdown]
# ### Common Beginner Pitfalls
#
# - **Using a first-order tip boundary** $T_N = T_{N-1}$: Setting $(T_N - T_{N-1})/\Delta x = 0$ degrades
#   the whole fin solution from $\mathcal{O}(\Delta x^2)$ down to sluggish $\mathcal{O}(\Delta x)$.
#   Always use the centered ghost-node rule $T_{N+1} = T_{N-1}$ so the tip stays second-order accurate.
# - **Sign mistake in** $-T_{i-1} + (2 + m^2\Delta x^2) T_i - T_{i+1}$: Notice multiplying
#   $(T_{i-1} - 2 T_i + T_{i+1})/\Delta x^2 - m^2 T_i$ by $-\Delta x^2$ makes the diagonal
#   **strictly diagonally dominant** ( $2 + m^2\Delta x^2 > 2$ ), so Thomas elimination never hits a zero pivot.
#
# ## 4. Using `nm101` Alongside SciPy and Visualizing the Geometry
#
# SciPy's general BVP solver `scipy.integrate.solve_bvp` takes a first-order vector system
# $\mathbf{y} = [T,\ \mathrm{d}T/\mathrm{d}x]^\top$ and boundary residuals `bc(ya, yb)`. Let us verify
# `nm101.odes.pin_fin_bvp` against both `solve_bvp` and the exact hyperbolic cosine formula.

# %%
from scipy.integrate import solve_bvp

from nm101 import odes

fin_20 = odes.pin_fin_bvp(L_FIN, 20, M_FIN, T_BASE, T_AMB, t_tip=None)

# Solve the same BVP with scipy.integrate.solve_bvp
bvp_rhs = lambda x, y: np.vstack([y[1], (M_FIN**2) * (y[0] - T_AMB)])
bvp_bc = lambda ya, yb: np.array([ya[0] - T_BASE, yb[1] - 0.0])
x_init = np.linspace(0.0, L_FIN, 21)
y_init = np.vstack([np.full_like(x_init, 70.0), np.zeros_like(x_init)])
sp_bvp = solve_bvp(bvp_rhs, bvp_bc, x_init, y_init, tol=1e-8)

err_nm20 = float(np.max(np.abs(fin_20["T"] - fin_exact(fin_20["x"]))))
err_sp = float(np.max(np.abs(sp_bvp.sol(fin_20["x"])[0] - fin_exact(fin_20["x"]))))
print(f"20-panel FD max error vs exact cosh = {err_nm20:.4e} degC")
print(f"SciPy solve_bvp max error vs exact  = {err_sp:.4e} degC")

assert err_nm20 < 0.01
assert err_sp < 1e-5

fig, axes = figure(1, 2)

# Panel (a): Pin-fin temperature profile across coarse N=2, medium N=20, and exact cosh solution
xf = np.linspace(0.0, L_FIN, 250)
axes[0].plot(xf * 100, fin_exact(xf), "-", color=COLORS["navy"], lw=2.0, label="Exact $\\cosh$ profile")
axes[0].plot(x2 * 100, T2, "s--", color=COLORS["crimson"], ms=5.5, lw=1.4, label="Coarse FD ($N = 2$)")
axes[0].plot(fin_20["x"] * 100, fin_20["T"], "o", color=COLORS["teal"], ms=4.0, label="FD ($N = 20$) & solve_bvp")
axes[0].axhline(T_AMB, color=COLORS["muted"], ls=":", lw=1.0, label="Ambient $25\\ ^\\circ\\mathrm{C}$")
axes[0].set_xlabel("Axial position $x$ (cm)")
axes[0].set_ylabel("Fin temperature $T(x)$ ($^\\circ\\mathrm{C}$)")
axes[0].legend(loc="upper right", fontsize=7.6)
panel_label(axes[0], "(a)", "Steady cooling-fin temperature profile")

# Panel (b): Second-order O(dx^2) grid convergence as N doubles from 4 to 128
ns_bvp = [4, 8, 16, 32, 64, 128]
dxs = [L_FIN / n for n in ns_bvp]
errs_bvp = [
    float(np.max(np.abs(odes.pin_fin_bvp(L_FIN, n, M_FIN, T_BASE, T_AMB)["T"] - fin_exact(np.linspace(0.0, L_FIN, n + 1)))))
    for n in ns_bvp
]
axes[1].loglog(np.array(dxs) * 100, errs_bvp, "o-", color=COLORS["cobalt"], ms=4.5, lw=1.7, label="Ghost-node FD max error")
slope_triangle(axes[1], 0.15, 3e-4, 2.0, width_decades=0.5, label="slope $2$ ($\\mathcal{O}(\\Delta x^2)$)", above=False)
axes[1].set_xlabel("Grid spacing $\\Delta x$ (cm)")
axes[1].set_ylabel("Max error $\\max_i |T_i - T_{\\mathrm{exact}}(x_i)|$ ($^\\circ\\mathrm{C}$)")
axes[1].legend(loc="lower right")
panel_label(axes[1], "(b)", "Halving $\\Delta x$ cuts BVP error by $4\\times$")

show_figure(fig, "lesson_13_bvp_fin")

# %% [markdown]
# **Figure 13.1.** (a) Steady temperature decay along a $10\ \text{cm}$ aluminum pin fin from
# $100\ ^\circ\text{C}$ at the base to $64.22\ ^\circ\text{C}$ at the insulated tip ( $\mathrm{d}T/\mathrm{d}x = 0$
# horizontal slope at $x = 10\ \text{cm}$ ). (b) Maximum nodal error vs. grid spacing $\Delta x$,
# dropping cleanly by $4\times$ on every grid doubling ( $\mathcal{O}(\Delta x^2)$ ).
#
# ### How to Read Figure 13.1
# - Look at the right edge ( $x = 10\ \text{cm}$ ) of **Panel (a)**: the curve flattens horizontally as it
#   approaches the tip because an insulated tip carries zero axial conduction flux $-k \mathrm{d}T/\mathrm{d}x = 0$.
#
# ## 5. Summary and Self-Check Questions
#
# - **Boundary-value problems** split boundary conditions across both ends of a spatial domain and are solved simultaneously across all grid nodes rather than marched from one end.
# - Second-order central differences turn linear 1D BVPs into **tridiagonal systems** solvable in $\mathcal{O}(N)$ operations via Thomas elimination.
# - Use `scipy.integrate.solve_bvp` whenever your BVP is **nonlinear** (for example, when hot-fin thermal radiation $\varepsilon \sigma (T^4 - T_\infty^4)$ enters the heat balance — explored in `engnumeric` Chapter 14).
#
# <details>
# <summary>Self-Check 1: How does the tridiagonal system change if the fin tip at x = L is held in an ice bath at T(L) = 0 degC instead of insulated?</summary>
#
# Even simpler: $T_N = 0$ is **known**, so only the $N - 1$ interior temperatures $T_1, \dots, T_{N-1}$
# are unknowns, and known $T_N$ moves onto the right-hand side of row $N - 1$ (`pin_fin_bvp(..., t_tip=0.0)`).
# </details>
#
# <details>
# <summary>Self-Check 2: How fast does Thomas's tridiagonal loop scale when N increases from 100 to 10,000 nodes?</summary>
#
# Linearly ( $\mathcal{O}(N)$, $100\times$ more work — less than a millisecond), whereas dense Gaussian
# elimination ( $\mathcal{O}(N^3)$ ) would grow by $100^3 = 1,000,000\times$.
# </details>
#
# <details>
# <summary>Self-Check 3: Physically, what happens to the fin tip temperature if air velocity increases (making h_c larger)?</summary>
#
# Larger $h_c$ increases $m = \sqrt{4 h_c / (k D)}$, making $\cosh(m L)$ larger so the fin cools much
# closer to ambient $T_\infty$ before reaching the tip.
# </details>
#
# ## 6. Exercises
#
# **Exercise 13.1 [Verify]:** Solve the prescribed-tip fin BVP (`t_tip = 40.0` $^\circ\text{C}$,
# $T_b = 100.0\ ^\circ\text{C}$, $T_\infty = 25.0\ ^\circ\text{C}$, $L = 0.10\ \text{m}$, $m = 10.0\ \text{m}^{-1}$ )
# with $N = 2$ intervals (one interior unknown $T_1$ at $x = 0.05\ \text{m}$ ) by hand, then verify
# `nm101.odes.pin_fin_bvp(..., t_tip=40.0)` for $N = 40$ against `scipy.integrate.solve_bvp`.
#
# **Exercise 13.2 [Diagnose]:** Replace the second-order ghost-node tip equation $-2 T_{N-1} + (2 + m^2\Delta x^2) T_N = m^2\Delta x^2 T_\infty$
# by the naive first-order tip equation $T_N - T_{N-1} = 0$ (i.e. $-T_{N-1} + T_N = 0$ ). Compare the tip
# temperature errors at $N = 10, 20, 40, 80$ against `fin_exact(L_FIN)`, confirming the naive boundary
# degrades convergence from $4\times$ per doubling down to only $2\times$ ( $\mathcal{O}(\Delta x)$ ).
#
# **Exercise 13.3 [Extend]:** A simply supported steel beam of length $L = 4.0\ \text{m}$ and flexural
# rigidity $E I = 2.0 \times 10^5\ \text{N}\cdot\text{m}^2$ carries a uniform downward load
# $w = 3000\ \text{N/m}$, obeying $\mathrm{d}^2 u / \mathrm{d}x^2 = M(x) / (E I)$ (for upward deflection
# $u(x) \le 0$ and sagging bending moment $M(x) = \frac{w}{2}x(L - x) \ge 0$ ) with pinned ends $u(0) = u(L) = 0$
# (exact midspan sag $u(L/2) = -\frac{5 w L^4}{384 E I} = -0.0500\ \text{m}$ ). Solve for deflection $u(x)$ with $N = 40$
# intervals using `nm101.odes.tridiagonal_solve` and verify against the exact elastic curve.
#
# ### References
# - Bergman, T. L., Lavine, A. S., Incropera, F. P., & DeWitt, D. P. (2017). *Fundamentals of Heat and Mass Transfer* (8th ed., §3.6). Wiley.
# - Chapra, S. C., & Canale, R. P. (2021). *Numerical Methods for Engineers* (8th ed., §27.1). McGraw-Hill.
# - Thomas, L. H. (1949). *Elliptic Problems in Linear Difference Equations over a Network*. Watson Scientific Computing Laboratory Report, Columbia University.
