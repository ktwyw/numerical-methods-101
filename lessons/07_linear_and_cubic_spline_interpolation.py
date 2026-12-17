# %% [markdown]
# # Lesson 07: Piecewise Linear and Cubic Spline Interpolation
#
# **Part III — Curve Fitting & Interpolation** | **Prerequisites:** Lessons 03 & 06 | **Study Time:** ~50 min | **Worked Solutions:** [07_solutions.ipynb](../solutions/07_solutions.ipynb)
#
# ## 1. Learning Objectives and Engineering Problem
#
# **Engineering Problem:** Your thermodynamics textbook lists saturated-steam vapor enthalpy $h_g$ at
# $40\ ^\circ\text{C}$ intervals from $50\ ^\circ\text{C}$ to $250\ ^\circ\text{C}$
# (`steam_saturation_table.csv`). Unlike Lesson 06's noisy lab data, these table entries are **accurate
# reference values**, and you need $h_g$ at an intermediate turbine state $T = 152\ ^\circ\text{C}$.
# Why is connecting neighboring entries with straight lines slightly inaccurate around the enthalpy peak,
# why can a single high-degree polynomial passing through all table points oscillate wildly near the
# edges (**Runge's phenomenon**), and how does a **cubic spline** stay smooth *and* well-behaved?
#
# By the end of this lesson you will be able to:
# 1. Implement **table lookup with piecewise linear interpolation** in a 10-line `for` loop and trace
#    one lookup by hand.
# 2. Explain geometrically why **natural cubic splines** join piecewise cubics with continuous value,
#    slope ( $C^1$ ), and curvature ( $C^2$ ), avoiding high-degree polynomial wiggles.
# 3. Use `nm101.fitting.natural_cubic_spline` alongside `scipy.interpolate.CubicSpline(..., bc_type="natural")`.
#
# ## 2. Physical Principles and Geometric Picture
#
# Given strictly increasing table knots $(x_0, y_0), (x_1, y_1), \dots, (x_{n-1}, y_{n-1})$ and a query
# temperature $x \in [x_i, x_{i+1}]$, **piecewise linear interpolation** draws a straight chord across
# panel $i$:
#
# $$
# P_1(x) = y_i + \frac{y_{i+1} - y_i}{x_{i+1} - x_i}(x - x_i). \tag{7.1}
# $$
#
# A **natural cubic spline** places a separate cubic polynomial $S_i(x)$ on each panel $[x_i, x_{i+1}]$
# and requires neighboring cubics to share the same slope $S' _{i-1}(x_i) = S' _i(x_i)$ and second
# derivative $S'' _{i-1}(x_i) = S'' _i(x_i) = M_i$ at interior knots, with zero end curvature
# $M_0 = M_{n-1} = 0$ (matching the physical bending shape of a flexible draftsman's wooden spline
# pinned at the data points):
#
# $$
# h_{i-1} M_{i-1} + 2(h_{i-1} + h_i) M_i + h_i M_{i+1} = 6\left(\frac{y_{i+1} - y_i}{h_i} - \frac{y_i - y_{i-1}}{h_{i-1}}\right), \qquad i = 1, \dots, n - 2. \tag{7.2}
# $$
#
# | Symbol | Meaning | Steam-Table Units |
# | :--- | :--- | :--- |
# | $x_i, y_i$ | Tabulated saturation temperature $T_i$ and enthalpy $h_{g,i}$ | $^\circ\text{C}$; $\text{kJ/kg}$ |
# | $h_i = x_{i+1} - x_i$ | Panel width between adjacent table entries | $^\circ\text{C}$ |
# | $M_i = S''(x_i)$ | Spline second derivative (curvature) solved at knot $i$ | $\text{kJ}/(\text{kg}\cdot{^\circ\text{C}}^2)$ |
#
# ### By-Hand Steam-Table Lookup Walkthrough
#
# In `steam_saturation_table.csv`, panel $i = 2$ spans $T_2 = 130.0\ ^\circ\text{C}$
# ( $h_2 = 2698.08\ \text{kJ/kg}$ ) to $T_3 = 170.0\ ^\circ\text{C}$ ( $h_3 = 2735.88\ \text{kJ/kg}$ ).
# Estimate $h_g(152.0\ ^\circ\text{C})$ by linear interpolation:
# 1. Panel fraction: $(152.0 - 130.0) / (170.0 - 130.0) = 22.0 / 40.0 = 0.55$.
# 2. Panel enthalpy rise: $2735.88 - 2698.08 = 37.80\ \text{kJ/kg}$.
# 3. Linear estimate: $h_g(152) \approx 2698.08 + 0.55 \times 37.80 = 2718.87\ \text{kJ/kg}$
#    (the smooth generating curve gives $2720.45\ \text{kJ/kg}$ — linear chords slightly undercut a
#    downward-curving arch by $1.58\ \text{kJ/kg}$ ).
#
# ## 3. Inside the Algorithm: A Plain-Loop Function
#
# Here is piecewise linear table lookup written as a clear 11-line `for` loop that finds the bracketing
# interval and applies equation (7.1):

# %%
from nm101 import datasets, fitting

steam = datasets.load("steam_saturation_table.csv")
t_tab = steam["temp_C"]
h_tab = steam["enthalpy_kJ_kg"]


def simple_table_lookup(x_table, y_table, x_query: float) -> float:
    """Find the table interval containing x_query in a plain for loop and interpolate linearly."""
    for i in range(len(x_table) - 1):
        if x_table[i] <= x_query <= x_table[i + 1]:
            fraction = (x_query - x_table[i]) / (x_table[i + 1] - x_table[i])
            return float(y_table[i] + fraction * (y_table[i + 1] - y_table[i]))
    raise ValueError("x_query lies outside the table range.")


def hg_reference(t_val):
    return 2501.0 + 1.86 * t_val - 0.0021 * (t_val**2) - 4.2e-6 * (t_val**3)


h_lin_152 = simple_table_lookup(t_tab, h_tab, 152.0)
h_spl_152 = fitting.natural_cubic_spline(t_tab, h_tab, 152.0)
h_ref_152 = hg_reference(152.0)

print(f"Reference h_g(152 degC)      = {h_ref_152:.2f} kJ/kg")
print(f"Piecewise linear lookup      = {h_lin_152:.2f} kJ/kg  (error = {abs(h_lin_152 - h_ref_152):.2f} kJ/kg)")
print(f"Natural cubic spline (nm101) = {h_spl_152:.2f} kJ/kg  (error = {abs(h_spl_152 - h_ref_152):.2f} kJ/kg)")

assert abs(h_lin_152 - 2718.87) < 0.01
assert abs(h_spl_152 - h_ref_152) < 0.15  # 20x more accurate than linear chord

# %% [markdown]
# ### Numerical Pitfalls
#
# - **Extrapolating outside `[x_0, x_{n-1}]`:** Never evaluate an interpolant far outside the table
#   range — cubics diverge like $x^3$ outside the last knot. Notice `nm101.fitting` raises a
#   `ValueError` if you accidentally query outside `[50, 250]` $^\circ\text{C}$.
# - **Using `np.polyfit(x, y, len(x) - 1)` on 11+ equally spaced points:** A single degree-10 global
#   polynomial passes through every knot, yet swings wildly near the left and right ends (**Runge's
#   phenomenon**, shown in Panel b below).
#
# ## 4. Using `nm101` Alongside SciPy and Visualizing the Geometry
#
# Let us verify `nm101.fitting.natural_cubic_spline` against `scipy.interpolate.CubicSpline(..., bc_type="natural")`
# and compare cubic splines against a high-degree global polynomial on Runge's bell curve
# $f(x) = 1 / (1 + 25 x^2)$.

# %%
from scipy.interpolate import CubicSpline

cs_scipy = CubicSpline(t_tab, h_tab, bc_type="natural")
t_dense = np.linspace(50.0, 250.0, 201)
h_nm_dense = fitting.natural_cubic_spline(t_tab, h_tab, t_dense)
h_sp_dense = cs_scipy(t_dense)

max_diff = float(np.max(np.abs(h_nm_dense - h_sp_dense)))
print(f"Max |nm101.natural_cubic_spline - scipy.CubicSpline| across 201 points = {max_diff:.2e} kJ/kg")
assert max_diff < 1e-11

fig, axes = figure(1, 2)

# Panel (a): Steam-table enthalpy lookup — piecewise linear chords vs smooth natural cubic spline
axes[0].plot(t_dense, hg_reference(t_dense), ":", color=COLORS["ink"], lw=1.2, label="True smooth curve")
axes[0].plot(t_dense, fitting.piecewise_linear(t_tab, h_tab, t_dense), "--", color=COLORS["amber"], lw=1.5, label="Piecewise linear")
axes[0].plot(t_dense, h_nm_dense, "-", color=COLORS["cobalt"], lw=1.8, label="Natural cubic spline")
axes[0].plot(t_tab, h_tab, "o", color=COLORS["crimson"], ms=5.5, label="6 table entries")
axes[0].set_xlabel("Saturation temperature $T$ ($^\\circ\\mathrm{C}$)")
axes[0].set_ylabel("Vapor enthalpy $h_g$ (kJ/kg)")
axes[0].legend(loc="lower right", fontsize=7.8)
panel_label(axes[0], "(a)", "Steam-table lookup: linear vs. cubic spline")

# Panel (b): Why splines beat one high-degree polynomial (Runge's bell curve on 11 equal knots)
x_runge_knots = np.linspace(-1.0, 1.0, 11)
y_runge_knots = 1.0 / (1.0 + 25.0 * x_runge_knots**2)
x_r = np.linspace(-1.0, 1.0, 300)
y_r_true = 1.0 / (1.0 + 25.0 * x_r**2)
poly10_coeffs = np.polyfit(x_runge_knots, y_runge_knots, 10)
y_r_poly10 = np.polyval(poly10_coeffs, x_r)
y_r_spline = fitting.natural_cubic_spline(x_runge_knots, y_runge_knots, x_r)

axes[1].plot(x_r, y_r_true, ":", color=COLORS["ink"], lw=1.3, label="True $1 / (1 + 25x^2)$")
axes[1].plot(x_r, y_r_poly10, "--", color=COLORS["crimson"], lw=1.4, label="Single degree-10 polynomial")
axes[1].plot(x_r, y_r_spline, "-", color=COLORS["cobalt"], lw=1.8, label="Natural cubic spline")
axes[1].plot(x_runge_knots, y_runge_knots, "o", color=COLORS["navy"], ms=4.5)
axes[1].set_ylim(-0.45, 2.05)
axes[1].set_xlabel("Position $x$")
axes[1].set_ylabel("Function value $y$")
axes[1].legend(loc="upper center", fontsize=7.8)
panel_label(axes[1], "(b)", "Cubic spline avoids Runge edge oscillations")

show_figure(fig, "lesson_07_interpolation_splines")

# %% [markdown]
# **Figure 7.1.** (a) Saturated-steam enthalpy lookup across six coarse entries from $50$ to
# $250\ ^\circ\text{C}$: piecewise linear segments undercut the curved peak near $210\ ^\circ\text{C}$
# and kink at every knot, while the natural cubic spline tracks the reference curve smoothly to within
# $0.1\ \text{kJ/kg}$. (b) Interpolating 11 equispaced points on Runge's bell peak $1/(1 + 25x^2)$: a
# single degree-10 polynomial swings nearly $2\times$ past the peak near $x = \pm 0.9$, whereas the
# cubic spline stays localized and well-behaved.
#
# ### How to Read Figure 7.1
# - **Panel (a)** illustrates why steam-table software uses cubic splines: if you differentiate
#   piecewise linear enthalpy $dh_g / dT$ to estimate heat capacity, you get a discontinuous staircase
#   that jumps at every table row, whereas a cubic spline has a smooth continuous derivative.
# - **Panel (b)** is the single most important visual warning in interpolation: **more polynomial
#   degree on equally spaced points does NOT mean better accuracy**.
#
# ## 5. Summary and Self-Check Questions
#
# - Use **least-squares regression** (Lesson 06) for **noisy measurements**; use **interpolation** (this lesson) for **accurate reference tables**.
# - **Piecewise linear interpolation** is simple, never overshoots between two knots, and has error $\mathcal{O}(h^2)$, but its slope jumps at every knot.
# - **Natural cubic splines** solve one clean tridiagonal linear system for the knot curvatures $M_i$, giving continuous slopes and curvatures with error $\mathcal{O}(h^4)$ on smooth curves.
#
# <details>
# <summary>Self-Check 1: How many coefficients define a cubic spline across 5 data knots (4 panels)?</summary>
#
# Four panels $\times$ 4 cubic coefficients per panel ( $a_i, b_i, c_i, d_i$ ) $=$ **16 coefficients**,
# fixed uniquely by 8 endpoint value matches, 3 interior slope matches, 3 interior curvature matches,
# and 2 natural boundary conditions $S''(x_0) = S''(x_4) = 0$ ( $8 + 3 + 3 + 2 = 16$ ).
# </details>
#
# <details>
# <summary>Self-Check 2: When might piecewise linear (or SciPy's PchipInterpolator) be safer than a cubic spline?</summary>
#
# When data contain an **abrupt flat step** (like a valve snapping open from $0\%$ to $100\%$ ): a $C^2$
# cubic spline rings slightly above $100\%$ next to the corner, whereas piecewise linear or monotone
# `scipy.interpolate.PchipInterpolator` never overshoots monotone data.
# </details>
#
# <details>
# <summary>Self-Check 3: Why is solving equation (7.2) for 1,000 spline knots still almost instantaneous?</summary>
#
# Every row of (7.2) couples only three adjacent curvatures $(M_{i-1}, M_i, M_{i+1})$ — a **strictly
# diagonally dominant tridiagonal matrix** that solves in $\mathcal{O}(n)$ time (just a few thousand
# operations).
# </details>
#
# ## 6. Exercises
#
# **Exercise 7.1 [Verify]:** Given three points $(0, 0)$, $(1, 1)$, $(2, 0)$, solve the single interior
# equation (7.2) for $M_1$ by hand (with $M_0 = M_2 = 0$ ), evaluate $S(0.5)$ by hand, and verify
# against both `nm101.fitting.natural_cubic_spline` and `scipy.interpolate.CubicSpline`.
#
# **Exercise 7.2 [Diagnose]:** Sample a sharp step-up startup signal $x = [0, 1, 2, 3, 4, 5]$,
# $y = [0, 0, 0, 1, 1, 1]$. Evaluate `nm101.fitting.natural_cubic_spline`, `nm101.fitting.piecewise_linear`,
# and `scipy.interpolate.PchipInterpolator` at $x = 2.5$ and $x = 3.4$, demonstrating that the natural
# cubic spline overshoots above $1.0$ (`> 1.05`) while linear and PCHIP stay strictly inside $[0, 1]$.
#
# **Exercise 7.3 [Extend]:** Test how rapidly spline error shrinks when a table is refined: sample
# $f(x) = \sin(x)$ on $[0, \pi]$ using $N = 5, 9, 17, 33$ equally spaced knots (panel widths halving
# each time), and measure the maximum error across 400 test points for both `piecewise_linear` and
# `natural_cubic_spline` (matching `scipy.interpolate.CubicSpline(..., bc_type="natural")`), verifying error ratios near $4\times$
# ( $\mathcal{O}(h^2)$ ) vs. $16\times$ ( $\mathcal{O}(h^4)$ ).
#
# ### References
# - Burden, R. L., Faires, J. D., & Burden, A. M. (2015). *Numerical Analysis* (10th ed., §3.5). Cengage Learning.
# - Chapra, S. C., & Canale, R. P. (2021). *Numerical Methods for Engineers* (8th ed., §§18.1 & 18.6). McGraw-Hill.
# - Kiusalaas, J. (2013). *Numerical Methods in Engineering with Python 3* (3rd ed., §3.3). Cambridge University Press.
