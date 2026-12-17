# %% [markdown]
# # Worked Solutions — Lesson 07: Piecewise Linear and Cubic Spline Interpolation
#
# **Companion Lesson:** [Lesson 07 — Piecewise Linear and Cubic Spline Interpolation](../notebooks/07_linear_and_cubic_spline_interpolation.ipynb) | **Exercises Covered:** 7.1 [Verify], 7.2 [Diagnose], 7.3 [Extend]
#
# These worked solutions derive a 3-knot natural cubic spline completely by hand, diagnose why $C^2$ cubic splines ring near sharp valve step jumps (and how SciPy's monotone `PchipInterpolator` prevents it), and verify the $\mathcal{O}(h^2)$ vs. $\mathcal{O}(h^4)$ accuracy gap across four nested grids.
#
# ---
#
# ## Exercise 7.1 [Verify]: Three-Knot Natural Cubic Spline By Hand
#
# ### Goal and Exact Hand Derivation
# Given the three symmetric knots $(0, 0)$, $(1, 1)$, and $(2, 0)$, both panel widths equal $h_0 = h_1 = 1$. In a **natural** cubic spline, the endpoint curvatures are fixed to zero: $M_0 = S''(0) = 0$ and $M_2 = S''(2) = 0$. That leaves only **one** unknown interior second derivative $M_1 = S''(1)$, governed by the slope-continuity equation at $i = 1$:
#
# $$h_0 M_0 + 2(h_0 + h_1) M_1 + h_1 M_2 = 6\left(\frac{y_2 - y_1}{h_1} - \frac{y_1 - y_0}{h_0}\right) \implies 4 M_1 = 6\bigl((-1) - (+1)\bigr) = -12 \implies M_1 = -3.$$
#
# Evaluating the cubic formula on Panel $0$ ( $[x_0, x_1] = [0, 1]$ ) at the midpoint $x = 0.5$ ( $\Delta x_r = x_1 - x = 0.5$, $\Delta x_l = x - x_0 = 0.5$, $y_0 = 0$, $y_1 = 1$, $M_0 = 0$, $M_1 = -3$ ):
#
# $$S(0.5) = 0 + \frac{M_1 (\Delta x_l)^3}{6 h_0} + 0 + \left(y_1 - \frac{M_1 h_0^2}{6}\right)\frac{\Delta x_l}{h_0} = \frac{(-3)(0.125)}{6} + \left(1 - \frac{-3}{6}\right)(0.5) = -\frac{1}{16} + \frac{3}{4} = \frac{11}{16} = 0.6875.$$
#
# Compare this with piecewise-linear interpolation on $[0, 1]$, which gives $0.5000$: the negative peak curvature $M_1 = -3$ arches the smooth spline upward to $0.6875$ so its slope turns smoothly from positive to zero at the crest $(1, 1)$.

# %%
from scipy.interpolate import CubicSpline, PchipInterpolator

from nm101 import calculus, fitting

xk3 = np.array([0.0, 1.0, 2.0])
yk3 = np.array([0.0, 1.0, 0.0])

s_nm_05 = fitting.natural_cubic_spline(xk3, yk3, 0.5)
s_sp_05 = float(CubicSpline(xk3, yk3, bc_type="natural")(0.5))
print(f"Hand S(0.5) = 0.6875 | nm101 = {s_nm_05:.6f} | SciPy = {s_sp_05:.6f}")

assert abs(s_nm_05 - 11.0 / 16.0) < 1e-15
assert abs(s_nm_05 - s_sp_05) < 1e-15

# %% [markdown]
# ### What the Numbers Mean in Practice
# Both `nm101.fitting.natural_cubic_spline` and `scipy.interpolate.CubicSpline(..., bc_type="natural")` return `0.687500` to machine precision ( $< 10^{-15}$ ).
#
# ---
#
# ## Exercise 7.2 [Diagnose]: Cubic Spline Corner Overshoot on a Step Signal vs. Monotone PCHIP
#
# ### Goal and Physical Diagnosis
# Suppose a flow-control valve stays closed (`0.0`) at $t = 0, 1, 2\ \text{s}$ and steps to fully open (`1.0`) at $t = 3, 4, 5\ \text{s}$. Because a $C^2$ cubic spline forces continuous first **and** second derivatives across the abrupt corner between `[2, 3]` and `[3, 4]`, the steep ramp slope on `[2, 3]` cannot stop instantaneously at $t = 3\ \text{s}$: it overshoots above `1.0` (an unphysical `> 100%` valve opening) on `[3, 4]` and dips below `0.0` (`< 0%` opening) on `[1, 2]`.
#
# SciPy's `PchipInterpolator` (Piecewise Cubic Hermite Interpolating Polynomial) relaxes $C^2$ curvature continuity to $C^1$ slope continuity, setting node slopes to zero wherever neighboring panels flatten out so the curve stays strictly inside $[0, 1]$.

# %%
x_step = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
y_step = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])

pchip_fn = PchipInterpolator(x_step, y_step)
step_rows = []
for q in (1.6, 2.5, 3.4):
    v_spl = fitting.natural_cubic_spline(x_step, y_step, q)
    v_lin = fitting.piecewise_linear(x_step, y_step, q)
    v_pch = float(pchip_fn(q))
    step_rows.append([f"{q:.1f}", f"{v_spl:+.4f}", f"{v_lin:+.4f}", f"{v_pch:+.4f}"])

print_table(step_rows, ["Time t (s)", "Natural Cubic Spline", "Piecewise Linear", "SciPy PchipInterpolator"])

spl_34 = fitting.natural_cubic_spline(x_step, y_step, 3.4)
assert spl_34 > 1.05
assert 0.0 <= float(pchip_fn(3.4)) <= 1.0

# %% [markdown]
# ### What the Numbers Mean in Practice
# At $t = 1.6\ \text{s}$ and $3.4\ \text{s}$, the natural cubic spline visits `-0.1091` and `+1.1091` — violating physical `[0, 1]` bounds by 10.9% — whereas both `piecewise_linear` and `PchipInterpolator` remain strictly monotone (`0.0000` and `1.0000`). Whenever interpolating mass fractions, valve openings, or shock fronts that must not overshoot, choose `PchipInterpolator`.
#
# ---
#
# ## Exercise 7.3 [Extend]: $\mathcal{O}(h^2)$ Linear vs. $\mathcal{O}(h^4)$ Cubic Spline Grid Refinement
#
# ### Goal and Convergence-Order Measurement
# On a smooth thermodynamic curve such as $y(x) = \sin(x)$ over $[0, \pi]$, halving the knot spacing $h = \pi / (N - 1)$ should cut piecewise-linear error by $2^2 = 4\times$ ( $p = 2$ ) and cubic-spline error by $2^4 = 16\times$ ( $p = 4$ ). Using `nm101.calculus.observed_order`, we measure the empirical exponent $p = \ln(e_{\text{coarse}} / e_{\text{fine}}) / \ln 2$ directly from successive grids $N \in \{5, 9, 17, 33\}$.

# %%
x_eval = np.linspace(0.0, np.pi, 400)
y_exact = np.sin(x_eval)

n_knots_list = [5, 9, 17, 33]
hs = []
lin_errs = []
spl_errs = []
ref_rows = []

for nk in n_knots_list:
    xk = np.linspace(0.0, np.pi, nk)
    yk = np.sin(xk)
    h_panel = np.pi / (nk - 1)
    e_lin = float(np.max(np.abs(fitting.piecewise_linear(xk, yk, x_eval) - y_exact)))
    e_spl = float(np.max(np.abs(fitting.natural_cubic_spline(xk, yk, x_eval) - y_exact)))
    hs.append(h_panel)
    lin_errs.append(e_lin)
    spl_errs.append(e_spl)
    p_lin = "-" if len(lin_errs) < 2 else f"{calculus.observed_order(lin_errs[-2], lin_errs[-1]):.2f}"
    p_spl = "-" if len(spl_errs) < 2 else f"{calculus.observed_order(spl_errs[-2], spl_errs[-1]):.2f}"
    ref_rows.append([nk, f"{h_panel:.4f}", f"{e_lin:.3e}", p_lin, f"{e_spl:.3e}", p_spl])

print_table(ref_rows, ["Knots N", "Panel h", "Linear max err", "Order p_lin", "Spline max err", "Order p_spl"])

assert 3.8 < lin_errs[-2] / lin_errs[-1] < 4.2
assert 14.0 < spl_errs[-2] / spl_errs[-1] < 18.5

fig, axes = figure(1, 2)
xf = np.linspace(0.0, 5.0, 250)
axes[0].plot(xf, fitting.natural_cubic_spline(x_step, y_step, xf), "-", color=COLORS["crimson"], lw=1.7, label="Natural cubic spline (overshoots)")
axes[0].plot(xf, pchip_fn(xf), "-", color=COLORS["teal"], lw=1.8, label="SciPy PchipInterpolator")
axes[0].plot(xf, fitting.piecewise_linear(x_step, y_step, xf), "--", color=COLORS["cobalt"], lw=1.3, label="Piecewise linear")
axes[0].plot(x_step, y_step, "o", color=COLORS["navy"], ms=5)
axes[0].set_xlabel("Time $t$ (s)")
axes[0].set_ylabel("Valve opening fraction")
axes[0].legend(loc="upper left", fontsize=7.6)
panel_label(axes[0], "(a)", "Step response: spline ringing vs. PCHIP")

axes[1].loglog(hs, lin_errs, "o-", color=COLORS["amber"], lw=1.6, label="Piecewise linear $\\mathcal{O}(h^2)$")
axes[1].loglog(hs, spl_errs, "s-", color=COLORS["cobalt"], lw=1.7, label="Cubic spline $\\mathcal{O}(h^4)$")
slope_triangle(axes[1], 0.14, 4.0e-5, 4.0, width_decades=0.35, label="slope $4$", above=True)
axes[1].set_xlabel("Panel spacing $h$")
axes[1].set_ylabel("Maximum error on $\\sin(x)$")
axes[1].legend(loc="lower right", fontsize=7.8)
panel_label(axes[1], "(b)", "$4\\times$ vs. $16\\times$ error drop per halving")

show_figure(fig, "solution_07")

# %% [markdown]
# **Figure S7.1.** (a) Valve step signal showing Gibbs-like corner overshoot of a $C^2$ cubic spline above $1.0$ and below $0.0$, contrasted with monotone `PchipInterpolator`. (b) Log-log error scaling on $\sin(x)$ confirming $\mathcal{O}(h^2)$ linear chords vs. $\mathcal{O}(h^4)$ cubic splines.
#
# ### How to Read Figure S7.1
# - **Panel (a):** Look at the teal `PchipInterpolator` curve on $[2, 3]$: it provides an S-shaped cubic transition with continuous horizontal tangents at $t = 2$ and $t = 3$ without ever crossing $0$ or $1$.
# - **Panel (b):** Notice that on the 33-knot grid ( $h \approx 0.098$ ), the cubic spline achieves $2.41 \times 10^{-7}$ accuracy — nearly **5,000 times** smaller error than piecewise linear ( $1.20 \times 10^{-3}$ ) on the exact same table points.
# - **Key Takeaway:** Use `CubicSpline` on smooth physical property tables (steam enthalpy, viscosity) and `PchipInterpolator` on sharp transitions or bounded fractions.
