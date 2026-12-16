# %% [markdown]
# # Worked Solutions — Lesson 07: Piecewise Linear and Cubic Spline Interpolation
#
# Complete step-by-step solutions to Exercises 7.1–7.3.
#
# ## Exercise 7.1 [Verify]: Three-Knot Natural Cubic Spline By Hand
#
# For $(0, 0), (1, 1), (2, 0)$, $h_0 = h_1 = 1$, $M_0 = M_2 = 0$.
# Equation (7.2) at $i = 1$: $1(0) + 2(1 + 1) M_1 + 1(0) = 6\bigl(\frac{0 - 1}{1} - \frac{1 - 0}{1}\bigr) = -12 \implies 4 M_1 = -12 \implies M_1 = -3$.
# On panel $0$ ( $[0, 1]$ ) at $x = 0.5$ ( $\Delta x_r = 0.5$, $\Delta x_l = 0.5$, $y_0 = 0, y_1 = 1$ ):
# $S(0.5) = 0 + \frac{(-3)(0.5)^3}{6} + 0 + \bigl(1 - \frac{-3}{6}\bigr)(0.5) = -\frac{3}{48} + \frac{3}{4} = \frac{11}{16} = 0.6875$.

# %%
from scipy.interpolate import CubicSpline, PchipInterpolator

from nm101 import fitting

xk3 = np.array([0.0, 1.0, 2.0])
yk3 = np.array([0.0, 1.0, 0.0])

s_nm_05 = fitting.natural_cubic_spline(xk3, yk3, 0.5)
s_sp_05 = float(CubicSpline(xk3, yk3, bc_type="natural")(0.5))
print(f"Hand S(0.5) = 0.6875 | nm101 = {s_nm_05:.6f} | SciPy = {s_sp_05:.6f}")

assert abs(s_nm_05 - 11.0 / 16.0) < 1e-15
assert abs(s_nm_05 - s_sp_05) < 1e-15

# %% [markdown]
# ## Exercise 7.2 [Diagnose]: Cubic Spline Corner Overshoot on a Step Signal vs. Monotone PCHIP

# %%
x_step = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
y_step = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])

pchip_fn = PchipInterpolator(x_step, y_step)
for q in (2.5, 3.4):
    v_spl = fitting.natural_cubic_spline(x_step, y_step, q)
    v_lin = fitting.piecewise_linear(x_step, y_step, q)
    v_pch = float(pchip_fn(q))
    print(f"x = {q:.1f}: natural spline = {v_spl:+.4f}, piecewise linear = {v_lin:+.4f}, PCHIP = {v_pch:+.4f}")

spl_34 = fitting.natural_cubic_spline(x_step, y_step, 3.4)
assert spl_34 > 1.05
assert 0.0 <= float(pchip_fn(3.4)) <= 1.0

# %% [markdown]
# ## Exercise 7.3 [Extend]: $\mathcal{O}(h^2)$ Linear vs. $\mathcal{O}(h^4)$ Cubic Spline Grid Refinement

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
    ref_rows.append([nk, f"{h_panel:.4f}", f"{e_lin:.3e}", f"{e_spl:.3e}"])

print_table(ref_rows, ["Knots N", "Panel h", "Linear max err", "CubicSpline max err"])
print(f"Final halving ratios: linear = {lin_errs[-2] / lin_errs[-1]:.2f}x (~4x), cubic spline = {spl_errs[-2] / spl_errs[-1]:.2f}x (~16x)")

assert 3.8 < lin_errs[-2] / lin_errs[-1] < 4.2
assert 14.0 < spl_errs[-2] / spl_errs[-1] < 18.5

fig, axes = figure(1, 2)
xf = np.linspace(0.0, 5.0, 250)
axes[0].plot(xf, fitting.natural_cubic_spline(x_step, y_step, xf), "-", color=COLORS["crimson"], lw=1.7, label="Natural cubic spline (overshoots)")
axes[0].plot(xf, pchip_fn(xf), "-", color=COLORS["teal"], lw=1.8, label="SciPy `PchipInterpolator`")
axes[0].plot(xf, fitting.piecewise_linear(x_step, y_step, xf), "--", color=COLORS["cobalt"], lw=1.3, label="Piecewise linear")
axes[0].plot(x_step, y_step, "o", color=COLORS["navy"], ms=5)
axes[0].set_xlabel("Time $t$ (s)")
axes[0].set_ylabel("Valve opening fraction")
axes[0].legend(loc="upper left", fontsize=7.6)
panel_label(axes[0], "(a)", "Step response: spline ringing vs. PCHIP")

axes[1].loglog(hs, lin_errs, "o-", color=COLORS["amber"], lw=1.6, label="Piecewise linear $\\mathcal{O}(h^2)$")
axes[1].loglog(hs, spl_errs, "s-", color=COLORS["cobalt"], lw=1.7, label="Cubic spline $\\mathcal{O}(h^4)$")
slope_triangle(axes[1], 0.15, 2e-5, 4.0, width_decades=0.35, label="slope $4$", above=False)
axes[1].set_xlabel("Panel spacing $h$")
axes[1].set_ylabel("Maximum error on $\\sin(x)$")
axes[1].legend(loc="lower right", fontsize=7.8)
panel_label(axes[1], "(b)", "$4\\times$ vs. $16\\times$ error drop per halving")

show_figure(fig, "solution_07")

# %% [markdown]
# **Figure S7.1.** (a) Valve step signal showing Gibbs-like corner overshoot of a $C^2$ cubic spline
# above $1.0$ and below $0.0$, contrasted with monotone `PchipInterpolator`. (b) Log–log error scaling
# on $\sin(x)$ confirming $\mathcal{O}(h^2)$ linear chords vs. $\mathcal{O}(h^4)$ cubic splines.
