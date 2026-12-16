# %% [markdown]
# # Worked Solutions — Lesson 09: Trapezoidal and Simpson's Rules for Integration
#
# Complete step-by-step solutions to Exercises 9.1–9.3.
#
# ## Exercise 9.1 [Verify]: $\int_0^{\pi} \sin(x) \mathrm{d}x = 2.0$ for $n = 2$ and $n = 4$ Panels
#
# - $n = 2$ **(**$h = \pi/2$**):** $y = [0, 1, 0]$.
#   Trapezoid $= \frac{\pi/2}{2}[0 + 2(1) + 0] = \frac{\pi}{2} \approx 1.570796$.
#   Simpson $= \frac{\pi/2}{3}[0 + 4(1) + 0] = \frac{2\pi}{3} \approx 2.094395$.
# - $n = 4$ **(**$h = \pi/4$**):** $y = [0, \frac{\sqrt{2}}{2}, 1, \frac{\sqrt{2}}{2}, 0]$.
#   Trapezoid $= \frac{\pi}{8}[2\sqrt{2} + 2] = \frac{\pi(1 + \sqrt{2})}{4} \approx 1.896119$.
#   Simpson $= \frac{\pi}{12}[4\sqrt{2} + 2] = \frac{\pi(1 + 2\sqrt{2})}{6} \approx 2.004560$.

# %%
import math
from scipy.integrate import quad

from nm101 import calculus

t2 = calculus.trapezoid_rule(math.sin, 0.0, math.pi, 2)
t4 = calculus.trapezoid_rule(math.sin, 0.0, math.pi, 4)
s2 = calculus.simpson_rule(math.sin, 0.0, math.pi, 2)
s4 = calculus.simpson_rule(math.sin, 0.0, math.pi, 4)

print(f"Trapezoid : n=2 -> {t2:.6f} (err {abs(2-t2):.4e}), n=4 -> {t4:.6f} (err {abs(2-t4):.4e}, ratio {abs(2-t2)/abs(2-t4):.2f}x)")
print(f"Simpson   : n=2 -> {s2:.6f} (err {abs(2-s2):.4e}), n=4 -> {s4:.6f} (err {abs(2-s4):.4e}, ratio {abs(2-s2)/abs(2-s4):.2f}x)")

assert abs(t2 - 0.5 * math.pi) < 1e-15 and abs(s2 - 2.0 * math.pi / 3.0) < 1e-15
assert 3.8 < (abs(2.0 - t2) / abs(2.0 - t4)) < 4.3
assert 18.0 < (abs(2.0 - s2) / abs(2.0 - s4)) < 22.0

# %% [markdown]
# ## Exercise 9.2 [Diagnose]: Odd-Panel Guard & Endpoint Singularity Slowdown on $\int_0^1 \sqrt{x} \mathrm{d}x$

# %%
odd_caught = False
try:
    calculus.simpson_rule(math.sin, 0.0, math.pi, 5)
except ValueError as err:
    odd_caught = True
    print("Odd-panel guard triggered cleanly:", err)

assert odd_caught

errs_sqrt = [abs(calculus.simpson_rule(math.sqrt, 0.0, 1.0, n) - 2.0 / 3.0) for n in (16, 32, 64)]
ratios_sqrt = [errs_sqrt[0] / errs_sqrt[1], errs_sqrt[1] / errs_sqrt[2]]
print("sqrt(x) Simpson errors (n=16,32,64):", [f"{e:.3e}" for e in errs_sqrt], "| halving ratios:", [round(r, 3) for r in ratios_sqrt])
assert 2.7 < ratios_sqrt[-1] < 3.0  # 2^1.5 ~ 2.828 instead of 16x because f'(0) = infinity

# %% [markdown]
# ## Exercise 9.3 [Extend]: Exact 2-Panel Simpson Integration of Cubic Nitrogen Heat Capacity $C_p(T)$

# %%
cp_n2 = lambda T: 28.90 - 0.00157 * T + 8.08e-6 * (T**2) - 2.87e-9 * (T**3)

dh_simp2 = calculus.simpson_rule(cp_n2, 300.0, 1000.0, n=2)
dh_quad, _ = quad(cp_n2, 300.0, 1000.0)
dh_trap2 = calculus.trapezoid_rule(cp_n2, 300.0, 1000.0, n=2)

print(f"Exact enthalpy change (quad) : {dh_quad:.8f} J/mol")
print(f"Simpson (just n = 2 panels)  : {dh_simp2:.8f} J/mol (|diff| = {abs(dh_simp2 - dh_quad):.2e} J/mol)")
print(f"Trapezoid (n = 2 panels)     : {dh_trap2:.8f} J/mol (|diff| = {abs(dh_trap2 - dh_quad):.2f} J/mol)")

assert abs(dh_simp2 - dh_quad) < 1e-10

fig, axes = figure(1, 2)
ns_list = [4, 8, 16, 32, 64, 128]
e_smooth = [abs(calculus.simpson_rule(math.sin, 0.0, math.pi, n) - 2.0) for n in ns_list]
e_sing = [abs(calculus.simpson_rule(math.sqrt, 0.0, 1.0, n) - 2.0 / 3.0) for n in ns_list]
axes[0].loglog(ns_list, e_smooth, "o-", color=COLORS["cobalt"], lw=1.7, label="Smooth $\\sin(x)$ ($\\propto n^{-4}$)")
axes[0].loglog(ns_list, e_sing, "s--", color=COLORS["crimson"], lw=1.6, label="Endpoint $\\sqrt{x}$ ($\\propto n^{-1.5}$)")
axes[0].set_xlabel("Number of panels $n$")
axes[0].set_ylabel("Simpson absolute error")
axes[0].legend(loc="lower left", fontsize=7.6)
panel_label(axes[0], "(a)", "Infinite slope at $x=0$ slows Simpson")

Ts = np.linspace(300.0, 1000.0, 200)
axes[1].plot(Ts, cp_n2(Ts), color=COLORS["navy"], lw=1.9, label="$C_p(T)$ of $\\mathrm{N}_2$")
axes[1].fill_between(Ts, 0.0, cp_n2(Ts), color=COLORS["sky"], alpha=0.35, label=f"$\\Delta h = {dh_simp2/1000:.3f}$ kJ/mol")
axes[1].plot([300.0, 650.0, 1000.0], [cp_n2(300.0), cp_n2(650.0), cp_n2(1000.0)], "o", color=COLORS["crimson"], ms=6, label="3 Simpson evaluations")
axes[1].set_ylim(25.0, 35.0)
axes[1].set_xlabel("Temperature $T$ (K)")
axes[1].set_ylabel("$C_p(T)$ ($\\mathrm{J/(mol\\cdot K)}$)")
axes[1].legend(loc="upper left", fontsize=7.6)
panel_label(axes[1], "(b)", "3-point Simpson integrates cubic $C_p$ exactly")

show_figure(fig, "solution_09")

# %% [markdown]
# **Figure S9.1.** (a) Simpson's 1/3 convergence rate on smooth $\sin(x)$ ( $\mathcal{O}(n^{-4})$ ) vs.
# endpoint-singular $\sqrt{x}$ ( $\mathcal{O}(n^{-1.5})$ ). (b) Cubic molar heat capacity of nitrogen integrated
# to machine precision using just three temperature evaluations ( $300, 650, 1000\ \text{K}$ ).
