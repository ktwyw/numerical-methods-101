# %% [markdown]
# # Worked Solutions — Lesson 09: Trapezoidal and Simpson's Rules for Integration
#
# **Companion Lesson:** [Lesson 09 — Trapezoidal and Simpson's Rules for Integration](../notebooks/09_trapezoid_and_simpson_integration.ipynb) | **Exercises Covered:** 9.1 [Verify], 9.2 [Diagnose], 9.3 [Extend]
#
# These worked solutions evaluate composite trapezoid and Simpson integrals by hand on $\sin(x)$, diagnose both the odd-panel requirement and how an infinite endpoint slope ( $\sqrt{x}$ at $x = 0$ ) slows Simpson's rule down from $\mathcal{O}(n^{-4})$ to $\mathcal{O}(n^{-1.5})$, and integrate a cubic gas heat-capacity polynomial to 16 digits with just two panels.
#
# ---
#
# ## Exercise 9.1 [Verify]: $\int_0^{\pi} \sin(x) \mathrm{d}x = 2.0$ for $n = 2$ and $n = 4$ Panels
#
# ### Goal and Pocket-Calculator Hand Table
# The exact integral of $\sin(x)$ over one half-wave $[0, \pi]$ is $[-\cos(x)]_0^{\pi} = 2.000000$:
#
# - **Coarse grid** $n = 2$ ( $h = \pi / 2$, nodes $x = [0, \pi / 2, \pi]$ with $y = [0, 1, 0]$ ):
#   - Trapezoid: $I_{\text{trap},2} = \frac{\pi / 2}{2}\bigl[0 + 2(1) + 0\bigr] = \frac{\pi}{2} \approx 1.570796$ (error $0.429204$, or $21.5\%$ ).
#   - Simpson 1/3: $I_{\text{simp},2} = \frac{\pi / 2}{3}\bigl[0 + 4(1) + 0\bigr] = \frac{2\pi}{3} \approx 2.094395$ (error $0.094395$, or $4.7\%$ ).
# - **Refined grid** $n = 4$ ( $h = \pi / 4$, nodes $y = [0, \sqrt{2}/2, 1, \sqrt{2}/2, 0]$ ):
#   - Trapezoid: $I_{\text{trap},4} = \frac{\pi / 4}{2}\bigl[0 + 2(\frac{\sqrt{2}}{2}) + 2(1) + 2(\frac{\sqrt{2}}{2}) + 0\bigr] = \frac{\pi(1 + \sqrt{2})}{4} \approx 1.896119$ (error $0.103881$, dropping by $4.13\times \approx 2^2$ ).
#   - Simpson 1/3: $I_{\text{simp},4} = \frac{\pi / 4}{3}\bigl[0 + 4(\frac{\sqrt{2}}{2}) + 2(1) + 4(\frac{\sqrt{2}}{2}) + 0\bigr] = \frac{\pi(1 + 2\sqrt{2})}{6} \approx 2.004560$ (error $0.004560$, dropping by $20.7\times$, settling toward $2^4 = 16\times$ as $n$ grows).

# %%
import math
from scipy.integrate import quad

from nm101 import calculus

t2 = calculus.trapezoid_rule(math.sin, 0.0, math.pi, 2)
t4 = calculus.trapezoid_rule(math.sin, 0.0, math.pi, 4)
s2 = calculus.simpson_rule(math.sin, 0.0, math.pi, 2)
s4 = calculus.simpson_rule(math.sin, 0.0, math.pi, 4)

print_table(
    [
        ["Trapezoid", f"{t2:.6f}", f"{abs(2.0 - t2):.4e}", f"{t4:.6f}", f"{abs(2.0 - t4):.4e}", f"{abs(2.0 - t2) / abs(2.0 - t4):.2f}x"],
        ["Simpson 1/3", f"{s2:.6f}", f"{abs(2.0 - s2):.4e}", f"{s4:.6f}", f"{abs(2.0 - s4):.4e}", f"{abs(2.0 - s2) / abs(2.0 - s4):.2f}x"],
    ],
    ["Rule", "n=2 Value", "n=2 Error", "n=4 Value", "n=4 Error", "Error Ratio"],
)

assert abs(t2 - 0.5 * math.pi) < 1e-15 and abs(s2 - 2.0 * math.pi / 3.0) < 1e-15
assert 3.8 < (abs(2.0 - t2) / abs(2.0 - t4)) < 4.3
assert 18.0 < (abs(2.0 - s2) / abs(2.0 - s4)) < 22.0

# %% [markdown]
# ### What the Numbers Mean in Practice
# Look how much accuracy a single parabolic arc buys on smooth curves: 4-panel Simpson (`2.004560`, 5 function evaluations) already beats 4-panel trapezoid (`1.896119`) by more than a factor of 22.
#
# ---
#
# ## Exercise 9.2 [Diagnose]: Odd-Panel Guard and Endpoint Singularity Slowdown on $\int_0^1 \sqrt{x} \mathrm{d}x$
#
# ### Goal and Mathematical Diagnosis
# Two common pitfalls with Simpson's 1/3 rule are:
#
# 1. **Odd number of panels (`n = 5`):** Each Simpson parabola spans **two** adjacent panels ( $[x_{2m}, x_{2m+2}]$ ), so an odd panel count leaves an orphan panel at the end. Calling `simpson_rule(..., n=5)` raises a clear `ValueError` (whereas `scipy.integrate.simpson` falls back to a lower-order end panel).
# 2. **Infinite derivative at an endpoint:** Simpson's $\mathcal{O}(h^4)$ error bound $-\frac{b - a}{180} h^4 f^{(4)}(\xi)$ requires a bounded fourth derivative across $[a, b]$. For $f(x) = \sqrt{x}$ on $[0, 1]$ (exact integral $\frac{2}{3}$ ), even the first derivative $f'(x) = \frac{1}{2\sqrt{x}}$ blows up at $x = 0$. On the very first pair of panels $[0, 2 h]$, the error scales like $\int_0^{2h} \sqrt{x} \mathrm{d}x \propto h^{3/2}$, capping the global convergence rate at $p = 1.5$ (halving ratio $2^{1.5} \approx 2.828\times$ instead of $16\times$ ).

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
p_sqrt = calculus.observed_order(errs_sqrt[1], errs_sqrt[2])
print(
    "sqrt(x) Simpson errors (n=16,32,64):",
    [f"{e:.3e}" for e in errs_sqrt],
    "| ratios:",
    [round(r, 3) for r in ratios_sqrt],
    f"| observed p = {p_sqrt:.3f}",
)
assert 2.7 < ratios_sqrt[-1] < 3.0

# %% [markdown]
# ### What the Numbers Mean in Practice
# Whenever `observed_order` drops from `4.0` down to `1.5` (like a laminar pipe-wall profile or square-root orifice flow near $\Delta p = 0$ ), either substitute $x = u^2$ analytically ( $\int_0^1 \sqrt{x} \mathrm{d}x = \int_0^1 2 u^2 \mathrm{d}u$ ) or call adaptive `scipy.integrate.quad`, which automatically clusters tiny subintervals right next to $x = 0$.
#
# ---
#
# ## Exercise 9.3 [Extend]: Exact 2-Panel Simpson Integration of Cubic Nitrogen Heat Capacity $C_p(T)$
#
# ### Goal and Bonus Degree-3 Exactness
# Even though Simpson's 1/3 rule fits a degree-2 **quadratic** through three points $(a, m, b)$, the symmetric integral $\int_{-h}^{+h} x^3 \mathrm{d}x = 0$ vanishes identically, making Simpson's rule **exact for every cubic polynomial** ( $f^{(4)}(T) \equiv 0$ ). Consequently, integrating a 4-term thermodynamic correlation
#
# $$C_p(T) = 28.90 - 1.57 \times 10^{-3} T + 8.08 \times 10^{-6} T^2 - 2.87 \times 10^{-9} T^3\quad [\text{J/(mol}\cdot\text{K)}]$$
#
# from $300\ \text{K}$ to $1000\ \text{K}$ needs only `n = 2` panels (three evaluations at $300, 650, 1000\ \text{K}$ ) to match `scipy.integrate.quad` to machine precision.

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
axes[1].plot(
    [300.0, 650.0, 1000.0],
    [cp_n2(300.0), cp_n2(650.0), cp_n2(1000.0)],
    "o",
    color=COLORS["crimson"],
    ms=6,
    label="3 Simpson evaluations",
)
axes[1].set_ylim(25.0, 35.0)
axes[1].set_xlabel("Temperature $T$ (K)")
axes[1].set_ylabel("$C_p(T)$ ($\\mathrm{J/(mol\\cdot K)}$)")
axes[1].legend(loc="upper left", fontsize=7.6)
panel_label(axes[1], "(b)", "3-point Simpson integrates cubic $C_p$ exactly")

show_figure(fig, "solution_09")

# %% [markdown]
# **Figure S9.1.** (a) Simpson's 1/3 convergence rate on smooth $\sin(x)$ ( $\mathcal{O}(n^{-4})$ ) vs. endpoint-singular $\sqrt{x}$ ( $\mathcal{O}(n^{-1.5})$ ). (b) Cubic molar heat capacity of nitrogen integrated to machine precision using just three temperature evaluations ( $300, 650, 1000\ \text{K}$ ).
#
# ### How to Read Figure S9.1
# - **Panel (a):** By $n = 128$, smooth $\sin(x)$ reaches $4 \times 10^{-10}$ error while $\sqrt{x}$ still sits near $2 \times 10^{-4}$ — six orders of magnitude slower because of the vertical tangent at $x = 0$.
# - **Panel (b):** Evaluating $C_p$ only at the three red dots (`300`, `650`, `1000 K`) with weights `(1, 4, 1) * (350 / 3)` yields $\Delta h = 21{,}424.575\ \text{J/mol}$, matching `scipy.integrate.quad` to machine precision (`3.64e-12 J/mol`).
# - **Key Takeaway:** Simpson's 1/3 rule is exact up to cubics on smooth integrands, while `scipy.integrate.quad` handles endpoint singularities automatically.
