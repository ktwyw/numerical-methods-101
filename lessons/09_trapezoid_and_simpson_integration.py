# %% [markdown]
# # Lesson 09: Trapezoidal and Simpson's Rules for Integration
#
# **Part IV — Numerical Calculus & 1D Optimization** | **Prerequisites:** Lesson 07, definite integrals | **Study Time:** ~45 min | **Worked Solutions:** [09_solutions.ipynb](../solutions/09_solutions.ipynb)
#
# ## 1. Learning Objectives and Engineering Problem
#
# **Engineering Problem:** During the 60-second startup of a cooling-water centrifugal pump, a digital
# flow meter logs volumetric flow rate $Q(t)$ ( $\text{L/s}$ ) every $\Delta t = 5\ \text{s}$
# (`pump_flow_rate.csv`). How many liters of water $V = \int_0^{60} Q(t) \mathrm{d}t$ were pumped
# during startup — and when you integrate a smooth formula like molar heat capacity
# $\Delta H = \int_{T_1}^{T_2} C_p(T) \mathrm{d}T$, why does **Simpson's 1/3 rule** gain **four times**
# as many accurate digits per grid halving as trapezoids?
#
# Unlike differentiation (which subtracts nearby noisy numbers and amplifies jitter), **integration
# adds values together and smooths noise out** — making numerical quadrature one of the most reliable
# tools in engineering.
#
# By the end of this lesson you will be able to:
# 1. Derive and code the **composite trapezoidal rule** ( $1, 2, 2, \dots, 2, 1$ weights) and
#    **Simpson's 1/3 rule** ( $1, 4, 2, 4, \dots, 4, 1$ weights) in 10-line `for` loops.
# 2. Integrate both discrete sensor tables (`pump_flow_rate.csv`) and analytical engineering functions.
# 3. Cross-check your loops against `scipy.integrate.trapezoid`, `scipy.integrate.simpson`, and
#    `scipy.integrate.quad`.
#
# ## 2. Physical Principles and Geometric Picture
#
# Dividing $[a, b]$ into $n$ equal panels of width $h = (b - a) / n$ with grid points $x_i = a + i h$:
# - **Composite Trapezoidal Rule** connects each pair $(x_i, y_i)$ and $(x_{i+1}, y_{i+1})$ with a
#   straight line and sums the trapezoid areas ( $\mathcal{O}(h^2)$ global error):
#
# $$
# I_{\text{trap}} = \frac{h}{2}\Bigl[y_0 + 2 y_1 + 2 y_2 + \cdots + 2 y_{n-1} + y_n\Bigr]. \tag{9.1}
# $$
#
# - **Composite Simpson's 1/3 Rule** (requiring an **even** number of panels $n$ ) fits a smooth
#   parabola across every pair of adjacent panels $[x_{2k}, x_{2k+2}]$ ( $\mathcal{O}(h^4)$ global error):
#
# $$
# I_{\text{Simp}} = \frac{h}{3}\Bigl[y_0 + 4 y_1 + 2 y_2 + 4 y_3 + \cdots + 2 y_{n-2} + 4 y_{n-1} + y_n\Bigr]. \tag{9.2}
# $$
#
# | Symbol | Meaning | Pump Startup Units |
# | :--- | :--- | :--- |
# | $n, h = (b - a)/n$ | Number of panels and time spacing $\Delta t$ | Dimensionless; $\text{s}$ |
# | $Q(t_i)$ | Volumetric flow rate at sample $i$ | $\text{L/s}$ |
# | $V = \int_0^{60} Q(t) \mathrm{d}t$ | Total water volume discharged over $60\ \text{s}$ | $\text{L}$ |
#
# ### By-Hand 2-Panel Walkthrough on $\int_0^2 x^3 \mathrm{d}x = \frac{2^4}{4} = 4.0000$
#
# With $n = 2$ panels ( $h = 1.0$ ), sample $x = [0, 1, 2] \implies y = [0, 1, 8]$:
# 1. **Trapezoid (2 panels):** $\frac{1.0}{2}[0 + 2(1) + 8] = 0.5 \times 10 = 5.0000$ (error $= 1.0$ ).
# 2. **Simpson's 1/3 (2 panels):** $\frac{1.0}{3}[0 + 4(1) + 8] = \frac{12}{3} = 4.0000$ (**exact** —
#    even though Simpson fits a *quadratic*, symmetric odd-degree cancellation makes it exact for all
#    **cubics** too).
#
# ## 3. Inside the Algorithm: A Plain-Loop Function
#
# Notice how both formulas are simple weighted `for`-loop sums over the interior grid points:

# %%
def simple_trapezoid(f, a: float, b: float, n: int) -> float:
    """Composite trapezoidal rule in 7 lines of plain loop code."""
    h = (b - a) / n
    total = 0.5 * (f(a) + f(b))
    for i in range(1, n):
        total = total + f(a + i * h)
    return h * total


def simple_simpson(f, a: float, b: float, n: int) -> float:
    """Composite Simpson 1/3 rule in 9 lines (n must be even)."""
    if n % 2 != 0:
        raise ValueError("Simpson's 1/3 rule needs an even number of panels n.")
    h = (b - a) / n
    total = f(a) + f(b)
    for i in range(1, n):
        weight = 4.0 if (i % 2 == 1) else 2.0
        total = total + weight * f(a + i * h)
    return (h / 3.0) * total


assert abs(simple_trapezoid(lambda x: x**3, 0.0, 2.0, 2) - 5.0) < 1e-15
assert abs(simple_simpson(lambda x: x**3, 0.0, 2.0, 2) - 4.0) < 1e-15
print("2-panel cubic check passed: Trapezoid = 5.0, Simpson = 4.0 (exact = 4.0)")

# %% [markdown]
# ### Common Beginner Pitfalls
#
# - **Confusing number of *points* with number of *panels*:** `13` logged data points span `12` panels
#   ( $n = N_{\text{pts}} - 1$ ). Because `12` is **even**, `13` points (an **odd** point count) fit
#   Simpson's 1/3 rule cleanly without leaving a leftover panel.
# - **Applying formula (9.2) to unevenly spaced time stamps:** If a logger records at irregular intervals
#   ( $t = 0, 2, 9, 11\ \text{s}$ ), use panel-by-panel trapezoids `nm101.calculus.trapezoid_table` or
#   `scipy.integrate.trapezoid(y, x)`.
#
# ## 4. Using `nm101` Alongside SciPy and Visualizing the Geometry
#
# Let us integrate the 13-point pump startup log `pump_flow_rate.csv` and compare against
# `scipy.integrate.trapezoid`, `scipy.integrate.simpson`, and the exact integral of the smooth
# startup curve via `scipy.integrate.quad`.

# %%
from scipy.integrate import quad, simpson, trapezoid

from nm101 import calculus, datasets

pump = datasets.load("pump_flow_rate.csv")
t_s = pump["time_s"]
q_ls = pump["flow_L_s"]

q_smooth = lambda t: 18.0 * (1.0 - np.exp(-t / 15.0)) * (1.0 + 0.12 * np.sin(np.pi * t / 60.0))
v_exact, _ = quad(q_smooth, 0.0, 60.0)

v_trap_nm = calculus.trapezoid_table(t_s, q_ls)
v_trap_sp = float(trapezoid(q_ls, x=t_s))
v_simp_nm = calculus.simpson_table(t_s, q_ls)
v_simp_sp = float(simpson(q_ls, x=t_s))

print(f"Exact startup volume (quad) : {v_exact:.4f} L")
print(f"Trapezoid (nm101 / SciPy)   : {v_trap_nm:.4f} L / {v_trap_sp:.4f} L  (error = {abs(v_trap_nm - v_exact):.4f} L)")
print(f"Simpson   (nm101 / SciPy)   : {v_simp_nm:.4f} L / {v_simp_sp:.4f} L  (error = {abs(v_simp_nm - v_exact):.4f} L)")

assert abs(v_trap_nm - v_trap_sp) < 1e-11
assert abs(v_simp_nm - v_simp_sp) < 1e-11
assert abs(v_simp_nm - v_exact) < 0.05 * abs(v_trap_nm - v_exact)

fig, axes = figure(1, 2)

# Panel (a): Pump startup flow curve and shaded trapezoid panels
t_fine = np.linspace(0.0, 60.0, 300)
axes[0].plot(t_fine, q_smooth(t_fine), color=COLORS["navy"], lw=1.9, label="True startup ramp $Q(t)$")
axes[0].fill_between(t_s, 0.0, q_ls, color=COLORS["sky"], alpha=0.35, label="12 trapezoid panels")
for ti, qi in zip(t_s, q_ls):
    axes[0].plot([ti, ti], [0.0, qi], ":", color=COLORS["cobalt"], lw=0.8)
axes[0].plot(t_s, q_ls, "o-", color=COLORS["crimson"], ms=4.5, lw=1.2, label="Meter logs ($\\Delta t = 5$ s)")
axes[0].set_xlabel("Time $t$ (s)")
axes[0].set_ylabel("Flow rate $Q$ (L/s)")
axes[0].legend(loc="lower right", fontsize=7.8)
panel_label(axes[0], "(a)", f"Pump startup volume $V = {v_simp_nm:.1f}$ L")

# Panel (b): O(h^2) Trapezoid vs O(h^4) Simpson convergence as panel count n doubles
n_panels = [2, 4, 8, 16, 32, 64, 128]
hs = [60.0 / n for n in n_panels]
e_tr = [abs(calculus.trapezoid_rule(q_smooth, 0.0, 60.0, n) - v_exact) for n in n_panels]
e_si = [abs(calculus.simpson_rule(q_smooth, 0.0, 60.0, n) - v_exact) for n in n_panels]

axes[1].loglog(hs, e_tr, "o-", color=COLORS["amber"], lw=1.6, label="Trapezoid $\\mathcal{O}(h^2)$")
axes[1].loglog(hs, e_si, "s-", color=COLORS["cobalt"], lw=1.7, label="Simpson 1/3 $\\mathcal{O}(h^4)$")
slope_triangle(axes[1], 1.2, 2e-5, 4.0, width_decades=0.5, label="$h^4$", above=False)
axes[1].set_xlabel("Panel width $h = \\Delta t$ (s)")
axes[1].set_ylabel("Volume error $|V_n - V_{\\mathrm{exact}}|$ (L)")
axes[1].legend(loc="lower right")
panel_label(axes[1], "(b)", "Simpson gains $16\\times$ accuracy per halving")

show_figure(fig, "lesson_09_integration")

# %% [markdown]
# **Figure 9.1.** (a) Centrifugal pump startup flow rate $Q(t)$ logged at $5\ \text{s}$ intervals over
# $60\ \text{s}$ (`pump_flow_rate.csv`): straight-top trapezoids slightly undercut the concave startup
# arch ( $878.74\ \text{L}$ vs. $881.42\ \text{L}$ ), while 12-panel Simpson parabolas match the exact
# discharged volume to within $0.012\ \text{L}$. (b) Log–log convergence confirming $\mathcal{O}(h^2)$
# ( $4\times$ error drop per halving) for Trapezoid and $\mathcal{O}(h^4)$ ( $16\times$ drop per halving)
# for Simpson's 1/3 rule.
#
# ### How to Read Figure 9.1
# - Contrast **Panel (b)** with Lesson 08's V-curve: integration error drops smoothly toward $10^{-12}$
#   without flying back up because **summing positive terms does not suffer subtractive cancellation**.
#
# ## 5. Summary and Self-Check Questions
#
# - Use `scipy.integrate.trapezoid` (or `simpson` for even uniform panels) when you have **discrete experimental data tables**.
# - Use `scipy.integrate.quad` when you have a **callable Python function** $f(x)$ — it automatically adapts subintervals to reach $\approx 10^{-12}$ accuracy.
# - Doubling $n$ divides Trapezoid error by $2^2 = 4$ and Simpson 1/3 error by $2^4 = 16$.
#
# <details>
# <summary>Self-Check 1: Why does Simpson's 1/3 rule require an even number of panels n?</summary>
#
# Each parabola passes through **3 points**, spanning **2 adjacent panels** $[x_{2k}, x_{2k+2}]$. Tiling
# the whole interval $[a, b]$ with 2-panel pairs without overlap or gaps requires $n$ to be a multiple of 2.
# </details>
#
# <details>
# <summary>Self-Check 2: What should you do if a lab logger gives you an ODD number of uniform panels (say n = 11)?</summary>
#
# Apply Simpson's 1/3 rule across the first $10$ panels and either add a single Simpson 3/8 cubic rule
# across the last 3 panels or a single trapezoid across the last panel (`scipy.integrate.simpson`
# handles odd panel counts automatically).
# </details>
#
# <details>
# <summary>Self-Check 3: Why did our 12-panel trapezoid slightly UNDERESTIMATE the pump volume in Figure 9.1(a)?</summary>
#
# Because $Q(t)$ curves **downward** ( $Q''(t) < 0$, concave arch) during startup, every straight chord
# connecting two points on a downward-curving arch sits slightly *below* the curve.
# </details>
#
# ## 6. Exercises
#
# **Exercise 9.1 [Verify]:** Integrate $I = \int_0^{\pi} \sin(x) \mathrm{d}x = 2.0$ by hand with $n = 2$
# panels and $n = 4$ panels using both Trapezoid and Simpson's 1/3 rules, then verify your numbers and
# the $4\times$ / $16\times$ error-reduction ratios with `nm101.calculus`.
#
# **Exercise 9.2 [Diagnose]:** Try calling `nm101.calculus.simpson_rule(math.sin, 0.0, math.pi, n=5)`
# inside `try / except ValueError` to verify the odd-panel guard; then evaluate $\int_0^1 \sqrt{x} \mathrm{d}x = 2/3$
# at $n = 16, 32, 64$ with `simpson_rule` and observe that its convergence ratio drops from $16\times$
# down toward $2^{1.5} \approx 2.83\times$ because $\sqrt{x}$ has an infinite slope at $x = 0$.
#
# **Exercise 9.3 [Extend]:** The ideal-gas molar heat capacity of nitrogen ( $\text{J}/(\text{mol}\cdot\text{K})$ )
# from $300\ \text{K}$ to $1000\ \text{K}$ is $C_p(T) = 28.90 - 0.00157 T + 8.08 \times 10^{-6} T^2 - 2.87 \times 10^{-9} T^3$.
# Compute the enthalpy change $\Delta h = \int_{300}^{1000} C_p(T) \mathrm{d}T$ ( $\text{J/mol}$ ) using
# `nm101.calculus.simpson_rule` with **just** $n = 2$ **panels**, and verify against `scipy.integrate.quad`
# that $n = 2$ Simpson is **completely exact** on this cubic polynomial.
#
# ### References
# - Burden, R. L., Faires, J. D., & Burden, A. M. (2015). *Numerical Analysis* (10th ed., §4.4). Cengage Learning.
# - Chapra, S. C., & Canale, R. P. (2021). *Numerical Methods for Engineers* (8th ed., §§21.1–21.2). McGraw-Hill.
# - Recktenwald, G. W. (2000). *Numerical Methods with MATLAB: Implementations and Applications* (§11.1–11.2). Prentice Hall.
