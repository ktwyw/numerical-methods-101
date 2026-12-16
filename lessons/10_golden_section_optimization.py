# %% [markdown]
# # Lesson 10: 1D Optimization with Golden-Section Search
#
# **Part IV — Numerical Calculus & 1D Optimization** | **Prerequisites:** Lesson 01, single-variable extrema | **Study Time:** ~45 min | **Worked Solutions:** [10_solutions.ipynb](../solutions/10_solutions.ipynb)
#
# ## 1. Learning Objectives and Engineering Problem
#
# **Engineering Problem:** You are insulating a $50\ \text{m}$ outdoor steam pipe ( $r_1 = 0.05\ \text{m}$,
# steam at $180\ ^\circ\text{C}$, winter air at $10\ ^\circ\text{C}$ ). Thin fiberglass insulation wastes
# expensive steam heat, while thick insulation costs too much to buy and install. Because cylindrical
# conduction resistance involves $\ln\bigl((r_1 + x)/r_1\bigr)$ plus outer convection at radius $r_1 + x$,
# differentiating the total annual cost $C(x)$ by hand is messy. How can we find the cost-minimizing
# insulation thickness $x^{\ast}$ inside $[0.005, 0.20]\ \text{m}$ **using only cost evaluations, with
# zero derivatives**?
#
# Just as **Bisection** (Lesson 01) brackets a root using two endpoints, **Golden-Section Search**
# brackets a **minimum** using two interior probe points placed at the golden ratio
# $\tau = (\sqrt{5} - 1)/2 \approx 0.61803$ so every step reuses one previous evaluation.
#
# By the end of this lesson you will be able to:
# 1. Explain why bracketing a minimum requires **interior comparisons** ( $f(x_1)$ vs. $f(x_2)$ inside
#    $[a, b]$ ) rather than just endpoint signs.
# 2. Implement **golden-section minimization** in a 16-line `for` loop that evaluates $f(x)$ only
#    **once per iteration** after initialization.
# 3. Verify your optimum thickness against `nm101.calculus.golden_section_min` and
#    `scipy.optimize.minimize_scalar`.
#
# ## 2. Physical Principles and Geometric Picture
#
# For a pipe of length $L = 50\ \text{m}$ and outer metal radius $r_1 = 0.05\ \text{m}$ wrapped in
# insulation of thickness $x$ (conductivity $k = 0.040\ \text{W}/(\text{m}\cdot\text{K})$, outer
# convection $h_o = 12.0\ \text{W}/(\text{m}^2\cdot\text{K})$ ), the radial heat loss $\dot{Q}(x)$ and
# annualized total cost $C(x)$ ( $\text{USD/yr}$ ) are:
#
# $$
# \dot{Q}(x) = \frac{2\pi L (T_s - T_\infty)}{\dfrac{\ln((r_1 + x)/r_1)}{k} + \dfrac{1}{h_o (r_1 + x)}},
# \qquad
# C(x) = c_{\text{heat}} \dot{Q}(x) + c_{\text{ins}} \pi L\bigl[(r_1 + x)^2 - r_1^2\bigr]. \tag{10.1}
# $$
#
# On any **unimodal** (single-valley) bowl over $[a, b]$, placing two symmetric probes
# $x_1 = b - \tau (b - a)$ and $x_2 = a + \tau (b - a)$ with $\tau = (\sqrt{5} - 1)/2 \approx 0.618034$
# satisfies $\tau^2 = 1 - \tau \approx 0.381966$:
# - If $C(x_1) < C(x_2)$, the minimum cannot lie to the right of $x_2$, so discard $(x_2, b]$ — and the
#   old probe $x_1$ automatically sits at the exact golden position $x_2^{\text{new}}$ of $[a, x_2]$.
# - Each step shrinks the bracket to $\tau \approx 61.8\%$ of its previous width.
#
# | Symbol | Meaning | Value / Units |
# | :--- | :--- | :--- |
# | $x, r_2 = r_1 + x$ | Insulation thickness and outer insulation radius | $\text{m}$ |
# | $c_{\text{heat}}, c_{\text{ins}}$ | Annual steam-heat cost per watt and annualized insulation cost per $\text{m}^3$ | $0.35\ \text{USD}/(\text{W}\cdot\text{yr})$; $180\ \text{USD}/(\text{m}^3\cdot\text{yr})$ |
# | $\tau = (\sqrt{5}-1)/2$ | Golden-section shrinkage factor per iteration | $0.6180339887$ |
#
# ### By-Hand 2-Step Walkthrough on a Simple Toy Cost $g(x) = (x - 2)^2$ over $[0, 5]$
#
# 1. **Initial probes:** $x_1 = 5 - 0.6180(5) = 1.9098$ ( $g = 0.0081$ ),
#    $x_2 = 0 + 0.6180(5) = 3.0902$ ( $g = 1.1885$ ). Since $g(x_1) < g(x_2)$, discard $(3.0902, 5] \implies [0, 3.0902]$.
# 2. **Step 2 (reuse** $x_1$ **as new** $x_2 = 1.9098$**):** Only **one** new probe needed:
#    $x_1^{\text{new}} = 3.0902 - 0.6180(3.0902) = 1.1803$ ( $g = 0.6718$ ). Now $g(x_1^{\text{new}}) > g(x_2^{\text{new}})$,
#    so discard $[0, 1.1803) \implies [1.1803, 3.0902]$ (width shrunk to $0.618^2 \times 5 = 1.9098$ ).
#
# ## 3. Inside the Algorithm: A Plain-Loop Function
#
# Here is the complete golden-section loop and our steam-pipe economic model:

# %%
import math


def pipe_annual_cost(x: float) -> tuple[float, float, float]:
    """Return (total_cost, heat_cost, insulation_cost) in USD/yr for thickness x (m)."""
    L, r1 = 50.0, 0.05
    dT = 180.0 - 10.0
    k_ins, h_out = 0.040, 12.0
    c_heat, c_ins = 0.35, 180.0

    r2 = r1 + x
    R_cond = math.log(r2 / r1) / k_ins
    R_conv = 1.0 / (h_out * r2)
    q_watts = (2.0 * math.pi * L * dT) / (R_cond + R_conv)
    vol_ins = math.pi * L * (r2 * r2 - r1 * r1)
    heat_cost = c_heat * q_watts
    ins_cost = c_ins * vol_ins
    return heat_cost + ins_cost, heat_cost, ins_cost


def simple_golden_min(f, low: float, high: float, tol: float = 1e-8) -> tuple[float, int]:
    """Golden-section minimization using one new f(x) call per while-loop step."""
    tau = 0.5 * (math.sqrt(5.0) - 1.0)
    x1 = high - tau * (high - low)
    x2 = low + tau * (high - low)
    f1, f2 = f(x1), f(x2)
    steps = 0
    while (high - low) > tol:
        steps = steps + 1
        if f1 < f2:
            high = x2
            x2, f2 = x1, f1
            x1 = high - tau * (high - low)
            f1 = f(x1)
        else:
            low = x1
            x1, f1 = x2, f2
            x2 = low + tau * (high - low)
            f2 = f(x2)
    return 0.5 * (low + high), steps


cost_only = lambda x: pipe_annual_cost(x)[0]
x_opt_loop, n_steps = simple_golden_min(cost_only, 0.005, 0.20, tol=1e-9)
c_min, c_h, c_i = pipe_annual_cost(x_opt_loop)
print(f"Optimal insulation thickness x* = {x_opt_loop * 100:.2f} cm in {n_steps} steps")
print(f"Minimum annual cost = {c_min:.2f} USD/yr (steam loss = {c_h:.2f}, insulation = {c_i:.2f})")

assert abs(0.6180339887**n_steps * (0.20 - 0.005)) <= 1e-9

# %% [markdown]
# ### Common Beginner Pitfalls
#
# - **Recomputing both** $x_1$ **and** $x_2$ **from scratch at every step:** That doubles the cost and wastes
#   the whole point of choosing $\tau = 0.61803$ instead of $0.50$.
# - **Multiple local valleys:** Golden-section search assumes **unimodality** (one valley inside $[a, b]$ ).
#   Always plot a quick 50-point scan of $C(x)$ first to be sure your design range has a single minimum.
#
# ## 4. Using `nm101` Alongside SciPy and Visualizing the Geometry
#
# In `scipy.optimize.minimize_scalar`, `method="bounded"` combines golden-section bracketing with fast
# parabolic interpolation (Brent's method). Let us compare both on our steam pipe.

# %%
from scipy.optimize import minimize_scalar

from nm101 import calculus

res_nm = calculus.golden_section_min(cost_only, 0.005, 0.20, tol=1e-10)
res_sp = minimize_scalar(cost_only, bounds=(0.005, 0.20), method="bounded", options={"xatol": 1e-10})

print(f"nm101 golden_section_min : x* = {res_nm['x_min']*100:.6f} cm, C* = {res_nm['f_min']:.4f} USD/yr ({res_nm['iterations']} steps)")
print(f"SciPy minimize_scalar    : x* = {res_sp.x*100:.6f} cm, C* = {res_sp.fun:.4f} USD/yr ({res_sp.nfev} evals)")

assert abs(res_nm["x_min"] - res_sp.x) < 1e-7
assert abs(res_nm["f_min"] - res_sp.fun) < 1e-9

fig, axes = figure(1, 2)

# Panel (a): Engineering trade-off curve (falling heat loss + rising capital cost = U-shaped total cost)
xs_m = np.linspace(0.005, 0.20, 250)
totals, heats, insuls = zip(*(pipe_annual_cost(float(xv)) for xv in xs_m))
axes[0].plot(xs_m * 100, heats, "--", color=COLORS["crimson"], lw=1.5, label="Steam heat-loss cost")
axes[0].plot(xs_m * 100, insuls, "-.", color=COLORS["teal"], lw=1.5, label="Insulation capital cost")
axes[0].plot(xs_m * 100, totals, "-", color=COLORS["navy"], lw=2.0, label="Total annual cost $C(x)$")
axes[0].plot(res_nm["x_min"] * 100, res_nm["f_min"], "*", color=COLORS["amber"], ms=11, label=f"Optimum $x^* = {res_nm['x_min']*100:.2f}$ cm")
axes[0].set_xlabel("Insulation thickness $x$ (cm)")
axes[0].set_ylabel("Annualized cost (USD/yr)")
axes[0].legend(loc="upper right", fontsize=7.6)
panel_label(axes[0], "(a)", "Economic pipe-insulation trade-off")

# Panel (b): First 6 golden-section brackets + exponential (0.618)^k bracket decay
ks = [r[0] for r in res_nm["history"]]
widths_cm = [r[4] * 100 for r in res_nm["history"]]
tau_val = 0.5 * (math.sqrt(5.0) - 1.0)
theory_cm = [(0.20 - 0.005) * 100 * (tau_val ** (k - 1)) for k in ks]

axes[1].semilogy(ks, widths_cm, "o-", color=COLORS["cobalt"], ms=3.4, lw=1.5, label="Bracket width $(b_k - a_k)$")
axes[1].semilogy(ks, theory_cm, "--", color=COLORS["crimson"], lw=1.3, label="Exact $(b_0 - a_0)\\,\\tau^{k-1}$")
axes[1].set_xlabel("Iteration $k$")
axes[1].set_ylabel("Remaining bracket width (cm)")
axes[1].legend(loc="upper right")
panel_label(axes[1], "(b)", "Golden-ratio $(0.618)^k$ bracket shrinkage")

show_figure(fig, "lesson_10_golden_section")

# %% [markdown]
# **Figure 10.1.** (a) Annualized steam-pipe cost breakdown: falling conductive heat loss (dashed red)
# plus rising fiberglass volume cost (dash-dot green) forms a clear economic minimum at
# $x^{\ast} = 7.27\ \text{cm}$ ( $1{,}163.42\ \text{USD/yr}$, cutting bare-pipe heat loss by $> 80\%$ ).
# (b) Semilog decay of the uncertainty bracket width at exact rate $\tau = 0.61803$ per step.
#
# ### How to Read Figure 10.1
# - In **Panel (a)**, notice how flat the bottom of the total cost bowl is between $6.0\ \text{cm}$ and
#   $8.8\ \text{cm}$: manufacturing standard $7.5\ \text{cm}$ ( $75\ \text{mm}$ ) pipe lagging costs within
#   $1.10\ \text{USD/yr}$ of the mathematical optimum.
# - In **Panel (b)**, since $0.618^{4.8} \approx 0.1$, golden-section search gains one decimal digit of
#   bracket precision every $\approx 4.8$ evaluations.
#
# ## 5. Summary and Self-Check Questions
#
# - **Golden-section search** finds a 1D minimum on $[a, b]$ without derivatives, shrinking the bracket by $\tau \approx 0.618$ at every step with just **one** new function call.
# - To **maximize** a profit or efficiency function $\eta(x)$, simply minimize $-\eta(x)$.
# - In SciPy, `scipy.optimize.minimize_scalar(f, bounds=(a, b), method="bounded")` accelerates golden-section brackets with quadratic parabola fits near the bottom of the bowl.
#
# <details>
# <summary>Self-Check 1: Why can we NOT narrow a minimum bracket using only TWO points (left endpoint a and midpoint m)?</summary>
#
# Knowing $f(m) < f(a)$ leaves open whether the curve is still going *down* to the right of $m$ or has
# already turned *up* between $a$ and $m$. You need **two interior points** $a < x_1 < x_2 < b$ (four
# points total) to know which outer wing cannot hold the valley bottom.
# </details>
#
# <details>
# <summary>Self-Check 2: How do you maximize pump efficiency eta(Q) using golden_section_min?</summary>
#
# Pass `lambda Q: -eta(Q)` to `golden_section_min`: the flow rate $Q^{\ast}$ that minimizes $-\eta(Q)$
# maximizes $\eta(Q)$, and the maximum efficiency is `-res["f_min"]`.
# </details>
#
# <details>
# <summary>Self-Check 3: Why did SciPy's minimize_scalar need only ~12 evaluations compared with ~46 golden-section steps?</summary>
#
# Near a smooth minimum, $C(x)$ looks almost exactly like a **parabola**. `method="bounded"` fits a
# 3-point parabola whenever safe (converging superlinearly) and falls back to a golden-section step only
# when the parabola jumps too close to a bracket wall.
# </details>
#
# ## 6. Exercises
#
# **Exercise 10.1 [Verify]:** Perform two golden-section steps by hand on $f(x) = x^2 - 6x + 11$ over
# $[0, 5]$ (exact minimum at $x^{\ast} = 3, f^{\ast} = 2$ ), then verify your bracket after step 2 and
# the converged minimum to `tol = 1e-10` using `nm101.calculus.golden_section_min`.
#
# **Exercise 10.2 [Diagnose]:** In heat transfer, adding thin plastic insulation ( $k = 0.18\ \text{W}/(\text{m}\cdot\text{K})$ )
# to a *very thin* electrical wire ( $r_1 = 0.002\ \text{m}$, $h_o = 15\ \text{W}/(\text{m}^2\cdot\text{K})$ )
# actually **increases** heat loss $\dot{Q}(x)$ up to the **critical radius of insulation**
# $r_{\text{crit}} = k / h_o = 0.012\ \text{m}$ ( $x_{\text{crit}} = 0.010\ \text{m}$ ) before decreasing.
# Use `golden_section_min` on $-\dot{Q}(x)$ over $[0.0, 0.04]\ \text{m}$ to locate the maximum heat-loss
# thickness and verify it equals $k / h_o - r_1 = 0.010\ \text{m}$.
#
# **Exercise 10.3 [Extend]:** Design a closed cylindrical chemical storage can of fixed volume
# $V = 1.00\ \text{m}^3$ ( $h = V / (\pi r^2)$ ) whose weld-plus-sheet fabrication cost is
# $C(r) = 120 (2\pi r^2 + 2\pi r h) + 45 (4\pi r + h)$ USD (end/wall steel at $120\ \text{USD/m}^2$
# plus circular and axial seam welds at $45\ \text{USD/m}$ ). Find the optimal radius $r^{\ast} \in [0.2, 1.5]\ \text{m}$
# with both `nm101.calculus.golden_section_min` and `scipy.optimize.minimize_scalar`.
#
# ### References
# - Brent, R. P. (1973). *Algorithms for Minimization Without Derivatives* (Ch. 5). Prentice-Hall.
# - Chapra, S. C., & Canale, R. P. (2021). *Numerical Methods for Engineers* (8th ed., §13.1). McGraw-Hill.
# - Kiefer, J. (1953). Sequential minimax search for a maximum. *Proceedings of the American Mathematical Society*, 4(3), 502–506.
