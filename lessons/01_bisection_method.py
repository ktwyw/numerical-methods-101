# %% [markdown]
# # Lesson 01: The Bisection Method
#
# **Part I — Numbers, Errors & Root-Finding** | **Prerequisites:** Lesson 00, Intermediate Value Theorem | **Study Time:** ~45 min | **Worked Solutions:** [01_solutions.ipynb](../solutions/01_solutions.ipynb)
#
# ## 1. Learning Objectives and Engineering Problem
#
# **Engineering Problem:** A spherical chemical storage tank of inner radius $R = 1.50\ \text{m}$
# holds $V_{\text{target}} = 5.00\ \text{m}^3$ of liquid solvent. How deep is the liquid $h$?
#
# Geometry gives the liquid volume $V(h) = \frac{\pi h^2}{3}(3R - h)$, which rearranges to a cubic
# equation $f(h) = \frac{\pi h^2}{3}(3R - h) - V_{\text{target}} = 0$. Unlike a quadratic, there is
# no simple square-root formula you would trust on an exam — yet you immediately know the liquid
# depth must lie somewhere between an empty tank ( $h = 0\ \text{m}$, where $f(0) = -5 < 0$ ) and a
# full tank ( $h = 2R = 3.0\ \text{m}$, where $f(3) = +9.14 > 0$ ). **Bisection** turns that simple
# sign change into a guaranteed root-finder.
#
# By the end of this lesson you will be able to:
# 1. Verify a valid **sign-change bracket** $f(a) \cdot f(b) < 0$ using the Intermediate Value Theorem.
# 2. Implement the **bisection method** in a 12-line `for` loop and predict beforehand how many
#    steps $k \ge \log_2\bigl((b - a) / \text{tol}\bigr)$ are needed to reach any desired tolerance.
# 3. Cross-check your loop against `nm101.roots.bisection` and `scipy.optimize.bisect`.
#
# ## 2. Physical Principles and Geometric Picture
#
# Slicing a sphere of radius $R$ horizontally from the bottom $z = 0$ up to liquid height $h \in [0, 2R]$
# integrates circular cross-sections of radius $r(z)^2 = R^2 - (R - z)^2 = 2Rz - z^2$:
#
# $$
# V(h) = \int_0^h \pi (2 R z - z^2)\ \mathrm{d}z = \frac{\pi h^2}{3}(3R - h), \qquad f(h) = \frac{\pi h^2}{3}(3R - h) - V_{\text{target}} = 0. \tag{1.1}
# $$
#
# Whenever a continuous function $f(h)$ has opposite signs at $a$ and $b$, at least one root lies
# inside $[a, b]$. Checking the midpoint $m = (a + b) / 2$ cuts the uncertainty interval in half on
# every single step, so after $k$ evaluations the bracket half-width is:
#
# $$
# \lvert m_k - h^{\ast} \rvert \le \frac{b_0 - a_0}{2^k}. \tag{1.2}
# $$
#
# | Symbol | Meaning | Units |
# | :--- | :--- | :--- |
# | $R, h$ | Tank inner radius and liquid depth from bottom | $\text{m}$ |
# | $V(h), V_{\text{target}}$ | Filled volume at depth $h$ and target volume | $\text{m}^3$ |
# | $[a_k, b_k], m_k$ | Bracket endpoints and midpoint at iteration $k$ | $\text{m}$ |
#
# ### By-Hand 3-Step Walkthrough
#
# With $R = 1.50\ \text{m}$ and $V_{\text{target}} = 5.00\ \text{m}^3$, start with $[a_1, b_1] = [0.00, 3.00]\ \text{m}$
# ( $f(0) = -5.000 < 0$, $f(3) = +9.137 > 0$ ):
# 1. **Step 1:** $m_1 = 1.500\ \text{m}$ (half-full sphere), $f(1.500) = 7.0686 - 5.000 = +2.0686 > 0$.
#    Sign changes between $0.000$ and $1.500$, so keep $[0.000, 1.500]$ (error $\le 0.75\ \text{m}$ ).
# 2. **Step 2:** $m_2 = 0.750\ \text{m}$, $f(0.750) = 2.2089 - 5.000 = -2.7911 < 0$.
#    Sign changes between $0.750$ and $1.500$, so keep $[0.750, 1.500]$ (error $\le 0.375\ \text{m}$ ).
# 3. **Step 3:** $m_3 = 1.125\ \text{m}$, $f(1.125) = 4.4716 - 5.000 = -0.5284 < 0$.
#    Keep $[1.125, 1.500]$ (next midpoint $1.3125\ \text{m}$, error $\le 0.1875\ \text{m}$ ).
#
# ## 3. Inside the Algorithm: A Plain-Loop Function
#
# Here is the entire bisection algorithm in 14 lines of plain Python — no arrays or magic tricks:

# %%
import math


def tank_residual(h: float, R: float = 1.50, V_target: float = 5.00) -> float:
    return (math.pi * h * h / 3.0) * (3.0 * R - h) - V_target


def simple_bisection(f, low: float, high: float, tol: float = 1e-8) -> tuple[float, list]:
    """Halve [low, high] in a plain loop until half-width <= tol."""
    f_low = f(low)
    rows = []
    step = 0
    while True:
        step = step + 1
        mid = 0.5 * (low + high)
        f_mid = f(mid)
        half_width = 0.5 * (high - low)
        rows.append((step, low, high, mid, f_mid, half_width))
        if f_mid == 0.0 or half_width <= tol:
            return mid, rows
        if f_low * f_mid < 0.0:
            high = mid
        else:
            low = mid
            f_low = f_mid


h_loop, hist = simple_bisection(tank_residual, 0.0, 3.0, tol=1e-8)
print_table(
    [[k, f"{a:.4f}", f"{b:.4f}", f"{m:.6f}", f"{fm:+.4f}", f"{hw:.4f}"] for k, a, b, m, fm, hw in hist[:5]],
    ["Step", "low (m)", "high (m)", "mid (m)", "f(mid) (m^3)", "Max Err (m)"],
)
expected_steps = math.ceil(math.log2((3.0 - 0.0) / 1e-8))
print(f"\nConverged to h = {h_loop:.9f} m in {len(hist)} steps (formula ceil(log2(3/1e-8)) = {expected_steps}).")

# Verify our first 3 loop rows match our by-hand calculation
assert abs(hist[0][3] - 1.500) < 1e-12 and abs(hist[0][4] - 2.068583) < 1e-5
assert abs(hist[1][3] - 0.750) < 1e-12 and abs(hist[2][3] - 1.125) < 1e-12
assert len(hist) == expected_steps

# %% [markdown]
# ### Common Beginner Pitfalls
#
# - **Forgetting to check `f(a) * f(b) < 0` first:** If a curve merely touches the axis tangentially
#   (like $f(x) = (x - 1)^2$ ) or has two roots inside $[a, b]$, $f(a)$ and $f(b)$ have the *same*
#   sign and bisection cannot start.
# - **Re-evaluating both endpoints every step:** Notice our loop evaluates `f(mid)` **only once per
#   step** and reuses `f_low`.
#
# ## 4. Using `nm101` Alongside SciPy and Visualizing the Geometry
#
# In daily engineering practice, after checking your bracket, you call `scipy.optimize.bisect(f, a, b)`.
# Let us verify that `nm101.roots.bisection` and `scipy.optimize.bisect` give the exact same depth.

# %%
from scipy.optimize import bisect

from nm101 import roots

res_nm = roots.bisection(tank_residual, 0.0, 3.0, tol=1e-10)
h_scipy = bisect(tank_residual, 0.0, 3.0, xtol=1e-10)

print(f"nm101.roots.bisection : h = {res_nm['root']:.10f} m  ({res_nm['iterations']} steps)")
print(f"scipy.optimize.bisect : h = {h_scipy:.10f} m")
assert abs(res_nm["root"] - h_scipy) < 2e-10
assert abs(tank_residual(res_nm["root"])) < 1e-9

fig, axes = figure(1, 2)

# Panel (a): Spherical tank volume residual f(h) and the first 5 shrinking brackets
h_grid = np.linspace(0.0, 3.0, 250)
f_grid = [tank_residual(float(hv)) for hv in h_grid]
axes[0].plot(h_grid, f_grid, color=COLORS["cobalt"], lw=1.8, label="$f(h) = V(h) - 5.0\\ \\mathrm{m^3}$")
axes[0].axhline(0.0, color=COLORS["ink"], lw=0.8)
axes[0].axvline(res_nm["root"], color=COLORS["crimson"], ls="--", lw=1.1, label=f"Root $h^* = {res_nm['root']:.4f}$ m")
for idx in range(5):
    step_k, a_k, b_k, m_k, _, _ = res_nm["history"][idx]
    y_level = -4.3 + 0.72 * idx
    axes[0].plot([a_k, b_k], [y_level, y_level], "|-", color=COLORS["amber"], lw=1.8, ms=6)
    axes[0].plot(m_k, y_level, "o", color=COLORS["navy"], ms=4.5)
    axes[0].text(b_k + 0.05, y_level, f"$k={step_k}$", fontsize=7.8, va="center", color=COLORS["ink"])
axes[0].set_xlabel("Liquid depth $h$ (m)")
axes[0].set_ylabel("Volume residual $f(h)$ ($\\mathrm{m^3}$)")
axes[0].set_xlim(-0.08, 3.35)
axes[0].legend(loc="upper left")
panel_label(axes[0], "(a)", "First 5 bisection brackets on tank curve")

# Panel (b): Actual error vs guaranteed (b0 - a0) / 2^k upper bound
steps_k = [row[0] for row in res_nm["history"]]
true_errs = [max(abs(row[3] - h_scipy), 1e-16) for row in res_nm["history"]]
bounds_k = [row[5] for row in res_nm["history"]]
axes[1].semilogy(steps_k, bounds_k, "--", color=COLORS["crimson"], lw=1.5, label="Bound $(b_0 - a_0)/2^k$")
axes[1].semilogy(steps_k, true_errs, "o-", color=COLORS["cobalt"], ms=3.5, lw=1.4, label="Actual $|m_k - h^*|$")
axes[1].set_xlabel("Iteration $k$")
axes[1].set_ylabel("Depth error (m)")
axes[1].legend(loc="upper right")
panel_label(axes[1], "(b)", "Guaranteed factor-of-2 error decay")

show_figure(fig, "lesson_01_bisection")

# %% [markdown]
# **Figure 1.1.** (a) Volume residual $f(h) = V(h) - 5.0\ \text{m}^3$ for a $1.50\ \text{m}$ radius
# spherical tank, showing the first five nested brackets $[a_k, b_k]$ (amber bars) and midpoints
# $m_k$ (navy dots) converging on $h^{\ast} = 1.2035\ \text{m}$. (b) Actual midpoint error
# $\lvert m_k - h^{\ast}\rvert$ alongside the strict theoretical ceiling $(b_0 - a_0) / 2^k$, gaining
# one decimal digit every $\log_2(10) \approx 3.32$ steps.
#
# ### How to Read Figure 1.1
# - **Panel (a)** shows why bisection can never wander outside $[0, 3]\ \text{m}$: every bracket sits
#   inside the previous one.
# - **Panel (b)** shows occasional downward dips when a midpoint happens to land unusually close to
#   $h^{\ast}$, yet the curve never crosses above the dashed $(b_0 - a_0) / 2^k$ line.
#
# ## 5. Summary and Self-Check Questions
#
# - Bisection requires only **continuity** and an initial **sign change** $f(a) \cdot f(b) < 0$.
# - Every iteration halves the bracket width, adding **1 binary bit** of accuracy per step ( $\approx 3.32$ steps per decimal digit).
# - It is slower than tangent-line methods (Lesson 02), but it **never diverges**.
#
# <details>
# <summary>Self-Check 1: About how many bisection steps gain 6 decimal digits of accuracy?</summary>
#
# Since $2^{10} = 1024 \approx 10^3$ gives 3 decimal digits in 10 steps, gaining 6 decimal digits
# ( $10^6 \approx 2^{20}$ ) takes **20 bisection steps**.
# </details>
#
# <details>
# <summary>Self-Check 2: What happens if you apply bisection to f(x) = 1 / (x - 1) on [0, 2]?</summary>
#
# Although $f(0) = -1 < 0$ and $f(2) = +1 > 0$, $f(x)$ is **not continuous** on $[0, 2]$: the
# brackets shrink around the vertical asymptote at $x = 1$, which is a pole rather than a root.
# Always verify $f(m)$ is actually approaching zero at the end.
# </details>
#
# <details>
# <summary>Self-Check 3: Can bisection find complex roots like x^2 + 1 = 0?</summary>
#
# No. Ordering inequalities like $f(a) \cdot f(b) < 0$ only make sense for real-valued functions on
# a real interval $[a, b]$.
# </details>
#
# ## 6. Exercises
#
# **Exercise 1.1 [Verify]:** A spherical tank of radius $R = 2.00\ \text{m}$ must be filled to
# exactly $75\%$ of its total capacity $V_{\text{full}} = \frac{4}{3}\pi R^3$. Compute the first
# three bisection midpoints on $[0, 4]\ \text{m}$ by hand, then verify to `tol = 1e-9` with both
# `nm101.roots.bisection` and `scipy.optimize.bisect`.
#
# **Exercise 1.2 [Diagnose]:** Consider $g(x) = (x - 1.2)^2$ on $[0.0, 2.0]$. Explain why calling
# `nm101.roots.bisection(g, 0.0, 2.0)` raises a `ValueError`, whereas differentiating to solve
# $g'(x) = 0$ on $[0.0, 2.0]$ works cleanly. Verify in Python with `try / except ValueError`.
#
# **Exercise 1.3 [Extend]:** In turbulent pipe flow, Colebrook's friction equation for the Darcy
# friction factor $f_D$ at Reynolds number $\mathrm{Re} = 10^5$ and roughness ratio
# $\varepsilon / D = 10^{-3}$ is $F(f_D) = 1/\sqrt{f_D} + 2\log_{10}\bigl(\frac{\varepsilon/D}{3.7} + \frac{2.51}{\mathrm{Re}\sqrt{f_D}}\bigr) = 0$.
# Solve for $f_D \in [0.008, 0.08]$ using `scipy.optimize.bisect` and check how many evaluations
# `nm101.roots.bisection` takes to reach `tol = 1e-10`.
#
# ### References
# - Burden, R. L., Faires, J. D., & Burden, A. M. (2015). *Numerical Analysis* (10th ed., §2.1). Cengage Learning.
# - Chapra, S. C., & Canale, R. P. (2021). *Numerical Methods for Engineers* (8th ed., §5.2). McGraw-Hill.
# - Virtanen, P., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods*, 17, 261–272.
