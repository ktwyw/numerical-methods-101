# %% [markdown]
# # Lesson 02: Newton-Raphson and Secant Root-Finding
#
# **Part I — Numbers, Errors & Root-Finding** | **Prerequisites:** Lesson 01, first derivatives | **Study Time:** ~50 min | **Worked Solutions:** [02_solutions.ipynb](../solutions/02_solutions.ipynb)
#
# ## 1. Learning Objectives and Engineering Problem
#
# **Engineering Problem:** Carbon dioxide ( $\mathrm{CO}_2$ ) is compressed into a gas cylinder at
# temperature $T = 320\ \text{K}$ and pressure $P = 6.0\ \text{MPa}$. The ideal-gas law predicts a
# molar volume $v_{\text{ideal}} = R T / P = 4.434 \times 10^{-4}\ \text{m}^3/\text{mol}$, but at
# $6\ \text{MPa}$ intermolecular attraction pulls molecules markedly closer together. Using the
# **van der Waals equation of state**, what is the true molar volume $v$, and how can we reach all
# 15 digits of accuracy in just **5 steps** instead of 35 bisection steps?
#
# Bisection uses only the *sign* ( $+$ or $-$ ) of $f(x)$, throwing away its magnitude and slope.
# **Newton–Raphson** slides down the local tangent line to the horizontal axis, roughly **doubling**
# the number of accurate decimal digits on every single step. When differentiating $f(x)$ by hand is
# tedious, the **secant method** draws a chord through the last two points instead.
#
# By the end of this lesson you will be able to:
# 1. Derive the **Newton–Raphson** update $x_{k+1} = x_k - f(x_k) / f'(x_k)$ from a tangent line
#    and trace two steps by hand starting from the ideal-gas guess.
# 2. Replace $f'(x_k)$ by a two-point chord slope to implement the derivative-free **secant method**.
# 3. Recognize when a flat slope $f'(x_k) \approx 0$ sends Newton flying off course, and use
#    `scipy.optimize.root_scalar` safely in engineering calculations.
#
# ## 2. Physical Principles and Geometric Picture
#
# For $\mathrm{CO}_2$ ( $a = 0.3658\ \text{Pa}\cdot\text{m}^6/\text{mol}^2$,
# $b = 4.267 \times 10^{-5}\ \text{m}^3/\text{mol}$, $R = 8.31446\ \text{J}/(\text{mol}\cdot\text{K})$ ),
# the van der Waals equation of state writes pressure plus cohesion pressure times free volume equal
# to $R T$:
#
# $$
# f(v) = \left(P + \frac{a}{v^2}\right)(v - b) - R T = 0, \qquad
# f'(v) = P - \frac{a}{v^2} + \frac{2 a b}{v^3}. \tag{2.1}
# $$
#
# Drawing the tangent line $y = f(v_k) + f'(v_k)(v - v_k)$ at $(v_k, f(v_k))$ and setting $y = 0$
# gives **Newton's step**; replacing $f'(v_k)$ by the chord through $(v_{k-1}, f(v_{k-1}))$ and
# $(v_k, f(v_k))$ gives the **secant step**:
#
# $$
# v_{k+1}^{\text{Newton}} = v_k - \frac{f(v_k)}{f'(v_k)}, \qquad
# v_{k+1}^{\text{secant}} = v_k - f(v_k)\frac{v_k - v_{k-1}}{f(v_k) - f(v_{k-1})}. \tag{2.2}
# $$
#
# | Symbol | Meaning | Value / Units |
# | :--- | :--- | :--- |
# | $P, T, v$ | Pressure, absolute temperature, and molar volume | $6.0 \times 10^6\ \text{Pa}$; $320\ \text{K}$; $\text{m}^3/\text{mol}$ |
# | $a, b$ | $\mathrm{CO}_2$ van der Waals attraction and covolume parameters | $0.3658\ \text{Pa}\cdot\text{m}^6/\text{mol}^2$; $4.267 \times 10^{-5}\ \text{m}^3/\text{mol}$ |
# | $v_0 = R T / P$ | Natural physical starting guess from the ideal-gas law | $4.43438 \times 10^{-4}\ \text{m}^3/\text{mol}$ |
#
# ### By-Hand 2-Step Walkthrough
#
# Starting from the ideal-gas guess $v_0 = R T / P = 4.43438 \times 10^{-4}\ \text{m}^3/\text{mol}$:
# 1. **Step 1:** Evaluate $f(v_0) = +489.52\ \text{J/mol}$ and $f'(v_0) = 4.4977 \times 10^6\ \text{Pa}$.
#    Then $v_1 = v_0 - 489.52 / (4.4977 \times 10^6) = 3.3460 \times 10^{-4}\ \text{m}^3/\text{mol}$.
# 2. **Step 2:** At $v_1$, $f(v_1) = +44.78\ \text{J/mol}$ and $f'(v_1) = 3.5660 \times 10^6\ \text{Pa}$,
#    giving $v_2 = 3.2204 \times 10^{-4}\ \text{m}^3/\text{mol}$ (already within $1\%$ of the root,
#    nearly $27\%$ denser than an ideal gas).
#
# ## 3. Inside the Algorithm: A Plain-Loop Function
#
# Notice how concise a safeguarded Newton loop is when we guard against dividing by zero slope:

# %%
R_GAS = 8.314462618
P_PA = 6.0e6
T_K = 320.0
A_CO2 = 0.3658
B_CO2 = 4.267e-5


def vdw_f(v: float) -> float:
    return (P_PA + A_CO2 / (v * v)) * (v - B_CO2) - R_GAS * T_K


def vdw_df(v: float) -> float:
    return P_PA - A_CO2 / (v * v) + 2.0 * A_CO2 * B_CO2 / (v**3)


def simple_newton(f, df, x0: float, tol: float = 1e-12, max_iter: int = 25) -> tuple[float, list]:
    """Plain for-loop Newton-Raphson solver recording every step."""
    x = float(x0)
    rows = []
    for step in range(1, max_iter + 1):
        fx = f(x)
        dfx = df(x)
        if abs(dfx) < 1e-15:
            raise ZeroDivisionError("Derivative is zero; tangent line is horizontal.")
        dx = -fx / dfx
        x_next = x + dx
        rows.append((step, x, fx, x_next, abs(dx)))
        x = x_next
        if abs(dx) <= tol * max(1.0, abs(x)):
            break
    return x, rows


v0_ideal = R_GAS * T_K / P_PA
v_newton, n_rows = simple_newton(vdw_f, vdw_df, v0_ideal)
print_table(
    [[k, f"{vk * 1e4:.6f}", f"{fk:+.3e}", f"{vn * 1e4:.6f}", f"{dx:.2e}"] for k, vk, fk, vn, dx in n_rows],
    ["Step", "v_k (cm^3/mol / 100)", "f(v_k) (J/mol)", "v_{k+1}", "|dv| (m^3/mol)"],
)
print(f"\nIdeal-gas v0 = {v0_ideal * 1e6:.2f} cm^3/mol -> Real CO2 v = {v_newton * 1e6:.2f} cm^3/mol in {len(n_rows)} steps.")

assert len(n_rows) <= 6
assert abs(n_rows[0][3] - 3.34601e-4) < 1e-8
assert abs(vdw_f(v_newton)) < 1e-10

# %% [markdown]
# ### Common Beginner Pitfalls
#
# - **Starting near an extremum** $f'(x_0) \approx 0$: A nearly horizontal tangent shoots $x_1$ miles
#   away (for instance, onto the unphysical $v < b$ branch of van der Waals).
# - **Algebra mistakes in** $f'(x)$: If your hand derivative has a wrong sign, Newton crawls or
#   diverges. Whenever $f'(x)$ is messy, use the **secant method** or `scipy.optimize.root_scalar(..., method="brentq")`.
#
# ## 4. Using `nm101` Alongside SciPy and Visualizing the Geometry
#
# Let us compare **Bisection** (Lesson 01), **Secant**, and **Newton–Raphson** from `nm101.roots`
# against `scipy.optimize.root_scalar` on the exact same $\mathrm{CO}_2$ cylinder problem.

# %%
from scipy.optimize import root_scalar

from nm101 import roots

res_bis = roots.bisection(vdw_f, 1.5e-4, 6.0e-4, tol=1e-14)
res_sec = roots.secant(vdw_f, v0_ideal, 0.9 * v0_ideal, tol=1e-12)
res_new = roots.newton(vdw_f, vdw_df, v0_ideal, tol=1e-12)
res_sci = root_scalar(vdw_f, fprime=vdw_df, x0=v0_ideal, method="newton")

print(f"Bisection : v = {res_bis['root'] * 1e6:.6f} cm^3/mol in {res_bis['iterations']} steps")
print(f"Secant    : v = {res_sec['root'] * 1e6:.6f} cm^3/mol in {res_sec['iterations']} steps")
print(f"Newton    : v = {res_new['root'] * 1e6:.6f} cm^3/mol in {res_new['iterations']} steps")
print(f"SciPy     : v = {res_sci.root * 1e6:.6f} cm^3/mol in {res_sci.iterations} steps")

assert abs(res_new["root"] - res_sci.root) < 1e-15
assert abs(res_sec["root"] - res_sci.root) < 1e-14
assert abs(res_bis["root"] - res_sci.root) < 1e-13

fig, axes = figure(1, 2)

# Panel (a): Geometric tangent lines walking down f(v) from the ideal-gas starting guess
v_grid = np.linspace(2.2e-4, 4.7e-4, 250)
axes[0].plot(v_grid * 1e6, [vdw_f(float(vg)) for vg in v_grid], color=COLORS["cobalt"], lw=1.9, label="van der Waals $f(v)$")
axes[0].axhline(0.0, color=COLORS["ink"], lw=0.8)
for idx in range(3):
    _, vk, fvk, _, vnext, _ = res_new["history"][idx]
    axes[0].plot([vk * 1e6, vk * 1e6], [0.0, fvk], ":", color=COLORS["muted"], lw=1.0)
    axes[0].plot(
        [vk * 1e6, vnext * 1e6],
        [fvk, 0.0],
        "--",
        color=COLORS["crimson"],
        lw=1.35,
        label="Newton tangents" if idx == 0 else None,
    )
    axes[0].plot(vk * 1e6, fvk, "o", color=COLORS["navy"], ms=4.5)
axes[0].plot(res_new["root"] * 1e6, 0.0, "*", color=COLORS["amber"], ms=10, label=f"Root $v^* = {res_new['root']*1e6:.1f}$")
axes[0].set_xlabel("Molar volume $v$ ($\\mathrm{cm^3/mol}$)")
axes[0].set_ylabel("Residual $f(v)$ (J/mol)")
axes[0].legend(loc="upper left")
panel_label(axes[0], "(a)", "Tangent lines walking down to $v^*$")

# Panel (b): Iteration-by-iteration convergence speed of Bisection vs Secant vs Newton
v_star = res_sci.root
err_bis = [max(abs(r[3] - v_star), 1e-18) for r in res_bis["history"][:15]]
err_sec = [max(abs(r[4] - v_star), 1e-18) for r in res_sec["history"]]
err_new = [max(abs(r[4] - v_star), 1e-18) for r in res_new["history"]]

axes[1].semilogy(range(1, len(err_bis) + 1), err_bis, "o--", color=COLORS["muted"], ms=3.8, lw=1.3, label="Bisection (halves error)")
axes[1].semilogy(range(1, len(err_sec) + 1), err_sec, "s-", color=COLORS["teal"], ms=4.2, lw=1.5, label="Secant (no derivative)")
axes[1].semilogy(range(1, len(err_new) + 1), err_new, "^-", color=COLORS["crimson"], ms=4.8, lw=1.6, label="Newton (doubles digits)")
axes[1].set_xlabel("Iteration $k$")
axes[1].set_ylabel("Absolute volume error $|v_k - v^*|$ ($\\mathrm{m^3/mol}$)")
axes[1].legend(loc="upper right")
panel_label(axes[1], "(b)", "Quadratic vs. linear convergence")

show_figure(fig, "lesson_02_newton_secant")

# %% [markdown]
# **Figure 2.1.** (a) First three Newton–Raphson tangent lines on the $\mathrm{CO}_2$ van der Waals
# residual $f(v)$ at $6\ \text{MPa}$ and $320\ \text{K}$, stepping from the ideal-gas estimate
# $443.4\ \text{cm}^3/\text{mol}$ down to the real-gas molar volume $321.8\ \text{cm}^3/\text{mol}$.
# (b) Error decay per iteration: Bisection descends along a straight semilog line, whereas Secant
# and Newton curve sharply downward as accurate digits multiply at each step.
#
# ### How to Read Figure 2.1
# - In **Panel (a)**, each vertical dotted line reads $f(v_k)$ on the curve, and the dashed red
#   tangent slides down to $v_{k+1}$ on the zero axis.
# - In **Panel (b)**, look at the cliff between steps 3 and 5 of Newton: the error drops from
#   $10^{-6}$ to $10^{-11}$ to $10^{-18}$ (**quadratic convergence** $e_{k+1} \propto e_k^2$ ).
#
# ## 5. Summary and Self-Check Questions
#
# - **Newton–Raphson** $x_{k+1} = x_k - f(x_k)/f'(x_k)$ converges quadratically near a simple root (roughly doubling accurate digits per step) but needs $f'(x)$ and a reasonable initial guess.
# - **Secant** approximates $f'(x_k)$ from the last two iterates $(x_{k-1}, x_k)$, reaching almost Newton speed (order $\approx 1.618$ ) with **one** function evaluation per step and no derivative formula.
# - In `scipy.optimize.root_scalar`, `method="brentq"` combines Bisection's safety bracket with Secant's speed — making it the default workhorse when you know a bracket $[a, b]$.
#
# <details>
# <summary>Self-Check 1: If Newton's relative error is 1e-3 at step 3, roughly what is it at step 4 and step 5?</summary>
#
# Under quadratic convergence ( $e_{k+1} \approx C e_k^2$ ), $10^{-3}$ becomes roughly $10^{-6}$ at
# step 4 and $10^{-12}$ at step 5 — twelve accurate digits in two more steps.
# </details>
#
# <details>
# <summary>Self-Check 2: Why did we need two starting guesses x0 and x1 for the secant method?</summary>
#
# Drawing a secant chord without an analytical slope formula requires **two** points $(x_0, f(x_0))$
# and $(x_1, f(x_1))$ to define the initial line slope $(f(x_1) - f(x_0)) / (x_1 - x_0)$.
# </details>
#
# <details>
# <summary>Self-Check 3: What happens to Newton's speed at a double root like f(x) = (x - 2)^2?</summary>
#
# Both $f(x)$ and $f'(x)$ approach zero together: $x - (x - 2)^2 / [2(x - 2)] = x - \frac{1}{2}(x - 2)$,
# so the error merely **halves** at each step (dropping from quadratic back to slow linear convergence).
# </details>
#
# ## 6. Exercises
#
# **Exercise 2.1 [Verify]:** Starting from $x_0 = 1.5$, perform two Newton–Raphson steps by hand to
# approximate $\sqrt{2}$ by solving $f(x) = x^2 - 2 = 0$, showing that Newton reduces to the ancient
# Babylonian average $x_{k+1} = \frac{1}{2}(x_k + 2 / x_k)$. Verify to `tol = 1e-14` with
# `nm101.roots.newton`.
#
# **Exercise 2.2 [Diagnose]:** Consider $f(x) = x^3 - 2x + 2$, whose single real root lies near
# $x^{\ast} \approx -1.7693$. Trace what happens when you start Newton's method at $x_0 = 0.0$:
# compute $x_1$ and $x_2$ by hand to discover a trapped 2-cycle $0 \leftrightarrow 1$, verify that
# `nm101.roots.newton(f, df, 0.0, max_iter=20)["converged"]` is `False`, and find the true root from
# $x_0 = -1.5$.
#
# **Exercise 2.3 [Extend]:** Re-solve the turbulent Colebrook friction equation from Exercise 1.3
# ( $\mathrm{Re} = 10^5$, $\varepsilon / D = 10^{-3}$ ) using `nm101.roots.secant` starting from
# $x_0 = 0.02, x_1 = 0.025$ (no derivative required) and compare both the root and iteration count
# against `scipy.optimize.root_scalar(..., bracket=[0.008, 0.08], method="brentq")` and Lesson 01's
# bisection count.
#
# ### References
# - Brent, R. P. (1973). *Algorithms for Minimization Without Derivatives* (Ch. 4). Prentice-Hall.
# - Chapra, S. C., & Canale, R. P. (2021). *Numerical Methods for Engineers* (8th ed., §§6.2–6.3). McGraw-Hill.
# - Kiusalaas, J. (2013). *Numerical Methods in Engineering with Python 3* (3rd ed., §§4.4–4.5). Cambridge University Press.
