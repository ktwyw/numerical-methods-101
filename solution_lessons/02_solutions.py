# %% [markdown]
# # Worked Solutions — Lesson 02: Newton-Raphson and Secant Root-Finding
#
# **Companion Lesson:** [Lesson 02 — Newton-Raphson and Secant Root-Finding](../notebooks/02_newton_and_secant_methods.ipynb) | **Exercises Covered:** 2.1 [Verify], 2.2 [Diagnose], 2.3 [Extend]
#
# These worked solutions connect Newton-Raphson to the ancient Babylonian square-root rule, visualize how an unlucky starting guess can trap Newton's tangent lines in a periodic loop, and compare derivative-free secant steps against `scipy.optimize.root_scalar(..., method="brentq")` on Colebrook pipe friction.
#
# ---
#
# ## Exercise 2.1 [Verify]: Babylonian Square-Root Formula from Newton on $x^2 - 2 = 0$
#
# ### Goal and Exact Rational Hand Trace
# Applying Newton's update $x_{k+1} = x_k - f(x_k) / f'(x_k)$ to $f(x) = x^2 - 2$ with slope $f'(x) = 2 x$ gives
#
# $$x_{k+1} = x_k - \frac{x_k^2 - 2}{2 x_k} = \frac{2 x_k^2 - x_k^2 + 2}{2 x_k} = \frac{1}{2}\left(x_k + \frac{2}{x_k}\right).$$
#
# Notice the clean intuition behind this average: if $x_k$ overestimates $\sqrt{2}$, then $2 / x_k$ underestimates $\sqrt{2}$ by nearly the same fraction, so their average cancels the first-order error and leaves only a quadratic $\mathcal{O}(e_k^2)$ remainder. Tracing two steps by hand from $x_0 = 1.5 = 3/2$:
#
# 1. **Step 1:** $x_1 = \frac{1}{2}\bigl(\frac{3}{2} + \frac{4}{3}\bigr) = \frac{17}{12} \approx 1.4166666667$ (error $2.45 \times 10^{-3}$, 2–3 accurate digits).
# 2. **Step 2:** $x_2 = \frac{1}{2}\bigl(\frac{17}{12} + \frac{24}{17}\bigr) = \frac{289 + 288}{408} = \frac{577}{408} \approx 1.4142156863$ (error $2.12 \times 10^{-6}$, 6 accurate digits).
# 3. **Step 3:** $x_3 = \frac{665857}{470832} \approx 1.4142135623747$ (error $1.59 \times 10^{-12}$, 12 accurate digits).

# %%
import math
from scipy.optimize import root_scalar

from nm101 import roots

res_sqrt2 = roots.newton(lambda x: x * x - 2.0, lambda x: 2.0 * x, 1.5, tol=1e-14)
print_table(
    [
        [r[0], f"{r[1]:.12f}", f"{r[4]:.12f}", f"{abs(r[4] - math.sqrt(2.0)):.3e}"]
        for r in res_sqrt2["history"]
    ],
    ["Step k", "x_{k-1}", "x_k", "|x_k - sqrt(2)|"],
)

assert abs(res_sqrt2["history"][0][4] - 17.0 / 12.0) < 1e-15
assert abs(res_sqrt2["history"][1][4] - 577.0 / 408.0) < 1e-15
assert abs(res_sqrt2["root"] - math.sqrt(2.0)) < 1e-15

# %% [markdown]
# ### What the Numbers Mean in Practice
# Look at the exponent in the error column: $2.45 \times 10^{-3} \to 2.12 \times 10^{-6} \to 1.59 \times 10^{-12} \to 0$. Squaring $10^{-3}$ gives $10^{-6}$, and squaring $10^{-6}$ gives $10^{-12}$: quadratic convergence literally **doubles the count of correct decimal digits** on every step once close to a simple root.
#
# ---
#
# ## Exercise 2.2 [Diagnose]: Newton Trapped in a $0 \leftrightarrow 1$ Cycle on $x^3 - 2x + 2 = 0$
#
# ### Goal and Geometric Diagnosis
# Why does `newton` accept a `max_iter` safety limit, and why do production solvers like `brentq` keep a bracket around the root? Consider the cubic $f(x) = x^3 - 2 x + 2$, whose derivative $f'(x) = 3 x^2 - 2$ vanishes at $x = \pm\sqrt{2/3} \approx \pm 0.8165$ and whose sole real root lies near $x^{\ast} \approx -1.7693$:
#
# - Starting at $x_0 = 0$: $f(0) = 2$ and $f'(0) = -2$, so the tangent shoots right across the local minimum to $x_1 = 0 - 2 / (-2) = +1$.
# - At $x_1 = 1$: $f(1) = 1 - 2 + 2 = 1$ and $f'(1) = 3 - 2 = +1$, so the tangent shoots straight back to $x_2 = 1 - 1 / 1 = 0$.
#
# Because $x_2 = x_0$, Newton oscillates $0 \to 1 \to 0 \to 1 \to \cdots$ forever without ever approaching the negative root. Starting instead at $x_0 = -1.5$ (on the monotone left flank below $-\sqrt{2/3}$ ) converges to 12 digits in 5 steps.

# %%
f_cyc = lambda x: x**3 - 2.0 * x + 2.0
df_cyc = lambda x: 3.0 * x * x - 2.0

res_trapped = roots.newton(f_cyc, df_cyc, 0.0, max_iter=20)
res_good = roots.newton(f_cyc, df_cyc, -1.5, tol=1e-12)

print("From x0 = 0.0  -> converged:", res_trapped["converged"], "| iterates:", [r[4] for r in res_trapped["history"][:6]])
print(f"From x0 = -1.5 -> converged: {res_good['converged']} | root = {res_good['root']:.10f} in {res_good['iterations']} steps")

assert not res_trapped["converged"]
assert res_good["converged"] and abs(f_cyc(res_good["root"])) < 1e-12

# %% [markdown]
# ### What the Numbers Mean in Practice
# Always check `res["converged"]` in code: when `max_iter` expires without meeting `tol`, `converged` is `False`. Geometrically, whenever an initial guess sits on the wrong side of a local extremum ( $f'(x) = 0$ ), the tangent line points away from the root and can overshoot into a cycle or diverge.
#
# ---
#
# ## Exercise 2.3 [Extend]: Derivative-Free Secant and `brentq` on Colebrook Pipe Friction
#
# ### Goal and Engineering Comparison
# Differentiating the Colebrook equation by hand is tedious and error-prone. The **secant method** avoids $F'(f_D)$ completely by drawing a chord through two nearby turbulent guesses (`x0 = 0.020`, `x1 = 0.025`), achieving superlinear order $p = (1 + \sqrt{5})/2 \approx 1.618$. SciPy's workhorse `root_scalar(..., method="brentq")` goes one step further: it takes fast secant / inverse-quadratic steps whenever they stay safely inside `[0.008, 0.08]` and falls back to a bisection step if a chord tries to jump outside the bracket.

# %%
def colebrook(f_d: float) -> float:
    return 1.0 / math.sqrt(f_d) + 2.0 * math.log10(1.0e-3 / 3.7 + 2.51 / (1.0e5 * math.sqrt(f_d)))


res_sec_cole = roots.secant(colebrook, 0.020, 0.025, tol=1e-12)
res_brent_cole = root_scalar(colebrook, bracket=[0.008, 0.08], method="brentq", xtol=1e-12)
res_bis_cole = roots.bisection(colebrook, 0.008, 0.08, tol=1e-10)

print(f"Secant (nm101) : f_D = {res_sec_cole['root']:.10f} in {res_sec_cole['iterations']} steps")
print(f"Brentq (SciPy) : f_D = {res_brent_cole.root:.10f} in {res_brent_cole.iterations} steps")
print(f"Bisection      : f_D = {res_bis_cole['root']:.10f} in {res_bis_cole['iterations']} steps")

assert abs(res_sec_cole["root"] - res_brent_cole.root) < 1e-12
assert res_sec_cole["iterations"] <= 8

fig, axes = figure(1, 2)
xg = np.linspace(-2.2, 1.6, 250)
axes[0].plot(xg, f_cyc(xg), color=COLORS["cobalt"], lw=1.8, label="$f(x) = x^3 - 2x + 2$")
axes[0].axhline(0.0, color=COLORS["ink"], lw=0.8)
axes[0].plot([0.0, 1.0], [f_cyc(0.0), 0.0], "--", color=COLORS["crimson"], lw=1.5, label="$0 \\leftrightarrow 1$ tangent trap")
axes[0].plot([1.0, 0.0], [f_cyc(1.0), 0.0], "--", color=COLORS["crimson"], lw=1.5)
axes[0].plot([0.0, 1.0], [2.0, 1.0], "o", color=COLORS["crimson"], ms=5)
axes[0].plot(res_good["root"], 0.0, "*", color=COLORS["teal"], ms=10, label=f"Root $x^* = {res_good['root']:.3f}$")
axes[0].set_xlabel("$x$")
axes[0].set_ylabel("$f(x)$")
axes[0].legend(loc="upper left", fontsize=7.6)
panel_label(axes[0], "(a)", "Newton 2-cycle trap vs. true root")

axes[1].semilogy(
    range(1, len(res_bis_cole["history"]) + 1),
    [max(abs(r[3] - res_brent_cole.root), 1e-17) for r in res_bis_cole["history"]],
    "o--",
    color=COLORS["muted"],
    ms=3.3,
    label="Bisection (30 steps)",
)
axes[1].semilogy(
    range(1, len(res_sec_cole["history"]) + 1),
    [max(abs(r[4] - res_brent_cole.root), 1e-17) for r in res_sec_cole["history"]],
    "s-",
    color=COLORS["teal"],
    ms=4.5,
    lw=1.6,
    label=f"Secant ({res_sec_cole['iterations']} steps)",
)
axes[1].set_xlabel("Iteration $k$")
axes[1].set_ylabel("Colebrook error $|f_{D,k} - f_D^*|$")
axes[1].legend(loc="upper right")
panel_label(axes[1], "(b)", f"Secant reaches 12 digits in {res_sec_cole['iterations']} steps")

show_figure(fig, "solution_02")

# %% [markdown]
# **Figure S2.1.** (a) Geometric explanation of the 2-cycle trap on $x^3 - 2x + 2$: the tangent at $x = 0$ lands at $x = 1$, and the tangent at $x = 1$ points straight back to $x = 0$. (b) Secant vs. bisection convergence on the Colebrook friction factor equation.
#
# ### How to Read Figure S2.1
# - **Panel (a):** Follow the two dashed red lines between $(0, 2)$ and $(1, 1)$: the local valley near $x = +0.82$ bends the curve upward before it reaches the horizontal axis, bouncing the tangents back and forth.
# - **Panel (b):** Bisection descends along a straight line on semilog axes (constant factor of $1/2$ per step), whereas the secant curve bends **downward** on semilog axes because each new step gains roughly $1.62\times$ as many digits as the previous step.
# - **Key Takeaway:** When you know a sign-change bracket $[a, b]$, `scipy.optimize.root_scalar(f, bracket=[a, b], method="brentq")` gives you secant speed (5–8 evaluations) with bisection's guaranteed convergence.
