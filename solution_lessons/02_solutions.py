# %% [markdown]
# # Worked Solutions — Lesson 02: Newton-Raphson and Secant Root-Finding
#
# Complete step-by-step solutions to Exercises 2.1–2.3.
#
# ## Exercise 2.1 [Verify]: Babylonian Square-Root Formula from Newton on $x^2 - 2 = 0$
#
# For $f(x) = x^2 - 2$ and $f'(x) = 2x$:
# $x_{k+1} = x_k - (x_k^2 - 2)/(2 x_k) = \frac{1}{2}(x_k + 2/x_k)$.
# Starting at $x_0 = 1.5$:
# - **Step 1:** $x_1 = \frac{1}{2}(1.5 + 2/1.5) = \frac{1}{2}(1.5 + 1.3333333) = 17/12 \approx 1.4166667$.
# - **Step 2:** $x_2 = \frac{1}{2}(17/12 + 24/17) = 577/408 \approx 1.414215686$ (already accurate to 6 digits).

# %%
import math
from scipy.optimize import root_scalar

from nm101 import roots

res_sqrt2 = roots.newton(lambda x: x * x - 2.0, lambda x: 2.0 * x, 1.5, tol=1e-14)
print("Iterates:", [round(r[4], 10) for r in res_sqrt2["history"]])

assert abs(res_sqrt2["history"][0][4] - 17.0 / 12.0) < 1e-15
assert abs(res_sqrt2["history"][1][4] - 577.0 / 408.0) < 1e-15
assert abs(res_sqrt2["root"] - math.sqrt(2.0)) < 1e-15

# %% [markdown]
# ## Exercise 2.2 [Diagnose]: Newton Trapped in a $0 \leftrightarrow 1$ Cycle on $x^3 - 2x + 2 = 0$
#
# Here $f(x) = x^3 - 2x + 2$ and $f'(x) = 3x^2 - 2$:
# - At $x_0 = 0$: $x_1 = 0 - 2 / (-2) = +1$.
# - At $x_1 = 1$: $x_2 = 1 - 1 / (+1) = 0$ — repeating $0, 1, 0, 1, \dots$ forever.
# Starting on the left side of the local minimum ( $x = -\sqrt{2/3} \approx -0.816$ ), e.g. $x_0 = -1.5$,
# converges cleanly in 5 steps.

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
# ## Exercise 2.3 [Extend]: Derivative-Free Secant and `brentq` on Colebrook Pipe Friction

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
panel_label(axes[1], "(b)", "Secant reaches 12 digits in 5 steps")

show_figure(fig, "solution_02")

# %% [markdown]
# **Figure S2.1.** (a) Geometric explanation of the 2-cycle trap on $x^3 - 2x + 2$: the tangent at
# $x = 0$ lands at $x = 1$, and the tangent at $x = 1$ points straight back to $x = 0$. (b) Secant vs.
# bisection convergence on the Colebrook friction factor equation.
