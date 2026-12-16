# %% [markdown]
# # Worked Solutions — Lesson 01: The Bisection Method
#
# Complete step-by-step solutions to Exercises 1.1–1.3.
#
# ## Exercise 1.1 [Verify]: 75%-Full Spherical Tank ( $R = 2.00\ \text{m}$ )
#
# Total tank volume is $V_{\text{full}} = \frac{4}{3}\pi (2)^3 = \frac{32\pi}{3} \approx 33.5103\ \text{m}^3$,
# so $V_{\text{target}} = 0.75 V_{\text{full}} = 8\pi \approx 25.13274\ \text{m}^3$.
# - **Step 1:** $m_1 = 2.0\ \text{m}$ (half-height $\implies 50\%$ full), $f(2.0) = -2\pi / 1 \dots = \frac{16\pi}{3} - 8\pi = -\frac{8\pi}{3} < 0 \implies [2.0, 4.0]$.
# - **Step 2:** $m_2 = 3.0\ \text{m}$, $V(3.0) = \frac{9\pi}{3}(6 - 3) = 9\pi$, so $f(3.0) = +\pi > 0 \implies [2.0, 3.0]$.
# - **Step 3:** $m_3 = 2.5\ \text{m}$, $V(2.5) = \frac{6.25\pi}{3}(3.5) = 7.2917\pi$, so $f(2.5) = -0.7083\pi < 0 \implies [2.5, 3.0]$.

# %%
import math
from scipy.optimize import bisect

from nm101 import roots

R_tank = 2.0
V_75 = 0.75 * (4.0 / 3.0) * math.pi * (R_tank**3)
f_75 = lambda h: (math.pi * h * h / 3.0) * (3.0 * R_tank - h) - V_75

res_75 = roots.bisection(f_75, 0.0, 4.0, tol=1e-9)
h_sp_75 = bisect(f_75, 0.0, 4.0, xtol=1e-9)

print("First 3 midpoints (m):", [row[3] for row in res_75["history"][:3]])
print(f"Converged 75%-fill height = {res_75['root']:.9f} m (SciPy = {h_sp_75:.9f} m) in {res_75['iterations']} steps")

assert [row[3] for row in res_75["history"][:3]] == [2.0, 3.0, 2.5]
assert abs(res_75["root"] - h_sp_75) < 2e-9

# %% [markdown]
# ## Exercise 1.2 [Diagnose]: Touching Root $g(x) = (x - 1.2)^2$ Without a Sign Change

# %%
g_touch = lambda x: (x - 1.2) ** 2
dg_touch = lambda x: 2.0 * (x - 1.2)

caught_no_sign_change = False
try:
    roots.bisection(g_touch, 0.0, 2.0)
except ValueError as err:
    caught_no_sign_change = True
    print("Expected ValueError caught on g(x):", err)

res_dg = roots.bisection(dg_touch, 0.0, 2.0, tol=1e-12)
print(f"Bisection on derivative g'(x) = 0 -> x = {res_dg['root']:.12f}")

assert caught_no_sign_change
assert abs(res_dg["root"] - 1.2) < 2e-12

# %% [markdown]
# ## Exercise 1.3 [Extend]: Colebrook Turbulent Pipe Friction Factor

# %%
RE = 1.0e5
EPS_D = 1.0e-3


def colebrook(f_d: float) -> float:
    return 1.0 / math.sqrt(f_d) + 2.0 * math.log10(EPS_D / 3.7 + 2.51 / (RE * math.sqrt(f_d)))


res_cole = roots.bisection(colebrook, 0.008, 0.08, tol=1e-10)
fd_scipy = bisect(colebrook, 0.008, 0.08, xtol=1e-10)
print(f"Colebrook f_D = {res_cole['root']:.8f} in {res_cole['iterations']} bisection steps (SciPy = {fd_scipy:.8f})")

assert abs(res_cole["root"] - fd_scipy) < 2e-10
assert abs(colebrook(res_cole["root"])) < 1e-8

fig, axes = figure(1, 2)
fds = np.linspace(0.008, 0.08, 250)
axes[0].plot(fds, [colebrook(float(v)) for v in fds], color=COLORS["cobalt"], lw=1.8, label="Colebrook residual $F(f_D)$")
axes[0].axhline(0.0, color=COLORS["ink"], lw=0.8)
axes[0].plot(res_cole["root"], 0.0, "o", color=COLORS["crimson"], ms=6, label=f"$f_D^* = {res_cole['root']:.5f}$")
axes[0].set_xlabel("Darcy friction factor $f_D$")
axes[0].set_ylabel("Colebrook residual $F(f_D)$")
axes[0].legend(loc="upper right")
panel_label(axes[0], "(a)", "Colebrook equation on $[0.008, 0.08]$")

ks = [r[0] for r in res_cole["history"]]
errs = [max(abs(r[3] - fd_scipy), 1e-16) for r in res_cole["history"]]
axes[1].semilogy(ks, [r[5] for r in res_cole["history"]], "--", color=COLORS["amber"], lw=1.4, label="Half-width bound")
axes[1].semilogy(ks, errs, "o-", color=COLORS["navy"], ms=3.2, lw=1.3, label="Actual $|m_k - f_D^*|$")
axes[1].set_xlabel("Iteration $k$")
axes[1].set_ylabel("Error in $f_D$")
axes[1].legend(loc="upper right")
panel_label(axes[1], "(b)", "30-step bisection convergence on Colebrook")

show_figure(fig, "solution_01")

# %% [markdown]
# **Figure S1.1.** (a) Colebrook pipe-friction residual $F(f_D)$ at $\mathrm{Re} = 10^5$ and
# $\varepsilon / D = 10^{-3}$, crossing zero smoothly at $f_D^{\ast} = 0.02091$. (b) Bisection error
# decay across 30 halvings alongside the guaranteed $(b_0 - a_0)/2^k$ envelope.
