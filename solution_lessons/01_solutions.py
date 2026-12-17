# %% [markdown]
# # Worked Solutions — Lesson 01: The Bisection Method
#
# **Companion Lesson:** [Lesson 01 — The Bisection Method](../notebooks/01_bisection_method.ipynb) | **Exercises Covered:** 1.1 [Verify], 1.2 [Diagnose], 1.3 [Extend]
#
# These worked solutions walk through the first three hand midpoints for a 75%-full spherical tank, show why even-multiplicity roots defeat any sign-change bracket solver, and solve the implicit Colebrook pipe-friction equation used throughout fluid-mechanics design.
#
# ---
#
# ## Exercise 1.1 [Verify]: 75%-Full Spherical Tank ( $R = 2.00\ \text{m}$ )
#
# ### Goal and Hand Calculation of the First Three Midpoints
# A spherical storage tank of radius $R = 2.00\ \text{m}$ has total capacity
#
# $$V_{\text{full}} = \frac{4}{3}\pi R^3 = \frac{32\pi}{3} \approx 33.51032\ \text{m}^3, \qquad V_{\text{target}} = 0.75 V_{\text{full}} = 8\pi \approx 25.13274\ \text{m}^3.$$
#
# We seek the root of $f(h) = \frac{\pi h^2}{3}(3 R - h) - 8\pi = 0$ on the physical height bracket $[a_0, b_0] = [0.0, 4.0]\ \text{m}$, where $f(0) = -8\pi < 0$ and $f(4) = +\frac{8\pi}{3} > 0$:
#
# 1. **Step 1:** Midpoint $m_1 = (0.0 + 4.0)/2 = 2.0\ \text{m}$ (the equator, where the sphere is 50% full). Evaluating $V(2.0) = \frac{16\pi}{3}$ gives $f(2.0) = -\frac{8\pi}{3} < 0$. Because $f(2.0)$ and $f(4.0)$ have opposite signs, the upper half $[2.0, 4.0]$ becomes the new bracket.
# 2. **Step 2:** Midpoint $m_2 = (2.0 + 4.0)/2 = 3.0\ \text{m}$. Evaluating $V(3.0) = \frac{9\pi}{3}(6 - 3) = 9\pi$ gives $f(3.0) = +\pi > 0$. Now the sign change lies between $2.0$ and $3.0$, narrowing the bracket to $[2.0, 3.0]$.
# 3. **Step 3:** Midpoint $m_3 = (2.0 + 3.0)/2 = 2.5\ \text{m}$. Evaluating $V(2.5) = \frac{6.25\pi}{3}(3.5) = \frac{87.5\pi}{12} \approx 7.2917\pi$ gives $f(2.5) = -0.7083\pi < 0$, narrowing the bracket to $[2.5, 3.0]$.

# %%
import math
from scipy.optimize import bisect

from nm101 import roots

R_tank = 2.0
V_75 = 0.75 * (4.0 / 3.0) * math.pi * (R_tank**3)
f_75 = lambda h: (math.pi * h * h / 3.0) * (3.0 * R_tank - h) - V_75

res_75 = roots.bisection(f_75, 0.0, 4.0, tol=1e-9)
h_sp_75 = bisect(f_75, 0.0, 4.0, xtol=1e-9)

print_table(
    [[r[0], f"{r[1]:.4f}", f"{r[2]:.4f}", f"{r[3]:.4f}", f"{r[4]:+.4f}", f"{r[5]:.4f}"] for r in res_75["history"][:4]],
    ["Step k", "a_k (m)", "b_k (m)", "Midpoint m_k (m)", "f(m_k) (m^3)", "Half-width (m)"],
)
print(f"Converged 75%-fill height = {res_75['root']:.9f} m (SciPy = {h_sp_75:.9f} m) in {res_75['iterations']} steps")

assert [row[3] for row in res_75["history"][:3]] == [2.0, 3.0, 2.5]
assert abs(res_75["root"] - h_sp_75) < 2e-9

# %% [markdown]
# ### What the Numbers Mean in Practice
# Notice the geometric symmetry check: a 25%-full tank of radius $2.00\ \text{m}$ requires liquid depth $h_{25\%} = 1.305407288\ \text{m}$ from the bottom. Because a sphere is top-bottom symmetric, being 75% full leaves an empty 25% spherical cap of height $1.305407288\ \text{m}$ at the top, so $h_{75\%} = 4.000000000 - 1.305407288 = 2.694592712\ \text{m}$, matching `2.694592712 m` to every printed digit.
#
# ---
#
# ## Exercise 1.2 [Diagnose]: Touching Root $g(x) = (x - 1.2)^2$ Without a Sign Change
#
# ### Goal and Geometric Diagnosis
# Bisection relies on the Intermediate Value Theorem: if $g(x)$ is continuous on $[a, b]$ and $g(a) g(b) < 0$, the curve must cross the horizontal axis at least once. For an even-order touching root such as $g(x) = (x - 1.2)^2$, the parabola touches $g(1.2) = 0$ tangentially and bounces back upward without ever going negative:
#
# - At $a = 0.0$, $g(0.0) = +1.44 > 0$; at $b = 2.0$, $g(2.0) = +0.64 > 0$; in fact, $g(x) \ge 0$ everywhere.
# - Consequently, no pair of endpoints $[a, b]$ can ever satisfy $g(a) g(b) < 0$, and `roots.bisection` rightly raises a `ValueError` rather than returning a bogus midpoint.
# - However, a smooth minimum where $g(x) \ge 0$ touches zero is simultaneously a simple sign-changing root of the **derivative** $g'(x) = 2(x - 1.2)$, where $g'(0) = -2.4 < 0$ and $g'(2) = +1.6 > 0$.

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
print(f"Bisection on derivative g'(x) = 0 -> x = {res_dg['root']:.12f} in {res_dg['iterations']} steps")

assert caught_no_sign_change
assert abs(res_dg["root"] - 1.2) < 2e-12

# %% [markdown]
# ### What the Numbers Mean in Practice
# Whenever `bisection` (or `scipy.optimize.bisect`) reports `no sign change`, plot the residual function over your bracket before widening the endpoints blindly. Either your bracket missed the crossing, there are **two** roots inside $[a, b]$ (so the curve crosses down and back up), or the physical condition corresponds to a tangency/extremum best solved via $g'(x) = 0$ or golden-section minimization (Lesson 10).
#
# ---
#
# ## Exercise 1.3 [Extend]: Colebrook Turbulent Pipe Friction Factor
#
# ### Goal and Engineering Formulation
# In turbulent pipe flow at Reynolds number $\mathrm{Re} = 10^5$ and relative roughness $\varepsilon / D = 10^{-3}$, the Darcy friction factor $f_D$ appears both outside and inside the logarithm of the Colebrook equation:
#
# $$F(f_D) = \frac{1}{\sqrt{f_D}} + 2.0 \log_{10}\left(\frac{\varepsilon / D}{3.7} + \frac{2.51}{\mathrm{Re}\sqrt{f_D}}\right) = 0.$$
#
# Because Moody-chart turbulent friction factors always lie inside $[0.008, 0.08]$, we have a rock-solid physical bracket: at $f_D = 0.008$, $1/\sqrt{f_D} \approx 11.18$ dominates the negative logarithm so $F(0.008) > 0$, whereas at $f_D = 0.08$, $1/\sqrt{f_D} \approx 3.54$ is smaller than the logarithm magnitude so $F(0.08) < 0$. From the initial width $b_0 - a_0 = 0.072$, reaching tolerance `1e-10` requires $\lceil \log_2(0.072 / 10^{-10}) \rceil = 30$ halvings.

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
# **Figure S1.1.** (a) Colebrook pipe-friction residual $F(f_D)$ at $\mathrm{Re} = 10^5$ and $\varepsilon / D = 10^{-3}$, crossing zero smoothly at $f_D^{\ast} = 0.02217$. (b) Bisection error decay across 30 halvings alongside the guaranteed $(b_0 - a_0)/2^k$ envelope.
#
# ### How to Read Figure S1.1
# - **Panel (a):** Although $F(f_D)$ is noticeably curved near $f_D = 0.008$ because of the $1/\sqrt{f_D}$ term, bisection only asks for the **sign** at each midpoint, so strong curvature never destabilizes it.
# - **Panel (b):** The actual midpoint error $\lvert m_k - f_D^{\ast}\rvert$ occasionally dips below the dashed $(b_0 - a_0)/2^k$ line whenever a midpoint happens to land close to $f_D^{\ast}$, yet never exceeds that upper bound.
# - **Key Takeaway:** Exactly 30 function evaluations (about 3 decimal digits of progress every 10 halvings) nail $f_D^{\ast} = 0.02217454$ without ever differentiating the Colebrook logarithm.
