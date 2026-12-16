# %% [markdown]
# # Lesson 12: Classical Fourth-Order Runge-Kutta (`RK4`)
#
# **Part V — Differential Equations & What Comes Next** | **Prerequisites:** Lessons 09 & 11 | **Study Time:** ~50 min | **Worked Solutions:** [12_solutions.ipynb](../solutions/12_solutions.ipynb)
#
# ## 1. Learning Objectives and Engineering Problem
#
# **Engineering Problem:** Inside a pharmaceutical batch reactor, raw reactant $A$ converts into a
# valuable intermediate drug $B$, which slowly degrades into an unwanted byproduct $C$:
# $A \xrightarrow{k_1} B \xrightarrow{k_2} C$ ( $k_1 = 0.80\ \text{h}^{-1}$, $k_2 = 0.25\ \text{h}^{-1}$,
# $C_A(0) = 1.0\ \text{mol/L}$, $C_B(0) = C_C(0) = 0$ ). If you stop the batch too early, $A$ is
# unreacted; if you wait too long, $B$ turns into waste $C$. How do we integrate coupled vector ODEs
# accurately so that **halving** $\Delta t$ **shrinks the error by** $16\times$ instead of Euler's $2\times$?
#
# **Classical fourth-order Runge–Kutta (`RK4`)** samples four slopes across each step — start, two trial
# midpoints, and end — and blends them with Simpson's $1 : 2 : 2 : 1$ weights.
#
# By the end of this lesson you will be able to:
# 1. Compute one full **4-stage `RK4` step** by hand and explain geometrically what $k_1, k_2, k_3, k_4$
#    represent.
# 2. Integrate a **coupled system of ODEs** ( $\mathbf{y} = [C_A, C_B, C_C]^\top$ ) in a 14-line loop and
#    verify mass conservation $C_A(t) + C_B(t) + C_C(t) = 1.0\ \text{mol/L}$.
# 3. Cross-check your fixed-step `RK4` loop against SciPy's adaptive workhorse `scipy.integrate.solve_ivp`.
#
# ## 2. Physical Principles and Geometric Picture
#
# First-order series kinetics in a constant-volume batch reactor obey three coupled rate equations:
#
# $$
# \frac{\mathrm{d}C_A}{\mathrm{d}t} = -k_1 C_A, \qquad
# \frac{\mathrm{d}C_B}{\mathrm{d}t} = +k_1 C_A - k_2 C_B, \qquad
# \frac{\mathrm{d}C_C}{\mathrm{d}t} = +k_2 C_B, \tag{12.1}
# $$
#
# with exact analytical profiles $C_A(t) = C_{A0} e^{-k_1 t}$ and
# $C_B(t) = C_{A0}\frac{k_1}{k_2 - k_1}(e^{-k_1 t} - e^{-k_2 t})$. Across one step $[t_n, t_n + h]$,
# **classical `RK4`** evaluates four slopes:
#
# $$
# \begin{aligned}
# \mathbf{k}_1 &= \mathbf{f}(t_n,\ \mathbf{y}_n), &
# \mathbf{k}_2 &= \mathbf{f}\left(t_n + \tfrac{h}{2},\ \mathbf{y}_n + \tfrac{h}{2}\mathbf{k}_1\right), \\
# \mathbf{k}_3 &= \mathbf{f}\left(t_n + \tfrac{h}{2},\ \mathbf{y}_n + \tfrac{h}{2}\mathbf{k}_2\right), &
# \mathbf{k}_4 &= \mathbf{f}(t_n + h,\ \mathbf{y}_n + h\mathbf{k}_3),
# \end{aligned}
# \qquad
# \mathbf{y}_{n+1} = \mathbf{y}_n + \frac{h}{6}\bigl(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4\bigr). \tag{12.2}
# $$
#
# | Symbol | Meaning | Batch Reactor Units |
# | :--- | :--- | :--- |
# | $\mathbf{y} = [C_A, C_B, C_C]^\top$ | Molar concentration vector of species $A, B, C$ | $\text{mol/L}$ |
# | $k_1, k_2$ | Formation and degradation rate constants | $0.80\ \text{h}^{-1}$; $0.25\ \text{h}^{-1}$ |
# | $\mathbf{k} _1, \mathbf{k} _2, \mathbf{k} _3, \mathbf{k} _4$ | Start, two midpoint, and end rate vectors | $\text{mol/(L}\cdot\text{h)}$ |
#
# ### By-Hand Single `RK4` Step Walkthrough on $\mathrm{d}C_A / \mathrm{d}t = -0.8 C_A$ ( $C_A(0) = 1.0$, $h = 0.5\ \text{h}$ )
#
# 1. $k_1 = -0.8(1.0) = -0.8000$. Trial midpoint 1: $1.0 + 0.25(-0.8000) = 0.8000 \implies k_2 = -0.8(0.8000) = -0.6400$.
# 2. Trial midpoint 2: $1.0 + 0.25(-0.6400) = 0.8400 \implies k_3 = -0.8(0.8400) = -0.6720$.
# 3. Trial endpoint: $1.0 + 0.5(-0.6720) = 0.6640 \implies k_4 = -0.8(0.6640) = -0.5312$.
# 4. Weighted step: $C_{A,1} = 1.0 + \frac{0.5}{6}(-0.8000 - 1.2800 - 1.3440 - 0.5312) = 0.670400$
#    (exact $e^{-0.4} = 0.670320$ — accurate to **4 digits** in a single half-hour step, whereas Euler
#    gives $1 - 0.4 = 0.6000$ ).
#
# ## 3. Inside the Algorithm: A Plain-Loop Function
#
# Notice that when `y` is a 3-element NumPy array, the exact same 12-line `RK4` loop integrates all
# three chemical species simultaneously:

# %%
import math

K1, K2 = 0.80, 0.25


def batch_rates(t: float, c: np.ndarray) -> np.ndarray:
    c_a, c_b, _c_c = c
    return np.array([-K1 * c_a, K1 * c_a - K2 * c_b, K2 * c_b])


def exact_batch(t):
    t_arr = np.asarray(t, dtype=float)
    ca = np.exp(-K1 * t_arr)
    cb = (K1 / (K2 - K1)) * (np.exp(-K1 * t_arr) - np.exp(-K2 * t_arr))
    cc = 1.0 - ca - cb
    return ca, cb, cc


def simple_rk4(f, t0: float, t_end: float, y0: np.ndarray, n_steps: int):
    """Classical 4-stage RK4 loop for a vector of states y."""
    h = (t_end - t0) / n_steps
    t = np.linspace(t0, t_end, n_steps + 1)
    y = np.zeros((n_steps + 1, len(y0)), dtype=float)
    y[0] = y0
    for n in range(n_steps):
        tn, yn = t[n], y[n]
        k1 = f(tn, yn)
        k2 = f(tn + 0.5 * h, yn + 0.5 * h * k1)
        k3 = f(tn + 0.5 * h, yn + 0.5 * h * k2)
        k4 = f(tn + h, yn + h * k3)
        y[n + 1] = yn + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return t, y


t_rk, c_rk = simple_rk4(batch_rates, 0.0, 8.0, np.array([1.0, 0.0, 0.0]), n_steps=16)  # h = 0.5 h
print(f"After 1 step (h = 0.5 h): RK4 C_A(0.5) = {c_rk[1, 0]:.6f} (hand = 0.670400, exact = {math.exp(-0.4):.6f})")
print(f"Max mole-balance drift |C_A + C_B + C_C - 1| = {np.max(np.abs(c_rk.sum(axis=1) - 1.0)):.2e}")

assert abs(c_rk[1, 0] - 0.670400) < 1e-14
assert np.max(np.abs(c_rk.sum(axis=1) - 1.0)) < 1e-14

# %% [markdown]
# ### Common Beginner Pitfalls
#
# - **Comparing Euler and `RK4` at equal *step count* instead of equal *function evaluations*:** One
#   `RK4` step evaluates `f` **4 times**, so a fair cost comparison pits $N$ steps of `RK4` against
#   $4N$ steps of Euler — and `RK4` still wins by **thousands to millions of times** in accuracy.
# - **Stiff chemical systems (fast + slow reactions differing by** $10^6\times$**):** Explicit `RK4` still
#   has a finite stability ceiling ( $h \lambda \lesssim 2.78$ ). When reactions span microseconds and
#   hours simultaneously, call `scipy.integrate.solve_ivp(..., method="Radau")` or `"BDF"` (covered in
#   depth in `engnumeric` Chapter 13).
#
# ## 4. Using `nm101` Alongside SciPy and Visualizing the Geometry
#
# Let us find the optimal harvest time $t_{\text{peak}} = \frac{\ln(k_1 / k_2)}{k_1 - k_2} = 2.1148\ \text{h}$
# where intermediate $B$ peaks, and compare `nm101.odes.euler_solve`, `nm101.odes.rk4_solve`, and
# `scipy.integrate.solve_ivp`.

# %%
from scipy.integrate import solve_ivp

from nm101 import odes

y0_vec = np.array([1.0, 0.0, 0.0])
sol_rk4 = odes.rk4_solve(batch_rates, 0.0, 8.0, y0_vec, n_steps=50)
sol_sci = solve_ivp(batch_rates, (0.0, 8.0), y0_vec, t_eval=sol_rk4["t"], rtol=1e-11, atol=1e-13)

ca_ex, cb_ex, cc_ex = exact_batch(sol_rk4["t"])
print(f"Max |nm101.rk4_solve - exact| (50 steps) = {np.max(np.abs(sol_rk4['y'][:, 1] - cb_ex)):.2e} mol/L")
print(f"Max |nm101.rk4_solve - solve_ivp|        = {np.max(np.abs(sol_rk4['y'] - sol_sci.y.T)):.2e} mol/L")

assert np.max(np.abs(sol_rk4["y"][:, 1] - cb_ex)) < 2e-6
assert np.max(np.abs(sol_rk4["y"] - sol_sci.y.T)) < 2e-6

fig, axes = figure(1, 2)

# Panel (a): Batch concentration profiles C_A(t), C_B(t), C_C(t) and optimal harvest time
t_fine = np.linspace(0.0, 8.0, 300)
ca_f, cb_f, cc_f = exact_batch(t_fine)
t_peak = math.log(K1 / K2) / (K1 - K2)
_, cb_peak, _ = exact_batch(t_peak)

axes[0].plot(t_fine, ca_f, "-", color=COLORS["cobalt"], lw=1.8, label="Reactant $C_A(t)$")
axes[0].plot(t_fine, cb_f, "-", color=COLORS["teal"], lw=2.0, label="Target drug $C_B(t)$")
axes[0].plot(t_fine, cc_f, "--", color=COLORS["crimson"], lw=1.6, label="Byproduct $C_C(t)$")
axes[0].plot(sol_rk4["t"][::4], sol_rk4["y"][::4, 1], "o", color=COLORS["navy"], ms=4.2, label="RK4 samples")
axes[0].axvline(t_peak, color=COLORS["amber"], ls=":", lw=1.3, label=f"Harvest $t^* = {t_peak:.2f}$ h")
axes[0].set_ylim(-0.04, 1.15)
axes[0].set_xlabel("Reaction time $t$ (h)")
axes[0].set_ylabel("Concentration (mol/L)")
axes[0].legend(loc="upper right", fontsize=7.4)
panel_label(axes[0], "(a)", f"Peak intermediate yield $C_B^* = {cb_peak:.3f}$ mol/L")

# Panel (b): Equal-cost comparison — Error vs total RHS function evaluations (Euler vs RK4)
eval_counts = [16, 32, 64, 128, 256, 512]
err_eu_cost = []
err_rk_cost = []
_, cb_end_exact, _ = exact_batch(8.0)

for n_fev in eval_counts:
    c_eu = odes.euler_solve(batch_rates, 0.0, 8.0, y0_vec, n_steps=n_fev)["y"][-1, 1]
    c_rk_end = odes.rk4_solve(batch_rates, 0.0, 8.0, y0_vec, n_steps=n_fev // 4)["y"][-1, 1]
    err_eu_cost.append(abs(c_eu - cb_end_exact))
    err_rk_cost.append(abs(c_rk_end - cb_end_exact))

axes[1].loglog(eval_counts, err_eu_cost, "o--", color=COLORS["crimson"], lw=1.5, label="Euler $\\mathcal{O}(N^{-1})$")
axes[1].loglog(eval_counts, err_rk_cost, "s-", color=COLORS["cobalt"], lw=1.8, label="RK4 $\\mathcal{O}(N^{-4})$ (same $f$ calls)")
slope_triangle(axes[1], 64.0, 2e-7, -4.0, width_decades=0.45, label="slope $-4$", above=False)
axes[1].set_xticks(eval_counts)
axes[1].set_xticklabels([str(v) for v in eval_counts])
axes[1].xaxis.minorticks_off()
axes[1].set_xlabel("Total rate evaluations $N_{\\mathrm{fev}}$")
axes[1].set_ylabel("Error in $C_B(8\\ \\mathrm{h})$ (mol/L)")
axes[1].legend(loc="lower left", fontsize=7.6)
panel_label(axes[1], "(b)", "At 256 evaluations, RK4 is $10^6\\times$ more accurate")

show_figure(fig, "lesson_12_rk4")

# %% [markdown]
# **Figure 12.1.** (a) Consecutive batch reaction $A \to B \to C$: intermediate $C_B(t)$ peaks at
# $t^{\ast} = 2.11\ \text{h}$ ( $0.589\ \text{mol/L}$ ) before degrading into $C$. (b) Fair equal-work
# accuracy comparison plotting error at $t = 8\ \text{h}$ against total rate-function calls $N_{\text{fev}}$:
# at $512$ calls, Euler's error is still $\approx 7 \times 10^{-4}\ \text{mol/L}$ while `RK4` reaches
# $\approx 7 \times 10^{-10}\ \text{mol/L}$.
#
# ### How to Read Figure 12.1
# - Look at **Panel (b)**: when $f(t, t_{\text{end}}) \equiv f(t)$ independent of $y$, `RK4`'s update
#   $\frac{h}{6}(k_1 + 2 k_2 + 2 k_3 + k_4)$ reduces **identically** to Simpson's 1/3 integration rule
#   (Lesson 09) — explaining why both share fourth-order $\mathcal{O}(h^4)$ convergence.
#
# ## 5. Summary and Self-Check Questions
#
# - **Classical `RK4`** uses 4 slope evaluations per step and achieves **fourth-order** global error $\mathcal{O}(h^4)$: halving $h$ divides the error by $16$.
# - Any higher-order ODE like a spring-mass oscillator $m\ddot{x} + c\dot{x} + k x = F(t)$ turns into a first-order vector system by setting $\mathbf{y} = [x,\ v]^\top$ with $\dot{x} = v$ and $\dot{v} = (F - c v - k x)/m$.
# - In daily engineering work, call `scipy.integrate.solve_ivp(f, (t0, tf), y0)`, which runs an adaptive 5th/4th-order Runge–Kutta pair (`RK45`) that automatically shrinks and grows $h$ to meet `rtol` and `atol`.
#
# <details>
# <summary>Self-Check 1: Why do k2 and k3 get weight 2 in (k1 + 2*k2 + 2*k3 + k4)/6 while k1 and k4 get weight 1?</summary>
#
# Just like Simpson's 1/3 rule $\frac{h}{6}(f_0 + 4 f_{1/2} + f_1)$ over $[t_n, t_n + h]$, the midpoint
# receives weight $4$, split equally ( $2 + 2$ ) between the two midpoint slope estimates $k_2$ and $k_3$.
# </details>
#
# <details>
# <summary>Self-Check 2: How do you convert a second-order pendulum equation theta'' + (g/L)*sin(theta) = 0 into a form solve_ivp accepts?</summary>
#
# Define a 2-component state vector `y = [theta, omega]` and return `[omega, -(g / L) * math.sin(theta)]`.
# </details>
#
# <details>
# <summary>Self-Check 3: Why did C_A + C_B + C_C stay equal to 1.00000000000000 at every single RK4 step?</summary>
#
# Because the sum of the three rates in (12.1) is zero ( $-k_1 C_A + k_1 C_A - k_2 C_B + k_2 C_B = 0$ )
# at *every* stage $\mathbf{k} _1, \mathbf{k} _2, \mathbf{k} _3, \mathbf{k} _4$, any linear combination of
# the stages preserves linear conservation invariants up to rounding error.
# </details>
#
# ## 6. Exercises
#
# **Exercise 12.1 [Verify]:** Perform one `RK4` step of size $h = 0.2$ by hand on $\mathrm{d}y/\mathrm{d}t = -2 t y$,
# $y(0) = 1.0$ (exact $y(t) = e^{-t^2}$, so $y(0.2) = e^{-0.04}$ ), then verify `nm101.odes.rk4_solve` at
# $t = 1.0$ for $N = 5, 10, 20$ steps and confirm the $16\times$ error ratio.
#
# **Exercise 12.2 [Diagnose]:** Consider a **stiff** fast-plus-slow decay $\mathrm{d}y/\mathrm{d}t = -100 (y - \cos t) - \sin t$,
# $y(0) = 1.0$ (whose exact smooth solution is simply $y(t) = \cos t$, because the $e^{-100 t}$ transient
# has zero amplitude). Integrate over $t \in [0, 2]$ with `nm101.odes.rk4_solve` at $N = 40$ steps
# ( $h = 0.05 \implies \lvert h\lambda\rvert = 5.0 > 2.785$, unstable blowup) versus $N = 100$ steps
# ( $h = 0.02 \implies \lvert h\lambda\rvert = 2.0 < 2.785$, stable), and compare with
# `scipy.integrate.solve_ivp(..., method="Radau")`.
#
# **Exercise 12.3 [Extend]:** Convert a damped mechanical vibration system $m\ddot{x} + c\dot{x} + k x = 0$
# ( $m = 2.0\ \text{kg}$, $c = 1.6\ \text{N}\cdot\text{s/m}$, $k = 50.0\ \text{N/m}$, $x(0) = 0.10\ \text{m}$,
# $\dot{x}(0) = 0$ ) into a 2-state vector ODE $\mathbf{y} = [x, v]^\top$. Solve over $t \in [0, 4]\ \text{s}$
# using both `nm101.odes.rk4_solve` ( $N = 400$ ) and `scipy.integrate.solve_ivp`, verifying agreement to
# $< 10^{-7}\ \text{m}$.
#
# ### References
# - Chapra, S. C., & Canale, R. P. (2021). *Numerical Methods for Engineers* (8th ed., §25.3). McGraw-Hill.
# - Kiusalaas, J. (2013). *Numerical Methods in Engineering with Python 3* (3rd ed., §7.3). Cambridge University Press.
# - Kutta, W. (1901). Beitrag zur näherungsweisen Integration totaler Differentialgleichungen. *Zeitschrift für Mathematik und Physik*, 46, 435–453.
# - Runge, C. (1895). Über die numerische Auflösung von Differentialgleichungen. *Mathematische Annalen*, 46(2), 167–178.
