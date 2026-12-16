# %% [markdown]
# # Lesson 11: Euler's Method for Initial-Value ODEs
#
# **Part V — Differential Equations & What Comes Next** | **Prerequisites:** Lesson 08, first-order ODEs | **Study Time:** ~45 min | **Worked Solutions:** [11_solutions.ipynb](../solutions/11_solutions.ipynb)
#
# ## 1. Learning Objectives and Engineering Problem
#
# **Engineering Problem:** A stirred batch vessel of hot water at $T(0) = 92.0\ ^\circ\text{C}$ cools in
# a $T_{\infty} = 22.0\ ^\circ\text{C}$ room according to Newton's law of cooling,
# $\mathrm{d}T / \mathrm{d}t = -k (T - T_{\infty})$ with $k = 0.045\ \text{min}^{-1}$
# (`coffee_cooling.csv`). How do we march the temperature forward minute by minute in Python when we
# only know the starting temperature and the rate equation — and what goes wrong if a careless engineer
# picks a giant time step like $\Delta t = 50\ \text{min}$?
#
# **Forward Euler's method** is the simplest differential-equation solver in all of engineering: stand
# at $(t_n, T_n)$, compute the current slope $f(t_n, T_n)$, and take one straight-line step of length
# $\Delta t$ along that tangent.
#
# By the end of this lesson you will be able to:
# 1. Translate an initial-value ODE $\mathrm{d}y / \mathrm{d}t = f(t, y)$, $y(t_0) = y_0$ into a
#    10-line **Forward Euler** `for` loop and trace 3 steps by hand.
# 2. Verify visually and quantitatively that **halving** $\Delta t$ **cuts Euler's global error in half**
#    (**first-order accuracy**, $\mathcal{O}(\Delta t)$ ).
# 3. Diagnose **explicit step-size instability** when $\Delta t > 2 / k$ causes the numerical
#    temperature to overshoot room temperature and oscillate wildly.
#
# ## 2. Physical Principles and Geometric Picture
#
# Convective heat balance $m c_p \mathrm{d}T/\mathrm{d}t = -h A (T - T_\infty)$ defines cooling constant
# $k = h A / (m c_p)$:
#
# $$
# \frac{\mathrm{d}T}{\mathrm{d}t} = -k (T - T_{\infty}), \qquad T(0) = T_0,
# \qquad T_{\text{exact}}(t) = T_{\infty} + (T_0 - T_{\infty}) e^{-k t}. \tag{11.1}
# $$
#
# Replacing $\mathrm{d}T / \mathrm{d}t$ at $t_n$ by the forward difference $(T_{n+1} - T_n) / \Delta t$
# (Lesson 08) immediately yields **Euler's step**:
#
# $$
# T_{n+1} = T_n + \Delta t f(t_n, T_n) = T_n - k \Delta t (T_n - T_{\infty}). \tag{11.2}
# $$
#
# | Symbol | Meaning | Vessel Units |
# | :--- | :--- | :--- |
# | $T_0, T_{\infty}$ | Initial liquid temperature and ambient room temperature | $92.0\ ^\circ\text{C}$; $22.0\ ^\circ\text{C}$ |
# | $k$ | Cooling rate constant ( $1/\tau$, time constant $\tau = 22.2\ \text{min}$ ) | $0.045\ \text{min}^{-1}$ |
# | $\Delta t$ | Time step size $(t_{\text{end}} - t_0) / N$ | $\text{min}$ |
#
# ### By-Hand 2-Step Walkthrough ( $\Delta t = 10\ \text{min}$, $k \Delta t = 0.45$ )
#
# 1. **At** $t_0 = 0\ \text{min}$: $T_0 = 92.0\ ^\circ\text{C}$, slope $= -0.045(92.0 - 22.0) = -3.15\ ^\circ\text{C/min}$.
#    Step to $t_1 = 10\ \text{min}$: $T_1 = 92.0 + 10(-3.15) = 60.50\ ^\circ\text{C}$
#    (exact is $22 + 70 e^{-0.45} = 66.63\ ^\circ\text{C}$ — Euler followed the steep initial slope too long and *undershot*).
# 2. **At** $t_1 = 10\ \text{min}$: slope $= -0.045(60.50 - 22.0) = -1.7325\ ^\circ\text{C/min}$.
#    Step to $t_2 = 20\ \text{min}$: $T_2 = 60.50 + 10(-1.7325) = 43.175\ ^\circ\text{C}$ (exact is $50.46\ ^\circ\text{C}$ ).
#
# ## 3. Inside the Algorithm: A Plain-Loop Function
#
# Look how clear Euler's method is — one `for` loop updating time and state together:

# %%
import math


def cooling_rhs(t: float, temp: float, k: float = 0.045, t_amb: float = 22.0) -> float:
    return -k * (temp - t_amb)


def cooling_exact(t, k: float = 0.045, t0: float = 92.0, t_amb: float = 22.0):
    return t_amb + (t0 - t_amb) * np.exp(-k * np.asarray(t))


def simple_euler(f, t0: float, t_end: float, y0: float, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Forward Euler ODE solver in 9 lines of plain loop code."""
    dt = (t_end - t0) / n_steps
    t = np.zeros(n_steps + 1, dtype=float)
    y = np.zeros(n_steps + 1, dtype=float)
    t[0], y[0] = t0, y0
    for n in range(n_steps):
        y[n + 1] = y[n] + dt * f(t[n], y[n])
        t[n + 1] = t0 + (n + 1) * dt
    return t, y


t_coarse, y_coarse = simple_euler(cooling_rhs, 0.0, 50.0, 92.0, n_steps=5)
print("Coarse dt = 10 min Euler steps:", np.round(y_coarse, 3))
assert abs(y_coarse[1] - 60.50) < 1e-12 and abs(y_coarse[2] - 43.175) < 1e-12

# Verify first-order O(dt) convergence at t = 50 min as step count doubles
step_rows = []
prev_err = None
for n_s in (5, 10, 20, 40, 80, 160):
    _, y_arr = simple_euler(cooling_rhs, 0.0, 50.0, 92.0, n_s)
    err = abs(y_arr[-1] - float(cooling_exact(50.0)))
    ratio = "-" if prev_err is None else f"{prev_err / err:.2f}x"
    step_rows.append([n_s, f"{50.0 / n_s:.4f}", f"{y_arr[-1]:.4f}", f"{err:.4f}", ratio])
    prev_err = err

print_table(step_rows, ["n_steps", "dt (min)", "Euler T(50)", "|Error| (degC)", "Halving Ratio"])
assert 1.95 < (float(step_rows[-2][3]) / float(step_rows[-1][3])) < 2.05

# %% [markdown]
# ### Common Beginner Pitfalls
#
# - **Taking** $\Delta t > 2 / k$ **on a decaying system:** From (11.2), $T_{n+1} - T_\infty = (1 - k\Delta t)(T_n - T_\infty)$.
#   - If $1 < k\Delta t < 2$ ( $\Delta t > 22.2\ \text{min}$ here), $1 - k\Delta t < 0$: the water cools
#     **below room temperature** and bounces above and below $22\ ^\circ\text{C}$.
#   - If $k\Delta t > 2$ ( $\Delta t > 44.4\ \text{min}$ ), $\lvert 1 - k\Delta t\rvert > 1$: the oscillations
#     **grow larger every step** and blow up.
#
# ## 4. Using `nm101` Alongside Reference Data and Visualizing the Geometry
#
# Let us load `coffee_cooling.csv`, compare `nm101.odes.euler_solve` across step sizes against
# `scipy.integrate.solve_ivp`, and visualize both tangent-line drift and global $\mathcal{O}(\Delta t)$
# convergence.

# %%
from scipy.integrate import solve_ivp

from nm101 import datasets, odes

log = datasets.load("coffee_cooling.csv")
eu_5 = odes.euler_solve(cooling_rhs, 0.0, 50.0, 92.0, n_steps=5)
eu_25 = odes.euler_solve(cooling_rhs, 0.0, 50.0, 92.0, n_steps=25)
sp_sol = solve_ivp(cooling_rhs, (0.0, 50.0), [92.0], t_eval=log["time_min"], rtol=1e-10, atol=1e-12)

assert np.allclose(log["temp_C"], cooling_exact(log["time_min"]), atol=1e-4)
assert np.allclose(sp_sol.y[0], cooling_exact(log["time_min"]), atol=1e-8)

fig, axes = figure(1, 2)

# Panel (a): Cooling curve vs coarse (dt=10 min) and finer (dt=2 min) Euler polygons
t_fine = np.linspace(0.0, 50.0, 250)
axes[0].plot(t_fine, cooling_exact(t_fine), "-", color=COLORS["navy"], lw=2.0, label="Exact $22 + 70 e^{-0.045t}$")
axes[0].plot(log["time_min"], log["temp_C"], "o", color=COLORS["teal"], ms=5.0, label="Reference log (coffee_cooling.csv)")
axes[0].plot(eu_5["t"], eu_5["y"], "s--", color=COLORS["crimson"], ms=4.8, lw=1.5, label="Euler $\\Delta t = 10$ min")
axes[0].plot(eu_25["t"], eu_25["y"], ".-", color=COLORS["cobalt"], ms=3.5, lw=1.3, label="Euler $\\Delta t = 2$ min")
axes[0].axhline(22.0, color=COLORS["muted"], ls=":", lw=1.0, label="$T_\\infty = 22\\ ^\\circ\\mathrm{C}$")
axes[0].set_xlabel("Time $t$ (min)")
axes[0].set_ylabel("Liquid temperature $T$ ($^\\circ\\mathrm{C}$)")
axes[0].legend(loc="upper right", fontsize=7.5)
panel_label(axes[0], "(a)", "Euler tangent steps systematically undershoot")

# Panel (b): First-order O(dt) global error slope
n_grid = [5, 10, 20, 40, 80, 160, 320, 640]
dts = [50.0 / n for n in n_grid]
errs_50 = [abs(odes.euler_solve(cooling_rhs, 0.0, 50.0, 92.0, n)["y"][-1] - float(cooling_exact(50.0))) for n in n_grid]
axes[1].loglog(dts, errs_50, "o-", color=COLORS["cobalt"], ms=4.5, lw=1.7, label="Euler error at $t = 50$ min")
slope_triangle(axes[1], 0.3, 0.04, 1.0, width_decades=0.8, label="slope $1$ ($\\mathcal{O}(\\Delta t)$)", above=False)
axes[1].set_xlabel("Step size $\\Delta t$ (min)")
axes[1].set_ylabel("Final error $|T_N - T(50)|$ ($^\\circ\\mathrm{C}$)")
axes[1].legend(loc="upper left")
panel_label(axes[1], "(b)", "Halving $\\Delta t$ cuts Euler error by $2\\times$")

show_figure(fig, "lesson_11_euler")

# %% [markdown]
# **Figure 11.1.** (a) Stirred hot-water cooling from $92\ ^\circ\text{C}$ toward $22\ ^\circ\text{C}$:
# because the cooling curve bends upward ( $T''(t) > 0$ ), Forward Euler's straight tangent segments always
# step slightly *below* the true curve ( $\Delta t = 10\ \text{min}$ undershoots by $7\ ^\circ\text{C}$ near
# $t = 20\ \text{min}$ ), pulling onto the exact curve as $\Delta t$ shrinks. (b) Global error at
# $t = 50\ \text{min}$ vs. $\Delta t$ following an exact slope-1 line ( $\mathcal{O}(\Delta t)$ ).
#
# ### How to Read Figure 11.1
# - **Why global error is** $\mathcal{O}(\Delta t)$ **rather than** $\mathcal{O}(\Delta t^2)$: One single
#   Euler step makes a Taylor truncation error of $\frac{1}{2}\Delta t^2 T''$ (**local** error
#   $\mathcal{O}(\Delta t^2)$ ), but marching across a fixed time $t_{\text{end}}$ takes
#   $N = t_{\text{end}} / \Delta t$ steps, and $N \times \mathcal{O}(\Delta t^2) = \mathcal{O}(\Delta t)$.
#
# ## 5. Summary and Self-Check Questions
#
# - **Forward Euler** $y_{n+1} = y_n + \Delta t f(t_n, y_n)$ requires 1 slope evaluation per step and has **first-order** global accuracy $\mathcal{O}(\Delta t)$.
# - Getting 6 digits of accuracy with a first-order method would require $\sim 10^6$ tiny steps — which is why Lesson 12 upgrades Euler to fourth-order Runge–Kutta (`RK4`).
# - Explicit Euler on $\mathrm{d}y/\mathrm{d}t = -\lambda y$ ( $\lambda > 0$ ) stays monotone only for $\Delta t \le 1/\lambda$ and is stable only for $\Delta t \le 2/\lambda$.
#
# <details>
# <summary>Self-Check 1: If Euler's error at t = 50 min is 0.40 degC with dt = 1.0 min, what step size dt is needed to push the error below 0.01 degC?</summary>
#
# Because global error is proportional to $\Delta t$, reducing the error by $40\times$ requires shrinking
# $\Delta t$ by $40\times$, to $\Delta t \approx 1.0 / 40 = 0.025\ \text{min}$ ( $2,000$ steps).
# </details>
#
# <details>
# <summary>Self-Check 2: Does Euler's method also work when f(t, y) depends explicitly on time t (for example, room temperature cycling day and night)?</summary>
#
# Yes: you simply pass the current time `t[n]` into `f(t[n], y[n])` at every step — even when no
# closed-form exponential formula exists.
# </details>
#
# <details>
# <summary>Self-Check 3: Would Euler OVERshoot or UNDERshoot on a tank that is HEATING UP toward 100 degC?</summary>
#
# A heating curve $T(t) = 100 - 78 e^{-kt}$ bends **downward** ( $T''(t) < 0$ ), so each straight tangent
# segment rides slightly **above** the curve (**overshooting**).
# </details>
#
# ## 6. Exercises
#
# **Exercise 11.1 [Verify]:** A draining cylindrical water tank obeys Torricelli's law
# $\mathrm{d}h / \mathrm{d}t = -0.08\sqrt{h}$ ( $\text{m/s}$ ) from $h(0) = 4.00\ \text{m}$ (exact
# solution $h(t) = (2.0 - 0.04 t)^2$ ). Compute two Euler steps of $\Delta t = 5.0\ \text{s}$ by hand,
# then verify `nm101.odes.euler_solve` at $t = 20\ \text{s}$ for $N = 4, 8, 16, 32$ steps.
#
# **Exercise 11.2 [Diagnose]:** Run `nm101.odes.euler_solve` on Lesson 11's cooling problem
# ( $k = 0.045\ \text{min}^{-1}$, $T_0 = 92\ ^\circ\text{C}$, $T_\infty = 22\ ^\circ\text{C}$ ) over
# $t \in [0, 250]\ \text{min}$ with two overly large steps: (a) $\Delta t = 31.25\ \text{min}$ ( $N = 8$,
# where $1 < k\Delta t = 1.406 < 2$: unphysical damped freezing oscillations below $22\ ^\circ\text{C}$ ),
# and (b) $\Delta t = 50.0\ \text{min}$ ( $N = 5$, where $k\Delta t = 2.25 > 2$: growing explosive oscillations).
#
# **Exercise 11.3 [Extend]:** Improve Euler to **Heun's Predictor–Corrector (RK2)** in a 10-line loop:
# predict `y_pred = y[n] + dt * s1` with `s1 = f(t[n], y[n])`, evaluate the end slope
# `s2 = f(t[n] + dt, y_pred)`, and step with the average slope `y[n+1] = y[n] + 0.5 * dt * (s1 + s2)`.
# Test on Lesson 11's cooling vessel for $N = 10, 20, 40$ steps and verify that halving $\Delta t$ now
# cuts the error by $4\times$ ( $\mathcal{O}(\Delta t^2)$ ) instead of $2\times$.
#
# ### References
# - Burden, R. L., Faires, J. D., & Burden, A. M. (2015). *Numerical Analysis* (10th ed., §5.2). Cengage Learning.
# - Chapra, S. C., & Canale, R. P. (2021). *Numerical Methods for Engineers* (8th ed., §§25.1–25.2). McGraw-Hill.
# - Gilat, A., & Subramaniam, V. (2014). *Numerical Methods for Engineers and Scientists* (3rd ed., §§10.2–10.3). Wiley.
