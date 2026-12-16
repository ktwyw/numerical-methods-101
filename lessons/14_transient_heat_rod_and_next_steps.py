# %% [markdown]
# # Lesson 14: 1D Transient Heat Conduction and What Comes Next
#
# **Part V — Differential Equations & What Comes Next** | **Prerequisites:** Lessons 11 & 13 | **Study Time:** ~50 min | **Worked Solutions:** [14_solutions.ipynb](../solutions/14_solutions.ipynb)
#
# ## 1. Learning Objectives and Engineering Problem
#
# **Engineering Problem:** A $L = 0.20\ \text{m}$ stainless-steel bar ( $\alpha = 4.0 \times 10^{-6}\ \text{m}^2/\text{s}$ )
# leaves an oven uniformly hot at $T_{\text{init}} = 100\ ^\circ\text{C}$, and at $t = 0$ both ends are
# quenched to $0\ ^\circ\text{C}$ in ice-water clamps. On a 20-panel spatial grid ( $\Delta x = 1.0\ \text{cm}$ ),
# how does the temperature profile $T(x, t)$ cool in **both space and time** — and why does our simulation
# stay silky-smooth at time step $\Delta t = 11.25\ \text{s}$ yet **erupt into** $\pm 250\ ^\circ\text{C}$
# **sawtooth spikes** within 90 steps the moment we nudge $\Delta t$ up to $13.50\ \text{s}$?
#
# This final lesson brings together Lessons 08 and 11 into your first **Partial Differential Equation
# (PDE)** solver — and shows you where your journey continues in [`engnumeric`](https://github.com/ktwyw/engnumeric).
#
# By the end of this lesson you will be able to:
# 1. Combine Forward Euler in time (Lesson 11) with central differences in space (Lesson 08) to build
#    the **FTCS (Forward-Time Central-Space)** 1D heat-equation loop in 12 lines.
# 2. Explain physically and algebraically why the dimensionless **mesh Fourier number**
#    $r = \alpha \Delta t / \Delta x^2$ must satisfy $r \le 0.5$ for explicit stability.
# 3. Map every beginner method you built in `numerical-methods-101` onto its industrial-strength
#    counterpart in SciPy and [`engnumeric`](https://github.com/ktwyw/engnumeric).
#
# ## 2. Physical Principles and Geometric Picture
#
# Fourier's transient heat-diffusion PDE equates local thermal storage to net conductive curvature:
#
# $$
# \frac{\partial T}{\partial t} = \alpha \frac{\partial^2 T}{\partial x^2}, \qquad
# T(0, t) = T(L, t) = 0, \qquad T(x, 0) = T_{\text{init}}(x). \tag{14.1}
# $$
#
# Replacing $\partial T / \partial t$ by a forward step $\Delta t$ and $\partial^2 T / \partial x^2$ by
# a central second difference $\Delta x = L / N_x$ gives the **explicit FTCS update** in terms of the
# dimensionless mesh Fourier number $r = \alpha \Delta t / \Delta x^2$:
#
# $$
# T_i^{n+1} = T_i^n + r \bigl(T_{i-1}^n - 2 T_i^n + T_{i+1}^n\bigr)
# = r T_{i-1}^n + (1 - 2r) T_i^n + r T_{i+1}^n. \tag{14.2}
# $$
#
# Look closely at the middle weight $(1 - 2r)$:
# - When $r \le 0.5$, all three weights $(r,\ 1 - 2r,\ r)$ are **non-negative** and sum to $1$:
#   $T_i^{n+1}$ is a physical weighted average of its neighbors, so temperatures can never exceed their
#   neighbors or oscillate.
# - When $r > 0.5$, $(1 - 2r)$ turns **negative** (and an alternating $+1, -1, +1$ sawtooth wave gets
#   multiplied by $1 - 4r < -1$ every step), causing runaway alternating blow-up.
#
# | Symbol | Meaning | Steel-Rod Values |
# | :--- | :--- | :--- |
# | $\alpha = k / (\rho c_p)$ | Thermal diffusivity of stainless steel | $4.0 \times 10^{-6}\ \text{m}^2/\text{s}$ |
# | $\Delta x = L / N_x,\ \Delta t$ | Spatial grid spacing and time step | $0.01\ \text{m}$ ( $N_x = 20$ ); $\text{s}$ |
# | $r = \alpha \Delta t / \Delta x^2$ | Dimensionless mesh Fourier number (stability limit $r \le 0.5$ ) | $\Delta t_{\max} = 0.5 \times 10^{-4} / (4 \times 10^{-6}) = 12.5\ \text{s}$ |
#
# ### By-Hand Single Step on a Sine Mode $T(x, 0) = 100\sin(\pi x / L)$ ( $N_x = 4$, $\Delta x = 0.05\ \text{m}$, $r = 0.25$ )
#
# At $N_x = 4$, nodes are $x = [0, 0.05, 0.10, 0.15, 0.20]\ \text{m}$ with
# $T^0 = [0,\ 70.7107,\ 100.0000,\ 70.7107,\ 0]\ ^\circ\text{C}$:
# 1. With $r = 0.25$ ( $\Delta t = 0.25 \times 0.05^2 / 4\times 10^{-6} = 156.25\ \text{s}$ ), equation
#    (14.2) gives the simple neighbor average $T_i^1 = 0.25 T_{i-1}^0 + 0.50 T_i^0 + 0.25 T_{i+1}^0$.
# 2. Midpoint $i = 2$: $T_2^1 = 0.25(70.7107) + 0.50(100.0) + 0.25(70.7107) = 85.3553\ ^\circ\text{C}$
#    (exact $100 \exp(-\alpha (\pi/L)^2 \Delta t) = 85.71\ ^\circ\text{C}$ ).
#
# ## 3. Inside the Algorithm: A Plain-Loop Function
#
# Here is the complete 1D heat-conduction PDE solver in 12 lines of plain nested `for` loops:

# %%
import math

ALPHA = 4.0e-6
L_ROD = 0.20


def exact_sine_rod(x, t: float):
    x_arr = np.asarray(x, dtype=float)
    return 100.0 * np.sin(np.pi * x_arr / L_ROD) * math.exp(-ALPHA * ((math.pi / L_ROD) ** 2) * t)


def simple_ftcs_rod(nx: int, dt: float, n_steps: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Explicit FTCS 1D heat equation on T(x, 0) = 100 sin(pi x / L) with T = 0 ends."""
    dx = L_ROD / nx
    r = ALPHA * dt / (dx * dx)
    x = np.linspace(0.0, L_ROD, nx + 1)
    T = 100.0 * np.sin(np.pi * x / L_ROD)
    T[0], T[-1] = 0.0, 0.0

    for _step in range(n_steps):
        T_next = np.zeros_like(T)
        for i in range(1, nx):
            T_next[i] = T[i] + r * (T[i - 1] - 2.0 * T[i] + T[i + 1])
        T = T_next
    return x, T, r


x4, T4_one, r4 = simple_ftcs_rod(nx=4, dt=156.25, n_steps=1)
print(f"4-panel 1-step check (r = {r4:.2f}): midpoint T_2^1 = {T4_one[2]:.4f} degC (hand = 85.3553)")
assert abs(T4_one[2] - (50.0 + 25.0 * math.sqrt(2.0))) < 1e-12

# %% [markdown]
# ### Common Beginner Pitfalls
#
# - **Overwriting `T[i]` in place during an explicit FTCS time step:** Unlike steady-state Gauss–Seidel
#   (Lesson 05), time-accurate FTCS must compute `T_next[i]` strictly from the *previous* time level
#   `T[:]`, otherwise left-to-right updates distort the wave speed and symmetry.
# - **Refining** $\Delta x$ **by** $2\times$ **without cutting** $\Delta t$ **by** $4\times$: Because $\Delta x^2$ sits
#   in the denominator of $r = \alpha\Delta t / \Delta x^2$, halving $\Delta x$ requires **quartering**
#   $\Delta t$ to stay below $r = 0.5$ — which motivates unconditionally stable implicit Crank–Nicolson
#   in `engnumeric` Chapter 15.
#
# ## 4. Using `nm101`, Testing the Stability Limit, and Visualizing the Geometry
#
# Let us run `nm101.odes.heat_rod_ftcs` on a $N_x = 20$ grid ( $\Delta x = 0.01\ \text{m}$, critical time
# step $\Delta t_{\max} = 12.5\ \text{s}$ ) first at a stable step $\Delta t = 11.25\ \text{s}$ ( $r = 0.45 \le 0.5$ )
# and then just $8\%$ past the stability wall at $\Delta t = 13.50\ \text{s}$ ( $r = 0.54 > 0.5$ ).

# %%
from nm101 import odes

init_sine = lambda x: 100.0 * math.sin(math.pi * x / L_ROD)
# Add tiny 1e-3 degC sensor ripple on the unstable run so the Nyquist grid mode is visible within 60 steps
init_perturbed = lambda x: 100.0 * math.sin(math.pi * x / L_ROD) + 1e-3 * math.sin(19.0 * math.pi * x / L_ROD)

stable = odes.heat_rod_ftcs(ALPHA, L_ROD, nx=20, dt=11.25, n_steps=80, t_left=0.0, t_right=0.0, t_init=init_sine)
unstable = odes.heat_rod_ftcs(ALPHA, L_ROD, nx=20, dt=13.50, n_steps=90, t_left=0.0, t_right=0.0, t_init=init_perturbed)

t_final_stable = stable["t"][-1]
err_stable = float(np.max(np.abs(stable["T"][-1] - exact_sine_rod(stable["x"], t_final_stable))))
peak_unstable = float(np.max(np.abs(unstable["T"][-1])))

print(f"Stable   (r = {stable['fourier_r']:.2f} <= 0.5): t = {t_final_stable:.0f} s, max error vs exact = {err_stable:.4f} degC")
print(f"Unstable (r = {unstable['fourier_r']:.2f} >  0.5): blows up to +- {peak_unstable:.1f} degC sawtooth")

assert abs(stable["fourier_r"] - 0.45) < 1e-12 and err_stable < 0.15
assert abs(unstable["fourier_r"] - 0.54) < 1e-12 and peak_unstable > 50.0

fig, axes = figure(1, 2)

# Panel (a): Smooth cooling snapshots at r = 0.45 against the exact Fourier sine decay
for step_idx, col, ls in ((0, COLORS["crimson"], "-"), (20, COLORS["amber"], "--"), (45, COLORS["cerulean"], "-."), (80, COLORS["navy"], "-")):
    t_now = stable["t"][step_idx]
    axes[0].plot(stable["x"] * 100, exact_sine_rod(stable["x"], t_now), ls=ls, color=col, lw=1.6, label=f"$t = {t_now:.0f}$ s")
    axes[0].plot(stable["x"][::2] * 100, stable["T"][step_idx, ::2], "o", color=col, ms=3.8)
axes[0].set_xlabel("Position along rod $x$ (cm)")
axes[0].set_ylabel("Temperature $T(x, t)$ ($^\\circ\\mathrm{C}$)")
axes[0].legend(loc="upper right", fontsize=7.6)
panel_label(axes[0], "(a)", "Stable FTCS cooling at $r = 0.45 \\leq 0.5$")

# Panel (b): Sawtooth instability just past the boundary at r = 0.54 > 0.5
t_u = unstable["t"][-1]
axes[1].plot(unstable["x"] * 100, exact_sine_rod(unstable["x"], t_u), "--", color=COLORS["teal"], lw=1.7, label="True physical profile")
axes[1].plot(unstable["x"] * 100, unstable["T"][-1], "o-", color=COLORS["crimson"], ms=3.8, lw=1.3, label="FTCS at $r = 0.54 > 0.5$")
axes[1].set_xlabel("Position along rod $x$ (cm)")
axes[1].set_ylabel("Temperature $T(x, t)$ ($^\\circ\\mathrm{C}$)")
axes[1].legend(loc="upper right", fontsize=7.6)
panel_label(axes[1], "(b)", "Sawtooth blow-up 8% past $r = 0.5$")

show_figure(fig, "lesson_14_heat_ftcs")

# %% [markdown]
# **Figure 14.1.** (a) Explicit FTCS cooling of a $20\ \text{cm}$ stainless-steel rod at $r = 0.45 \le 0.5$:
# discrete dots match the analytical exponential-sine decay across $900\ \text{s}$ to within $0.13\ ^\circ\text{C}$.
# (b) Pushing the time step just $8\%$ past the stability barrier to $r = 0.54 > 0.5$ turns $10^{-3}\ ^\circ\text{C}$
# grid noise into a macroscopic alternating sawtooth oscillation within 90 steps.
#
# ### Where to Go Next: Your Bridge from `numerical-methods-101` to `engnumeric`
#
# Congratulations — you have built and verified all **15 core numerical methods** of second-year
# engineering from scratch. Whenever a real project pushes past these sophomore foundations, open the
# corresponding chapter in the upper-division companion book
# [**`engnumeric`**](https://github.com/ktwyw/engnumeric):
#
# | What You Mastered Here (`numerical-methods-101`) | Next Step When Problems Get Tougher ([`engnumeric`](https://github.com/ktwyw/engnumeric)) |
# | :--- | :--- |
# | Lessons 00–02: Machine epsilon, Bisection, Newton & Secant | **Ch 01–03:** Kahan/Welford compensated arithmetic, safeguarded Brent, polynomial roots & coupled nonlinear Newton/Broyden systems |
# | Lessons 03–05: $3\times 3$ Elimination, Pivoting, Jacobi/GS | **Ch 04–06:** LU/Cholesky/QR factorizations, preconditioned Conjugate Gradients, GMRES, geometric Multigrid, Eigenvalues & SVD |
# | Lessons 06–07: Straight-Line Fit & Cubic Splines | **Ch 07–09:** Chebyshev spectral approximation, PCHIP, nonlinear Levenberg–Marquardt regression & Fast Fourier Transforms (FFT) |
# | Lessons 08–10: Finite Differences, Simpson & Golden Section | **Ch 10–11:** Automatic differentiation, complex-step derivatives, adaptive Gauss–Kronrod/tanh–sinh & multivariable BFGS/SQP optimization |
# | Lessons 11–14: Euler, `RK4`, Tridiagonal BVP & FTCS Heat Rod | **Ch 12–17:** Adaptive Dormand–Prince `RK45`, stiff Radau/BDF solvers, spectral BVPs, Crank–Nicolson/TVD shock PDEs & 2D Finite Elements |
#
# ## 5. Summary and Self-Check Questions
#
# - **Explicit FTCS** $T_i^{n+1} = T_i^n + r(T_{i-1}^n - 2 T_i^n + T_{i+1}^n)$ is simple to code in two nested `for` loops, $\mathcal{O}(\Delta t + \Delta x^2)$ accurate, and stable if and only if $r = \alpha\Delta t / \Delta x^2 \le 0.5$.
# - You can also view FTCS through **Method of Lines**: spatial central differences turn $\partial T / \partial t = \alpha \partial^2 T / \partial x^2$ into a coupled vector ODE $\mathrm{d}\mathbf{T}/\mathrm{d}t = \mathbf{f}(\mathbf{T})$ that `scipy.integrate.solve_ivp` can integrate automatically.
#
# <details>
# <summary>Self-Check 1: If you refine a 1D heat rod from Nx = 20 panels to Nx = 100 panels (5x finer dx), how much smaller must dt become to keep FTCS stable?</summary>
#
# Because $r = \alpha \Delta t / \Delta x^2 \le 0.5$, cutting $\Delta x$ by $5\times$ requires cutting
# $\Delta t$ by $5^2 =$ $25\times$ ( $25\times$ more time steps, each with $5\times$ more nodes $=$ $125\times$ more work).
# </details>
#
# <details>
# <summary>Self-Check 2: What special accuracy bonus happens at the magic value r = 1/6?</summary>
#
# At $r = 1/6$, the leading $\mathcal{O}(\Delta t)$ time truncation error and $\mathcal{O}(\Delta x^2)$
# space truncation error cancel each other out, boosting FTCS on the 1D heat equation to
# $\mathcal{O}(\Delta t^2 + \Delta x^4)$.
# </details>
#
# <details>
# <summary>Self-Check 3: How do implicit methods like Crank-Nicolson avoid the r <= 0.5 time-step limit?</summary>
#
# By averaging spatial second differences across time levels $n$ and $n + 1$, requiring one fast
# $\mathcal{O}(N_x)$ tridiagonal Thomas solve (Lesson 13) per time step in exchange for **unconditional
# stability** at any $r > 0$.
# </details>
#
# ## 6. Exercises
#
# **Exercise 14.1 [Verify]:** A uniform initial rod $T(x, 0) = 100\ ^\circ\text{C}$ ( $x \in (0, L)$ )
# with $0\ ^\circ\text{C}$ ends is discretized into $N_x = 4$ panels ( $T^0 = [0, 100, 100, 100, 0]$ ).
# Compute two FTCS time steps at $r = 0.25$ by hand, then verify against `nm101.odes.heat_rod_ftcs`.
#
# **Exercise 14.2 [Diagnose]:** Using `nm101.odes.heat_rod_ftcs` on the sine-profile steel rod
# ( $N_x = 20$, `init_perturbed`), sweep $r \in \{0.40, 0.48, 0.50, 0.51, 0.55\}$ for 120 steps by setting
# $\Delta t = r \Delta x^2 / \alpha$. Print the maximum temperature at step 120 for each $r$ and confirm
# that the transition from smooth physical cooling ( $\le 100\ ^\circ\text{C}$ ) to nonphysical growth
# occurs sharply right across $r = 0.50$.
#
# **Exercise 14.3 [Extend]:** Solve the same quenched uniform rod ( $T_{\text{init}} = 100\ ^\circ\text{C}$
# at interior nodes, $T(0, t) = T(L, t) = 0\ ^\circ\text{C}$, $N_x = 20$ ) up to $t = 600\ \text{s}$ using
# the **Method of Lines** with `scipy.integrate.solve_ivp(..., method="BDF")` on the 19 interior ODEs
# $\mathrm{d}T_i/\mathrm{d}t = \alpha (T_{i-1} - 2 T_i + T_{i+1}) / \Delta x^2$, and verify it agrees
# with `nm101.odes.heat_rod_ftcs` ( $r = 0.125$, $\Delta t = 3.125\ \text{s}$, $192$ steps) to within
# $0.1\ ^\circ\text{C}$.
#
# ### References
# - Bergman, T. L., Lavine, A. S., Incropera, F. P., & DeWitt, D. P. (2017). *Fundamentals of Heat and Mass Transfer* (8th ed., §5.9). Wiley.
# - Chapra, S. C., & Canale, R. P. (2021). *Numerical Methods for Engineers* (8th ed., §30.2). McGraw-Hill.
# - Courant, R., Friedrichs, K., & Lewy, H. (1928). Über die partiellen Differenzengleichungen der mathematischen Physik. *Mathematische Annalen*, 100(1), 32–74.
# - Recktenwald, G. W. (2000). *Numerical Methods with MATLAB: Implementations and Applications* (§13.2). Prentice Hall.
