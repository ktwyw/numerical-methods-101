# %% [markdown]
# # Worked Solutions — Lesson 12: Classical Fourth-Order Runge-Kutta (`RK4`)
#
# **Companion Lesson:** [Lesson 12 — Classical Fourth-Order Runge-Kutta (RK4)](../notebooks/12_runge_kutta_rk4.ipynb) | **Exercises Covered:** 12.1 [Verify], 12.2 [Diagnose], 12.3 [Extend]
#
# These worked solutions execute all four `RK4` stage slopes by hand to 7-digit accuracy on a single step, diagnose why stiff fast-transient ODEs blow up once $\lvert h\lambda\rvert > 2.785$ unless an implicit solver (`method="Radau"`) is used, and convert a second-order damped mechanical vibration equation into a two-state `RK4` system.
#
# ---
#
# ## Exercise 12.1 [Verify]: Hand `RK4` Step on $\mathrm{d}y/\mathrm{d}t = -2 t y$, $y(0) = 1.0$, $h = 0.2$
#
# ### Goal and Complete Four-Stage Hand Calculation
# The exact solution of $\mathrm{d}y/\mathrm{d}t = -2 t y$ with $y(0) = 1$ is the Gaussian bell curve $y(t) = e^{-t^2}$, so at $t_1 = 0.2$ the exact value is $e^{-0.04} = 0.960789439$ (notice Forward Euler would use $k_1 = 0$ and predict $y_1 = 1.000000$, missing the entire drop). Tracing `RK4`'s four stages over $[0, 0.2]$ ( $h = 0.2$, half-step $h / 2 = 0.1$ ):
#
# 1. **Start slope:** $k_1 = f(0.0,\ 1.0) = -2(0.0)(1.0) = 0.00000$.
# 2. **First midpoint trial** at $t = 0.1$, $y = 1.0 + 0.1(0.0) = 1.0$:
#    $k_2 = f(0.1,\ 1.0) = -2(0.1)(1.0) = -0.20000$.
# 3. **Refined midpoint trial** at $t = 0.1$, $y = 1.0 + 0.1(-0.20000) = 0.98000$:
#    $k_3 = f(0.1,\ 0.98000) = -2(0.1)(0.98000) = -0.19600$.
# 4. **End-of-step trial** at $t = 0.2$, $y = 1.0 + 0.2(-0.19600) = 0.96080$:
#    $k_4 = f(0.2,\ 0.96080) = -2(0.2)(0.96080) = -0.38432$.
# 5. **Simpson-weighted `(1, 2, 2, 1) / 6` update:**
#    $$y_1 = 1.0 + \frac{0.2}{6}\bigl(0.0 + 2(-0.20000) + 2(-0.19600) - 0.38432\bigr) = 1.0 - \frac{0.235264}{6} = 0.960789333.$$
#
# One single step of size $h = 0.2$ matches $e^{-0.04} = 0.960789439$ to **7 decimal places** (error $1.06 \times 10^{-7}$ ).

# %%
import math
from scipy.integrate import solve_ivp

from nm101 import calculus, odes

f_gauss = lambda t, y: -2.0 * t * y
rk_5 = odes.rk4_solve(f_gauss, 0.0, 1.0, 1.0, n_steps=5)
y1_hand = 1.0 + (0.2 / 6.0) * (0.0 + 2.0 * (-0.20) + 2.0 * (-0.1960) - 0.38432)
print(f"Step 1 (t = 0.2): hand = {y1_hand:.9f}, nm101 = {rk_5['y'][1]:.9f}, exact = {math.exp(-0.04):.9f}")
assert abs(rk_5["y"][1] - y1_hand) < 1e-15

errs_g = [abs(odes.rk4_solve(f_gauss, 0.0, 1.0, 1.0, n)["y"][-1] - math.exp(-1.0)) for n in (5, 10, 20)]
print(
    "Errors at t = 1 (N=5,10,20):",
    [f"{e:.3e}" for e in errs_g],
    f"| last ratio = {errs_g[1] / errs_g[2]:.2f}x (p = {calculus.observed_order(errs_g[1], errs_g[2]):.2f})",
)
assert 14.5 < (errs_g[1] / errs_g[2]) < 18.0

# %% [markdown]
# ### What the Numbers Mean in Practice
# Halving $h$ from $0.10$ ( $N = 10$ ) to $0.05$ ( $N = 20$ ) cuts the global error at $t = 1$ by $15.85\times$ (`1.625e-06 -> 1.025e-07`, $p = 3.99$ ), confirming fourth-order convergence.
#
# ---
#
# ## Exercise 12.2 [Diagnose]: Explicit `RK4` Stiff Stability Limit $\lvert h\lambda\rvert \approx 2.785$ vs. Implicit `Radau`
#
# ### Goal and Stiffness Diagnosis
# Consider $\mathrm{d}y/\mathrm{d}t = -100\bigl(y - \cos t\bigr) - \sin t$ with $y(0) = 1$, whose exact solution is simply the slow wave $y(t) = \cos t$ because the fast $e^{-100 t}$ transient starts at zero amplitude. Even though $\cos t$ varies gently on a timescale of seconds, any tiny rounding perturbation wakes up the fast eigenvalue $\lambda = -100\ \text{s}^{-1}$:
#
# - On $\mathrm{d}u/\mathrm{d}t = \lambda u$, `RK4` multiplies perturbations by the degree-4 Taylor polynomial $R(z) = 1 + z + \frac{z^2}{2} + \frac{z^3}{6} + \frac{z^4}{24}$ where $z = h\lambda$.
# - For real negative $z$, $\lvert R(z)\rvert \le 1$ requires $\lvert h\lambda\rvert \le 2.7853$. At $h = 0.05\ \text{s}$ ( $\lvert h\lambda\rvert = 5.0 > 2.785$ ), $\lvert R(-5)\rvert = \lvert 1 - 5 + 12.5 - 20.83 + 26.04\rvert \approx 13.7 > 1$, so `RK4` blows up past $10^{30}$.
# - Shrinking to $h = 0.02\ \text{s}$ ( $\lvert h\lambda\rvert = 2.0 < 2.785$ ) restores stability, while SciPy's implicit `solve_ivp(..., method="Radau")` stays unconditionally stable at large adaptive steps determined solely by the slow $\cos t$ curvature.

# %%
stiff_f = lambda t, y: -100.0 * (y - np.cos(t)) - np.sin(t)

rk_unstable = odes.rk4_solve(stiff_f, 0.0, 2.0, 1.0, n_steps=40)   # h = 0.05 -> |h*lambda| = 5.0 > 2.785
rk_stable = odes.rk4_solve(stiff_f, 0.0, 2.0, 1.0, n_steps=100)    # h = 0.02 -> |h*lambda| = 2.0 < 2.785
radau_sol = solve_ivp(stiff_f, (0.0, 2.0), [1.0], method="Radau", rtol=1e-7, atol=1e-9)

err_rk_stab = float(np.max(np.abs(rk_stable["y"] - np.cos(rk_stable["t"]))))
err_radau = float(np.max(np.abs(radau_sol.y[0] - np.cos(radau_sol.t))))
print(f"RK4 (h = 0.05, |h*lam| = 5.0) max |y|         = {np.max(np.abs(rk_unstable['y'])):.2e} (diverged)")
print(f"RK4 (h = 0.02, |h*lam| = 2.0) max error       = {err_rk_stab:.2e}")
print(f"SciPy Radau ({len(radau_sol.t) - 1} adaptive steps) max error = {err_radau:.2e}")

assert np.max(np.abs(rk_unstable["y"])) > 1e6
assert err_rk_stab < 1e-4 and err_radau < 1e-6

# %% [markdown]
# ### What the Numbers Mean in Practice
# If an explicit `RK4` or `RK45` simulation mysteriously crawls with tiny steps or explodes even though the physical solution looks completely flat, you have a **stiff** problem (common in fast chemical kinetics and RC thermal networks): switch `solve_ivp` to `method="Radau"` or `method="BDF"`.
#
# ---
#
# ## Exercise 12.3 [Extend]: Damped Spring-Mass Oscillator $m\ddot{x} + c\dot{x} + k x = 0$
#
# ### Goal and First-Order State-Vector Reduction
# Every second-order mechanical equation $m\ddot{x} + c\dot{x} + k x = 0$ becomes a first-order vector ODE $\mathrm{d}\mathbf{y}/\mathrm{d}t = \mathbf{f}(t, \mathbf{y})$ by stacking position and velocity into $\mathbf{y} = [x,\ v]^{\mathsf{T}}$:
#
# $$\frac{\mathrm{d}}{\mathrm{d}t}\begin{bmatrix} x \\ v \end{bmatrix} = \begin{bmatrix} v \\ -(c v + k x) / m \end{bmatrix}.$$
#
# For $m = 2.0\ \text{kg}$, $c = 1.6\ \text{N}\cdot\text{s/m}$, and $k = 50.0\ \text{N/m}$ released from rest at $x(0) = 0.10\ \text{m}$, the natural frequency is $\omega_n = \sqrt{k / m} = 5.0\ \text{rad/s}$ and the damping ratio is $\zeta = c / (2\sqrt{m k}) = 0.08 < 1$ (underdamped ringing).

# %%
M_MASS, C_DAMP, K_SPRING = 2.0, 1.6, 50.0


def spring_rhs(t: float, state: np.ndarray) -> np.ndarray:
    pos, vel = state
    return np.array([vel, -(C_DAMP * vel + K_SPRING * pos) / M_MASS])


y0_vib = np.array([0.10, 0.0])
vib_rk4 = odes.rk4_solve(spring_rhs, 0.0, 4.0, y0_vib, n_steps=400)
vib_sci = solve_ivp(spring_rhs, (0.0, 4.0), y0_vib, t_eval=vib_rk4["t"], rtol=1e-11, atol=1e-13)

max_pos_diff = float(np.max(np.abs(vib_rk4["y"][:, 0] - vib_sci.y[0])))
print(f"Max position difference |nm101.rk4_solve - solve_ivp| = {max_pos_diff:.2e} m")
assert max_pos_diff < 1e-7

fig, axes = figure(1, 2)
axes[0].plot(rk_stable["t"], np.cos(rk_stable["t"]), "-", color=COLORS["navy"], lw=1.9, label="Exact $\\cos(t)$")
axes[0].plot(rk_stable["t"][::4], rk_stable["y"][::4], "o", color=COLORS["teal"], ms=4.0, label="RK4 ($h=0.02$, stable)")
axes[0].plot(radau_sol.t, radau_sol.y[0], "s--", color=COLORS["amber"], ms=4.5, lw=1.3, label=f"SciPy Radau ({len(radau_sol.t) - 1} steps)")
axes[0].set_xlabel("Time $t$ (s)")
axes[0].set_ylabel("$y(t)$")
axes[0].legend(loc="lower left", fontsize=7.6)
panel_label(axes[0], "(a)", "Stiff decay: stable RK4 vs. implicit Radau")

axes[1].plot(vib_rk4["t"], vib_rk4["y"][:, 0] * 100, "-", color=COLORS["cobalt"], lw=1.8, label="Displacement $x(t)$ (cm)")
axes[1].plot(vib_rk4["t"], vib_rk4["y"][:, 1] * 10, "--", color=COLORS["crimson"], lw=1.4, label="Velocity $v(t) \\times 10$ (dm/s)")
axes[1].axhline(0.0, color=COLORS["ink"], lw=0.75)
axes[1].set_xlabel("Time $t$ (s)")
axes[1].set_ylabel("Response")
axes[1].legend(loc="upper right", fontsize=7.6)
panel_label(axes[1], "(b)", "Damped 2-state spring-mass oscillation")

show_figure(fig, "solution_12")

# %% [markdown]
# **Figure S12.1.** (a) Stiff test ODE integrated cleanly once explicit `RK4` satisfies $\lvert h\lambda\rvert = 2.0 < 2.785$ or with adaptive implicit `Radau` steps. (b) Coupled displacement and velocity histories of the underdamped spring-mass oscillator.
#
# ### How to Read Figure S12.1
# - **Panel (a):** Notice how `Radau` places wide steps (`~0.1 s`, where explicit `RK4` would explode by $10^{60}$ ) right along the smooth cosine because implicit stages damp $\lambda = -100$ unconditionally.
# - **Panel (b):** Velocity $v(t)$ crosses zero at every displacement peak/trough and peaks negatively one-quarter cycle after release, agreeing with `solve_ivp` to `2.40e-08 m` across 400 steps.
# - **Key Takeaway:** Stacking `[position, velocity]` lets the exact same 15-line `RK4` loop solve multi-degree-of-freedom vibrations, pendulums, and coupled reactor balances.
