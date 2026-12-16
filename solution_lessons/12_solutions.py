# %% [markdown]
# # Worked Solutions — Lesson 12: Classical Fourth-Order Runge-Kutta (`RK4`)
#
# Complete step-by-step solutions to Exercises 12.1–12.3.
#
# ## Exercise 12.1 [Verify]: Hand `RK4` Step on $\mathrm{d}y/\mathrm{d}t = -2 t y$, $y(0) = 1.0$, $h = 0.2$
#
# - $k_1 = -2(0)(1.0) = 0.0$.
# - $k_2 = -2(0.1)(1.0 + 0) = -0.20$.
# - $k_3 = -2(0.1)(1.0 + 0.1(-0.20)) = -0.2 \times 0.98 = -0.1960$.
# - $k_4 = -2(0.2)(1.0 + 0.2(-0.1960)) = -0.4 \times 0.9608 = -0.38432$.
# - $y_1 = 1.0 + \frac{0.2}{6}(0 - 0.40 - 0.3920 - 0.38432) = 1.0 - \frac{0.235264}{6} = 0.960789333$
#   (exact $e^{-0.04} = 0.960789439$ — accurate to **7 decimal places** in a single step).

# %%
import math
from scipy.integrate import solve_ivp

from nm101 import odes

f_gauss = lambda t, y: -2.0 * t * y
rk_5 = odes.rk4_solve(f_gauss, 0.0, 1.0, 1.0, n_steps=5)
y1_hand = 1.0 + (0.2 / 6.0) * (0.0 + 2.0 * (-0.20) + 2.0 * (-0.1960) - 0.38432)
print(f"Step 1 (t = 0.2): hand = {y1_hand:.9f}, nm101 = {rk_5['y'][1]:.9f}, exact = {math.exp(-0.04):.9f}")
assert abs(rk_5["y"][1] - y1_hand) < 1e-15

errs_g = [abs(odes.rk4_solve(f_gauss, 0.0, 1.0, 1.0, n)["y"][-1] - math.exp(-1.0)) for n in (5, 10, 20)]
print("Errors at t = 1 (N=5,10,20):", [f"{e:.3e}" for e in errs_g], "| last ratio =", round(errs_g[1] / errs_g[2], 2))
assert 14.5 < (errs_g[1] / errs_g[2]) < 18.0

# %% [markdown]
# ## Exercise 12.2 [Diagnose]: Explicit `RK4` Stiff Stability Limit $\lvert h\lambda\rvert \approx 2.785$ vs. Implicit `Radau`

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
# ## Exercise 12.3 [Extend]: Damped Spring-Mass Oscillator $m\ddot{x} + c\dot{x} + k x = 0$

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
axes[0].plot(radau_sol.t, radau_sol.y[0], "s--", color=COLORS["amber"], ms=4.5, lw=1.3, label=f"SciPy Radau ({len(radau_sol.t)-1} steps)")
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
# **Figure S12.1.** (a) Stiff test ODE integrated cleanly once explicit `RK4` satisfies
# $\lvert h\lambda\rvert = 2.0 < 2.785$ or with just a handful of implicit `Radau` steps. (b) Coupled
# displacement and velocity histories of the underdamped spring–mass oscillator.
