# %% [markdown]
# # Worked Solutions — Lesson 11: Euler's Method for Initial-Value ODEs
#
# Complete step-by-step solutions to Exercises 11.1–11.3.
#
# ## Exercise 11.1 [Verify]: Torricelli Tank Draining $\mathrm{d}h / \mathrm{d}t = -0.08\sqrt{h}$
#
# From $h_0 = 4.00\ \text{m}$ with $\Delta t = 5.0\ \text{s}$:
# - **Step 1:** $h_1 = 4.00 + 5.0(-0.08 \times 2.0) = 4.00 - 0.80 = 3.20\ \text{m}$.
# - **Step 2:** $h_2 = 3.20 + 5.0(-0.08 \sqrt{3.20}) = 3.20 - 0.40 \times 1.788854 = 2.484458\ \text{m}$
#   (exact at $t = 10\ \text{s}$ is $(2.0 - 0.4)^2 = 2.5600\ \text{m}$ ).

# %%
import math

from nm101 import odes

torr_f = lambda t, h: -0.08 * math.sqrt(max(h, 0.0))
h_ex_20 = (2.0 - 0.04 * 20.0) ** 2  # 1.44 m

eu_4 = odes.euler_solve(torr_f, 0.0, 20.0, 4.0, n_steps=4)
print("dt = 5 s first two steps (m):", np.round(eu_4["y"][:3], 6))
assert abs(eu_4["y"][1] - 3.20) < 1e-14
assert abs(eu_4["y"][2] - (3.20 - 0.4 * math.sqrt(3.20))) < 1e-14

errs_t = [abs(odes.euler_solve(torr_f, 0.0, 20.0, 4.0, n)["y"][-1] - h_ex_20) for n in (4, 8, 16, 32)]
print("Errors at t = 20 s (N=4,8,16,32):", [f"{e:.4e}" for e in errs_t], "| last ratio =", round(errs_t[-2] / errs_t[-1], 3))
assert 1.95 < (errs_t[-2] / errs_t[-1]) < 2.05

# %% [markdown]
# ## Exercise 11.2 [Diagnose]: Oversized Euler Time Steps Crossing $k\Delta t = 1$ and $k\Delta t = 2$

# %%
cool_f = lambda t, T: -0.045 * (T - 22.0)

osc_damped = odes.euler_solve(cool_f, 0.0, 250.0, 92.0, n_steps=8)   # dt = 31.25 min -> k*dt = 1.406
osc_blowup = odes.euler_solve(cool_f, 0.0, 250.0, 92.0, n_steps=5)   # dt = 50.0 min  -> k*dt = 2.25

print("dt = 31.25 min (1 < k*dt < 2):", np.round(osc_damped["y"], 2))
print("dt = 50.00 min (k*dt > 2)    :", np.round(osc_blowup["y"], 2))

assert np.min(osc_damped["y"]) < 22.0  # Unphysically freezes below room temperature 22 degC
assert abs(osc_blowup["y"][-1] - 22.0) > abs(osc_blowup["y"][0] - 22.0)  # Amplitude grows every step

# %% [markdown]
# ## Exercise 11.3 [Extend]: Second-Order Heun Predictor-Corrector (`RK2`) Loop

# %%
def heun_loop(f, t0: float, t_end: float, y0: float, n_steps: int) -> np.ndarray:
    dt = (t_end - t0) / n_steps
    y = np.zeros(n_steps + 1, dtype=float)
    y[0] = y0
    for n in range(n_steps):
        tn = t0 + n * dt
        s1 = f(tn, y[n])
        y_pred = y[n] + dt * s1
        s2 = f(tn + dt, y_pred)
        y[n + 1] = y[n] + 0.5 * dt * (s1 + s2)
    return y


t_ex_50 = 22.0 + 70.0 * math.exp(-0.045 * 50.0)
heun_errs = [abs(heun_loop(cool_f, 0.0, 50.0, 92.0, n)[-1] - t_ex_50) for n in (20, 40, 80)]
print("Heun RK2 errors (N=20,40,80):", [f"{e:.4e}" for e in heun_errs], "| ratios:", [round(heun_errs[0]/heun_errs[1], 2), round(heun_errs[1]/heun_errs[2], 2)])
assert 3.85 < (heun_errs[1] / heun_errs[2]) < 4.15

fig, axes = figure(1, 2)
tf = np.linspace(0.0, 250.0, 300)
axes[0].plot(tf, 22.0 + 70.0 * np.exp(-0.045 * tf), "-", color=COLORS["navy"], lw=1.8, label="Exact cooling")
axes[0].plot(osc_damped["t"], osc_damped["y"], "o--", color=COLORS["amber"], lw=1.5, label="$k\\Delta t = 1.41$ (oscillates)")
axes[0].plot(osc_blowup["t"], osc_blowup["y"], "s-", color=COLORS["crimson"], lw=1.6, label="$k\\Delta t = 2.25$ (diverges)")
axes[0].axhline(22.0, color=COLORS["muted"], ls=":")
axes[0].set_xlabel("Time $t$ (min)")
axes[0].set_ylabel("Temperature $T$ ($^\\circ\\mathrm{C}$)")
axes[0].legend(loc="upper left", fontsize=7.5)
panel_label(axes[0], "(a)", "Explicit Euler stability barrier $k\\Delta t \\leq 2$")

ns_cmp = [10, 20, 40, 80]
dts_cmp = [50.0 / n for n in ns_cmp]
eu_errs = [abs(odes.euler_solve(cool_f, 0.0, 50.0, 92.0, n)["y"][-1] - t_ex_50) for n in ns_cmp]
rk2_errs = [abs(heun_loop(cool_f, 0.0, 50.0, 92.0, n)[-1] - t_ex_50) for n in ns_cmp]
axes[1].loglog(dts_cmp, eu_errs, "o--", color=COLORS["crimson"], lw=1.5, label="Forward Euler $\\mathcal{O}(\\Delta t)$")
axes[1].loglog(dts_cmp, rk2_errs, "s-", color=COLORS["teal"], lw=1.7, label="Heun predictor-corrector $\\mathcal{O}(\\Delta t^2)$")
axes[1].set_xlabel("Step size $\\Delta t$ (min)")
axes[1].set_ylabel("Error at $t = 50$ min ($^\\circ\\mathrm{C}$)")
axes[1].legend(loc="upper left", fontsize=7.6)
panel_label(axes[1], "(b)", "Averaging start & end slopes doubles order")

show_figure(fig, "solution_11")

# %% [markdown]
# **Figure S11.1.** (a) Breakdown of Forward Euler when $k\Delta t > 1$ (nonphysical sub-ambient
# ringing) and $k\Delta t > 2$ (growing instability). (b) Upgrading Forward Euler to Heun's two-slope
# predictor–corrector boosts convergence from $\mathcal{O}(\Delta t)$ to $\mathcal{O}(\Delta t^2)$.
