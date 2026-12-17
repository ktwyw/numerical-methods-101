# %% [markdown]
# # Worked Solutions — Lesson 11: Euler's Method for Initial-Value ODEs
#
# **Companion Lesson:** [Lesson 11 — Euler's Method for Initial-Value ODEs](../notebooks/11_euler_method_for_odes.ipynb) | **Exercises Covered:** 11.1 [Verify], 11.2 [Diagnose], 11.3 [Extend]
#
# These worked solutions verify two manual Euler steps on Torricelli gravity tank draining, diagnose the explicit Euler step-size barriers ( $k\Delta t = 1$ for monotone cooling and $k\Delta t = 2$ for absolute stability), and show how averaging start and predicted end slopes in Heun's method (`nm101.odes.heun_solve`) doubles the order from $\mathcal{O}(\Delta t)$ to $\mathcal{O}(\Delta t^2)$.
#
# ---
#
# ## Exercise 11.1 [Verify]: Torricelli Tank Draining $\mathrm{d}h / \mathrm{d}t = -0.08\sqrt{h}$
#
# ### Goal and Exact Separation-of-Variables Benchmark
# Separating variables on $\mathrm{d}h / \sqrt{h} = -0.08 \mathrm{d}t$ from $h(0) = 4.00\ \text{m}$ gives $2\sqrt{h} - 4.0 = -0.08 t$, or $h_{\text{exact}}(t) = (2.0 - 0.04 t)^2$, so at $t = 10\ \text{s}$ the true depth is $(1.60)^2 = 2.5600\ \text{m}$ and at $t = 20\ \text{s}$ it is $(1.20)^2 = 1.4400\ \text{m}$. Stepping forward with $\Delta t = 5.0\ \text{s}$ by hand:
#
# 1. **Step 1** ( $t = 0 \to 5\ \text{s}$  ): Initial draining rate is $f(0, 4.00) = -0.08\sqrt{4.00} = -0.1600\ \text{m/s}$, giving
#    $$h_1 = 4.00 + 5.0(-0.1600) = 3.200000\ \text{m} \quad (\text{exact } 1.80^2 = 3.2400\ \text{m}).$$
# 2. **Step 2** ( $t = 5 \to 10\ \text{s}$  ): Rate slows to $f(5, 3.20) = -0.08\sqrt{3.20} = -0.143108\ \text{m/s}$, giving
#    $$h_2 = 3.20 + 5.0(-0.143108) = 2.484458\ \text{m} \quad (\text{exact } 2.5600\ \text{m}).$$
#
# Because $h(t)$ bends upward ( $\mathrm{d}^2 h / \mathrm{d}t^2 > 0$ as outflow slows), Forward Euler's straight tangent step systematically **undershoots** the true level.

# %%
import math

from nm101 import calculus, odes

torr_f = lambda t, h: -0.08 * math.sqrt(max(h, 0.0))
h_ex_20 = (2.0 - 0.04 * 20.0) ** 2  # 1.44 m

eu_4 = odes.euler_solve(torr_f, 0.0, 20.0, 4.0, n_steps=4)
print("dt = 5 s first three values (m):", np.round(eu_4["y"][:3], 6))
assert abs(eu_4["y"][1] - 3.20) < 1e-14
assert abs(eu_4["y"][2] - (3.20 - 0.4 * math.sqrt(3.20))) < 1e-14

ns_torr = (4, 8, 16, 32)
errs_t = [abs(odes.euler_solve(torr_f, 0.0, 20.0, 4.0, n)["y"][-1] - h_ex_20) for n in ns_torr]
t_rows = []
for idx, n in enumerate(ns_torr):
    p_str = "-" if idx == 0 else f"{calculus.observed_order(errs_t[idx - 1], errs_t[idx]):.3f}"
    t_rows.append([n, f"{20.0 / n:.3f}", f"{errs_t[idx]:.4e}", p_str])
print_table(t_rows, ["Steps N", "dt (s)", "|h_N - 1.44| (m)", "Observed Order p"])
assert 1.95 < (errs_t[-2] / errs_t[-1]) < 2.05

# %% [markdown]
# ### What the Numbers Mean in Practice
# Every time we double $N$ (halving $\Delta t$ ), the final depth error cuts almost cleanly in half (`0.1307 -> 0.0633 -> 0.0311 -> 0.0154 m`, $p \to 1.01$ ), confirming first-order $\mathcal{O}(\Delta t)$ global accuracy.
#
# ---
#
# ## Exercise 11.2 [Diagnose]: Oversized Euler Time Steps Crossing $k\Delta t = 1$ and $k\Delta t = 2$
#
# ### Goal and Amplification-Factor Diagnosis
# On Newton's cooling law $\mathrm{d}T / \mathrm{d}t = -k(T - T_{\infty})$ with $k = 0.045\ \text{min}^{-1}$, $T(0) = 92\ ^\circ\text{C}$, and $T_{\infty} = 22\ ^\circ\text{C}$, writing the excess temperature $\theta_n = T_n - T_{\infty}$ turns one Euler step into a simple geometric progression:
#
# $$\theta_{n+1} = \theta_n + \Delta t(-k \theta_n) = (1 - k\Delta t) \theta_n \implies \theta_n = (1 - k\Delta t)^n \theta_0.$$
#
# This one multiplier $G = 1 - k\Delta t$ explains all three regimes immediately:
# - $0 < k\Delta t < 1$ ( $\Delta t < 22.2\ \text{min}$ ): $0 < G < 1$, smooth monotone cooling toward $22\ ^\circ\text{C}$.
# - $1 < k\Delta t < 2$ ( $\Delta t = 31.25\ \text{min} \implies k\Delta t = 1.406$ ): $-1 < G < 0$, so hot water unphysically overshoots **below room temperature** on Step 1 ( $-6.4\ ^\circ\text{C}$ ) and bounces above and below $22\ ^\circ\text{C}$ as it damps.
# - $k\Delta t > 2$ ( $\Delta t = 50.0\ \text{min} \implies k\Delta t = 2.25$ ): $\lvert G\rvert = 1.25 > 1$, so the alternating swings **grow** by 25% on every step without bound.

# %%
cool_f = lambda t, T: -0.045 * (T - 22.0)

osc_damped = odes.euler_solve(cool_f, 0.0, 250.0, 92.0, n_steps=8)   # dt = 31.25 min -> k*dt = 1.406
osc_blowup = odes.euler_solve(cool_f, 0.0, 250.0, 92.0, n_steps=5)   # dt = 50.0 min  -> k*dt = 2.25

print("dt = 31.25 min (1 < k*dt < 2):", np.round(osc_damped["y"], 2))
print("dt = 50.00 min (k*dt > 2)    :", np.round(osc_blowup["y"], 2))

assert np.min(osc_damped["y"]) < 22.0  # Unphysically drops below room temperature 22 degC
assert abs(osc_blowup["y"][-1] - 22.0) > abs(osc_blowup["y"][0] - 22.0)  # Amplitude grows every step

# %% [markdown]
# ### What the Numbers Mean in Practice
# Whenever an explicit ODE simulation suddenly shows sawtooth sign flips from one step to the next, your time step $\Delta t$ has crossed the fastest decay timescale $1 / k$ of the physics.
#
# ---
#
# ## Exercise 11.3 [Extend]: Second-Order Heun Predictor-Corrector (`RK2`) Loop
#
# ### Goal and Trapezoidal Slope-Averaging Idea
# Why did Forward Euler undershoot on cooling and draining curves? Because it used the steep **left-endpoint** slope across the whole interval $[t_n, t_{n+1}]$. **Heun's method** (`nm101.odes.heun_solve`, also called improved Euler or `RK2`) fixes that bias in two lines:
#
# 1. **Predict** a tentative end value using Euler: $\tilde{y} _{n+1} = y_n + \Delta t f(t_n, y_n)$.
# 2. **Correct** using the average of the start and predicted end slopes: $y_{n+1} = y_n + \frac{\Delta t}{2}\bigl[f(t_n, y_n) + f(t_{n+1}, \tilde{y} _{n+1})\bigr]$.
#
# Just as trapezoid integration beats left-rectangle sums by an extra power of $h$, averaging the two endpoint slopes upgrades global ODE accuracy from $\mathcal{O}(\Delta t)$ to $\mathcal{O}(\Delta t^2)$ ( $4\times$ error drop per halving), forming the direct conceptual bridge to Lesson 12's four-slope `RK4`.

# %%
t_ex_50 = 22.0 + 70.0 * math.exp(-0.045 * 50.0)
heun_errs = [abs(odes.heun_solve(cool_f, 0.0, 50.0, 92.0, n)["y"][-1] - t_ex_50) for n in (20, 40, 80)]
print(
    "Heun RK2 errors (N=20,40,80):",
    [f"{e:.4e}" for e in heun_errs],
    "| ratios:",
    [float(round(heun_errs[0] / heun_errs[1], 2)), float(round(heun_errs[1] / heun_errs[2], 2))],
    f"| p = {calculus.observed_order(heun_errs[1], heun_errs[2]):.2f}",
)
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
rk2_errs = [abs(odes.heun_solve(cool_f, 0.0, 50.0, 92.0, n)["y"][-1] - t_ex_50) for n in ns_cmp]
axes[1].loglog(dts_cmp, eu_errs, "o--", color=COLORS["crimson"], lw=1.5, label="Forward Euler $\\mathcal{O}(\\Delta t)$")
axes[1].loglog(dts_cmp, rk2_errs, "s-", color=COLORS["teal"], lw=1.7, label="Heun predictor-corrector $\\mathcal{O}(\\Delta t^2)$")
slope_triangle(axes[1], 1.1, 3.0e-3, 2.0, width_decades=0.45, label="slope $2$", above=False)
axes[1].set_xticks(dts_cmp)
axes[1].set_xticklabels([f"{d:g}" for d in dts_cmp])
axes[1].xaxis.minorticks_off()
axes[1].set_xlabel("Step size $\\Delta t$ (min)")
axes[1].set_ylabel("Error at $t = 50$ min ($^\\circ\\mathrm{C}$)")
axes[1].legend(loc="upper left", fontsize=7.6)
panel_label(axes[1], "(b)", "Averaging start & end slopes doubles order")

show_figure(fig, "solution_11")

# %% [markdown]
# **Figure S11.1.** (a) Breakdown of Forward Euler when $k\Delta t > 1$ (nonphysical sub-ambient ringing) and $k\Delta t > 2$ (growing instability). (b) Upgrading Forward Euler to Heun's two-slope predictor-corrector boosts convergence from $\mathcal{O}(\Delta t)$ to $\mathcal{O}(\Delta t^2)$.
#
# ### How to Read Figure S11.1
# - **Panel (a):** At $k\Delta t = 2.25$ (red squares), hot coffee at $92\ ^\circ\text{C}$ swings to $-65\ ^\circ\text{C}$ on Step 1 and $+131\ ^\circ\text{C}$ on Step 2 because the tangent step overshoots equilibrium by more than double the initial distance.
# - **Panel (b):** At $N = 80$ ( $\Delta t = 0.625\ \text{min}$ ), Heun's method achieves `2.24e-03 degC` error — **more than 100 times** smaller than Forward Euler (`2.34e-01 degC`) at only $2\times$ the slope evaluations per step.
# - **Key Takeaway:** Sampling slopes inside/across the step rather than only at the left corner is the core idea behind the entire Runge-Kutta family.
