# %% [markdown]
# # Worked Solutions — Lesson 08: Finite-Difference Derivatives
#
# Complete step-by-step solutions to Exercises 8.1–8.3.
#
# ## Exercise 8.1 [Verify]: Forward $\mathcal{O}(h)$ vs. Central $\mathcal{O}(h^2)$ Ratios on $\sin(x)$ at $x = \pi / 3$

# %%
import math

from nm101 import calculus

x0 = math.pi / 3.0
df_ex = 0.5
d2f_ex = -0.5 * math.sqrt(3.0)

ef_1 = abs(calculus.forward_diff(math.sin, x0, 0.10) - df_ex)
ef_2 = abs(calculus.forward_diff(math.sin, x0, 0.05) - df_ex)
ec_1 = abs(calculus.central_diff(math.sin, x0, 0.10) - df_ex)
ec_2 = abs(calculus.central_diff(math.sin, x0, 0.05) - df_ex)
es_1 = abs(calculus.second_diff(math.sin, x0, 0.10) - d2f_ex)
es_2 = abs(calculus.second_diff(math.sin, x0, 0.05) - d2f_ex)

print(f"Forward 1st diff : err(0.10) = {ef_1:.3e}, err(0.05) = {ef_2:.3e} -> ratio = {ef_1 / ef_2:.3f}x (~2x)")
print(f"Central 1st diff : err(0.10) = {ec_1:.3e}, err(0.05) = {ec_2:.3e} -> ratio = {ec_1 / ec_2:.3f}x (~4x)")
print(f"Central 2nd diff : err(0.10) = {es_1:.3e}, err(0.05) = {es_2:.3e} -> ratio = {es_1 / es_2:.3f}x (~4x)")

assert 1.95 < (ef_1 / ef_2) < 2.06
assert 3.95 < (ec_1 / ec_2) < 4.05
assert 3.95 < (es_1 / es_2) < 4.05

# %% [markdown]
# ## Exercise 8.2 [Diagnose]: Sensor Noise Amplification $1 / \Delta x$ When Differentiating Raw Data

# %%
dxs = [0.1, 0.01, 0.001]
noise_errs = []
noise_rows = []

for dx in dxs:
    xs = np.arange(0.0, 1.0 + 0.5 * dx, dx)
    t_clean = 400.0 - 150.0 * xs
    jitter = np.array([0.02 if (i % 2 == 0) else -0.02 for i in range(len(xs))])
    d_est = calculus.discrete_derivative(xs, t_clean + jitter)
    max_err = float(np.max(np.abs(d_est - (-150.0))))
    noise_errs.append(max_err)
    noise_rows.append([f"{dx:.3f}", f"{max_err:.2f}"])

print_table(noise_rows, ["Grid spacing dx (m)", "Max |dT/dx - (-150)| (K/m)"])
# Note: at interior nodes (y_{i+1} - y_{i-1})/(2 dx) has identical parity (-1)^{i+1} == (-1)^{i-1},
# while boundary one-sided difference (y_1 - y_0)/dx sees (+0.02 - (-0.02))/dx = 0.04 / dx.
assert noise_errs[-1] >= 39.9

# %% [markdown]
# ## Exercise 8.3 [Extend]: Second-Derivative Round-Off Floor Near $h_{\text{opt}} \sim \varepsilon_{\text{mach}}^{1/4} \approx 10^{-4}$

# %%
hs = [10.0 ** (-k) for k in range(1, 9)]
e2_list = [abs(calculus.second_diff(math.exp, 1.0, h) - math.e) for h in hs]
best_k = int(np.argmin(e2_list))
print_table([[f"{h:.0e}", f"{err:.3e}"] for h, err in zip(hs, e2_list)], ["h", "|D^2(exp)(1) - e|"])
print(f"Minimum 2nd-derivative error at h = {hs[best_k]:.0e}: {e2_list[best_k]:.3e}")

assert hs[best_k] in (1e-4, 1e-5)
assert e2_list[-1] > 1e-2  # At h = 1e-8, dividing by h^2 = 1e-16 blows up rounding error

fig, axes = figure(1, 2)
axes[0].loglog(dxs, noise_errs, "o-", color=COLORS["crimson"], lw=1.7)
axes[0].invert_xaxis()
axes[0].set_xlabel("Sensor spacing $\\Delta x$ (m)")
axes[0].set_ylabel("Max derivative error (K/m)")
panel_label(axes[0], "(a)", "Sensor jitter magnified as $0.04 / \\Delta x$")

axes[1].loglog(hs, e2_list, "s-", color=COLORS["cobalt"], lw=1.7)
axes[1].axvline(hs[best_k], color=COLORS["teal"], ls=":", lw=1.2, label=f"Optimum $h \\approx {hs[best_k]:.0e}$")
axes[1].set_xlabel("Step size $h$")
axes[1].set_ylabel("Second-derivative error $|D^2(e^x)|_{x=1} - e|$")
axes[1].legend(loc="upper left")
panel_label(axes[1], "(b)", "Second-derivative $\\varepsilon_{\\mathrm{mach}} / h^2$ V-curve")

show_figure(fig, "solution_08")

# %% [markdown]
# **Figure S8.1.** (a) Inverse-spacing noise amplification when differentiating discrete sensor readings
# carrying $\pm 0.02\ \text{K}$ jitter. (b) Second-derivative V-curve bottoming out near
# $h_{\text{opt}} \approx 10^{-4}$ before climbing rapidly as $\varepsilon_{\text{mach}} / h^2$.
