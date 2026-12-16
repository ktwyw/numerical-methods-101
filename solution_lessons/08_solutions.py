# %% [markdown]
# # Worked Solutions — Lesson 08: Finite-Difference Derivatives
#
# **Companion Lesson:** [Lesson 08 — Finite-Difference Derivatives](../notebooks/08_finite_difference_derivatives.ipynb) | **Exercises Covered:** 8.1 [Verify], 8.2 [Diagnose], 8.3 [Extend]
#
# These worked solutions verify how centering cancels first-order Taylor truncation terms from $\mathcal{O}(h)$ to $\mathcal{O}(h^2)$, diagnose why differentiating raw noisy sensor logs magnifies measurement jitter inversely with grid spacing ( $1 / \Delta x$ ), and locate the $\varepsilon_{\text{mach}}^{1/4} \approx 10^{-4}$ step-size floor of the second-derivative stencil.
#
# ---
#
# ## Exercise 8.1 [Verify]: Forward $\mathcal{O}(h)$ vs. Central $\mathcal{O}(h^2)$ Ratios on $\sin(x)$ at $x = \pi / 3$
#
# ### Goal and Taylor-Series Prediction
# At $x_0 = \pi / 3$, the exact derivatives of $f(x) = \sin(x)$ are $f'(x_0) = \cos(\pi / 3) = 0.5000$ and $f''(x_0) = -\sin(\pi / 3) = -\sqrt{3}/2 \approx -0.866025$. From Taylor expansions around $x_0$:
#
# - **Forward first difference:** $\frac{f(x_0 + h) - f(x_0)}{h} - f'(x_0) = \frac{h}{2} f''(x_0) + \mathcal{O}(h^2)$. Halving $h$ from $0.10$ to $0.05$ cuts the error by $2^1 = 2\times$ ( $p \approx 1$ ).
# - **Central first difference:** $\frac{f(x_0 + h) - f(x_0 - h)}{2 h} - f'(x_0) = \frac{h^2}{6} f'''(x_0) + \mathcal{O}(h^4)$, because the $+h^2 f''/2$ and $-h^2 f''/2$ terms subtract out cleanly. Halving $h$ cuts the error by $2^2 = 4\times$ ( $p \approx 2$ ).
# - **Central second difference:** $\frac{f(x_0 + h) - 2 f(x_0) + f(x_0 - h)}{h^2} - f''(x_0) = \frac{h^2}{12} f^{(4)}(x_0) + \mathcal{O}(h^4)$, because odd $h^3 f'''/6$ terms cancel. Halving $h$ also cuts the error by $2^2 = 4\times$ ( $p \approx 2$ ).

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

diff_rows = [
    ["Forward 1st diff", f"{ef_1:.3e}", f"{ef_2:.3e}", f"{ef_1 / ef_2:.3f}x", f"{calculus.observed_order(ef_1, ef_2):.2f}"],
    ["Central 1st diff", f"{ec_1:.3e}", f"{ec_2:.3e}", f"{ec_1 / ec_2:.3f}x", f"{calculus.observed_order(ec_1, ec_2):.2f}"],
    ["Central 2nd diff", f"{es_1:.3e}", f"{es_2:.3e}", f"{es_1 / es_2:.3f}x", f"{calculus.observed_order(es_1, es_2):.2f}"],
]
print_table(diff_rows, ["Stencil", "Error (h=0.10)", "Error (h=0.05)", "Halving Ratio", "Observed Order p"])

assert 1.95 < (ef_1 / ef_2) < 2.06
assert 3.95 < (ec_1 / ec_2) < 4.05
assert 3.95 < (es_1 / es_2) < 4.05

# %% [markdown]
# ### What the Numbers Mean in Practice
# At $h = 0.05$, the central first difference (`2.083e-04`) is more than **100 times** more accurate than the forward first difference (`2.185e-02`) while still using only two function evaluations.
#
# ---
#
# ## Exercise 8.2 [Diagnose]: Sensor Noise Amplification $1 / \Delta x$ When Differentiating Raw Data
#
# ### Goal and Physical Diagnosis
# Suppose thermocouples spaced along a composite wall record the linear temperature profile $T(x) = 400 - 150 x\ (\text{K})$ (true gradient $\mathrm{d}T/\mathrm{d}x = -150\ \text{K/m}$ ) contaminated by tiny $\pm\delta = \pm 0.02\ \text{K}$ alternating A/D quantization jitter (`+0.02, -0.02, +0.02, ...`).
#
# Look at what happens at the wall boundary $x_0 = 0$, where `discrete_derivative` must use the one-sided difference $(T_1 - T_0) / \Delta x$:
#
# $$\frac{(T_{\text{clean},1} - \delta) - (T_{\text{clean},0} + \delta)}{\Delta x} = -150 - \frac{2\delta}{\Delta x} = -150 - \frac{0.04}{\Delta x}.$$
#
# Even though $\pm 0.02\ \text{K}$ is barely noticeable on a temperature plot, dividing by $\Delta x = 0.001\ \text{m}$ magnifies that tiny jitter into a $40.0\ \text{K/m}$ heat-flux error (nearly 27% of the true gradient).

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
    noise_rows.append([f"{dx:.3f}", f"{max_err:.2f}", f"{100.0 * max_err / 150.0:.2f}%"])

print_table(noise_rows, ["Grid spacing dx (m)", "Max |dT/dx - (-150)| (K/m)", "Percent Gradient Error"])
assert noise_errs[-1] >= 39.9

# %% [markdown]
# ### What the Numbers Mean in Practice
# Putting noisy sensors closer together **worsens** raw finite-difference derivatives as $\delta / \Delta x$. In experimental engineering work, always fit a smooth low-degree least-squares model (Lesson 06) or smoothing filter across several neighboring sensors and differentiate the fitted curve analytically.
#
# ---
#
# ## Exercise 8.3 [Extend]: Second-Derivative Round-Off Floor Near $h_{\text{opt}} \sim \varepsilon_{\text{mach}}^{1/4} \approx 10^{-4}$
#
# ### Goal and Step-Size Scaling Derivation
# Why is numerical second differentiation much more sensitive to tiny $h$ than first differentiation? In `second_diff`, we divide a cancellation-prone difference near $f(x)$ by $h^2$ instead of $h$:
#
# $$E_{\text{total}}(h) \approx \underbrace{\frac{h^2}{12}\lvert f^{(4)}(x)\rvert}_{\text{truncation}} + \underbrace{\frac{4 \varepsilon_{\text{mach}}\lvert f(x)\rvert}{h^2}}_{\text{round-off}}.$$
#
# Balancing $h^2 \sim \varepsilon_{\text{mach}} / h^2$ gives $h^4 \sim \varepsilon_{\text{mach}} \implies h_{\text{opt}} \sim \varepsilon_{\text{mach}}^{1/4} \approx (2.2 \times 10^{-16})^{1/4} \approx 1.2 \times 10^{-4}$, with best achievable accuracy $\mathcal{O}(\varepsilon_{\text{mach}}^{1/2}) \approx 10^{-8}$ (compared with $h_{\text{opt}} \sim \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}$ and error $\sim 10^{-11}$ for the first central difference).

# %%
hs = [10.0 ** (-k) for k in range(1, 9)]
e2_list = [abs(calculus.second_diff(math.exp, 1.0, h) - math.e) for h in hs]
best_k = int(np.argmin(e2_list))
print_table([[f"{h:.0e}", f"{err:.3e}"] for h, err in zip(hs, e2_list)], ["Step h", "|D^2(exp)(1) - e|"])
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
# **Figure S8.1.** (a) Inverse-spacing noise amplification when differentiating discrete sensor readings carrying $\pm 0.02\ \text{K}$ jitter. (b) Second-derivative V-curve bottoming out near $h_{\text{opt}} \approx 10^{-4}$ before climbing rapidly as $\varepsilon_{\text{mach}} / h^2$.
#
# ### How to Read Figure S8.1
# - **Panel (a):** Every $10\times$ reduction in $\Delta x$ multiplies the heat-flux error by $10\times$, rising along an exact $+1$ slope on inverted log-log axes ( $0.40 \to 4.00 \to 40.00\ \text{K/m}$ ).
# - **Panel (b):** Notice the symmetric $\pm 2$ log-log slopes on either side of $h = 10^{-4}$: for $h > 10^{-4}$ truncation error scales like $h^{+2}$, while for $h < 10^{-4}$ round-off amplification scales like $h^{-2}$, reaching 100% error by $h = 10^{-8}$ ( $h^2 = 10^{-16} \approx \varepsilon_{\text{mach}}$ ).
# - **Key Takeaway:** Never pick `h = 1e-8` for a second derivative in `float64`; `h = 1e-4` hits the sweet spot near $10^{-8}$ accuracy.
