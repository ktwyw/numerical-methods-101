# %% [markdown]
# # Worked Solutions — Lesson 00: Floating-Point Numbers and Rounding Error
#
# Complete step-by-step solutions to Exercises 0.1–0.3.
#
# ## Exercise 0.1 [Verify]: Adding `0.1` One Thousand Times

# %%
import math

from nm101 import errors

total_loop = 0.0
running_errs = []
for k in range(1, 1001):
    total_loop = total_loop + 0.1
    running_errs.append(errors.absolute_error(total_loop, 0.1 * k))

sum_builtin = sum([0.1] * 1000)
sum_fsum = math.fsum([0.1] * 1000)

print(f"Plain loop total : {total_loop:.16f} | abs err = {errors.absolute_error(total_loop, 100.0):.3e} | rel err = {errors.relative_error(total_loop, 100.0):.3e}")
print(f"Python sum()     : {sum_builtin:.16f} | abs err = {errors.absolute_error(sum_builtin, 100.0):.3e}")
print(f"math.fsum()      : {sum_fsum:.16f} | abs err = {errors.absolute_error(sum_fsum, 100.0):.3e}")

assert sum_fsum == 100.0
assert errors.absolute_error(total_loop, 100.0) > 1e-13

# %% [markdown]
# ## Exercise 0.2 [Diagnose]: Pipe-Bend Sagitta $R(1 - \cos\theta)$ at Tiny Angles
#
# For $\theta = 10^{-8}\ \text{rad}$, $\cos\theta \approx 1 - \frac{1}{2}10^{-16} = 1 - 5 \times 10^{-17}$.
# Because $5 \times 10^{-17} < \frac{1}{2}\varepsilon_{\text{mach}} \approx 1.11 \times 10^{-16}$,
# `math.cos(1e-8)` rounds to **exact** `1.0`, so `1.0 - math.cos(1e-8)` returns `0.0`. Using the
# half-angle rewrite $2 R \sin^2(\theta / 2)$ avoids subtracting from `1.0` completely.

# %%
R_bend = 10.0
angles = [1e-1, 1e-3, 1e-5, 1e-7, 1e-8]
sag_rows = []
naive_sag_errs = []
safe_sag_errs = []

for th in angles:
    # 5-term Taylor reference R * (th^2 / 2 - th^4 / 24 + th^6 / 720 - th^8 / 40320 + th^10 / 3628800)
    s_ref = R_bend * (0.5 * th**2 - (th**4) / 24.0 + (th**6) / 720.0 - (th**8) / 40320.0 + (th**10) / 3628800.0)
    s_naive = R_bend * (1.0 - math.cos(th))
    s_safe = 2.0 * R_bend * (math.sin(0.5 * th) ** 2)
    e_n = errors.relative_error(s_naive, s_ref)
    e_s = errors.relative_error(s_safe, s_ref)
    naive_sag_errs.append(max(e_n, 1e-17))
    safe_sag_errs.append(max(e_s, 1e-17))
    sag_rows.append([f"{th:.0e}", f"{s_naive:.6e}", f"{s_safe:.6e}", f"{e_n:.2e}", f"{e_s:.2e}"])

print_table(sag_rows, ["theta (rad)", "Naive R(1-cos)", "Safe 2R sin^2", "Naive Rel Err", "Safe Rel Err"])
assert R_bend * (1.0 - math.cos(1e-8)) == 0.0
assert max(safe_sag_errs) < 1e-15

# %% [markdown]
# ## Exercise 0.3 [Extend]: 4-Digit Pocket-Calculator Simulation of $\sqrt{501} - \sqrt{500}$

# %%
x_val = 500.0
exact_64 = math.sqrt(x_val + 1.0) - math.sqrt(x_val)

# 4-digit rounded direct subtraction
r_501 = errors.round_sig(math.sqrt(501.0), 4)  # 22.38
r_500 = errors.round_sig(math.sqrt(500.0), 4)  # 22.36
direct_4d = errors.round_sig(r_501 - r_500, 4)

# 4-digit rounded rationalized quotient 1 / (sqrt(501) + sqrt(500))
denom_4d = errors.round_sig(r_501 + r_500, 4)  # 44.74
rational_4d = errors.round_sig(1.0 / denom_4d, 4)

p_err_direct = errors.percent_error(direct_4d, exact_64)
p_err_rational = errors.percent_error(rational_4d, exact_64)
print(f"Exact 64-bit value     = {exact_64:.8f}")
print(f"4-digit direct diff    = {direct_4d:.6f}  (percent error = {p_err_direct:.3f}%)")
print(f"4-digit rationalized   = {rational_4d:.6f}  (percent error = {p_err_rational:.4f}%)")

assert p_err_direct > 10.0 * p_err_rational
assert p_err_rational < 0.05

fig, axes = figure(1, 2)
axes[0].plot(range(1, 1001), np.array(running_errs) * 1e14, color=COLORS["cobalt"], lw=1.4)
axes[0].set_xlabel("Additions of 0.1")
axes[0].set_ylabel("Accumulated error ($\\times 10^{-14}$)")
panel_label(axes[0], "(a)", "Drift while summing 0.1 one thousand times")

axes[1].loglog(angles, naive_sag_errs, "o-", color=COLORS["crimson"], lw=1.6, label="Naive $R(1 - \\cos\\theta)$")
axes[1].loglog(angles, safe_sag_errs, "s-", color=COLORS["teal"], lw=1.6, label="Safe $2R\\sin^2(\\theta/2)$")
axes[1].invert_xaxis()
axes[1].set_xlabel("Bend angle $\\theta$ (rad)")
axes[1].set_ylabel("Relative sagitta error")
axes[1].legend(loc="upper left")
panel_label(axes[1], "(b)", "Half-angle rewrite eliminates cancellation")

show_figure(fig, "solution_00")

# %% [markdown]
# **Figure S0.1.** (a) Accumulated absolute rounding drift during 1,000 repeated additions of `0.1` in
# `float64`. (b) Relative error of the pipe-bend sagitta formula as $\theta \to 10^{-8}\ \text{rad}$,
# comparing naive subtraction $R(1 - \cos\theta)$ against the cancellation-free identity
# $2 R \sin^2(\theta / 2)$.
