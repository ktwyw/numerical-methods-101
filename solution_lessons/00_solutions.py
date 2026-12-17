# %% [markdown]
# # Worked Solutions — Lesson 00: Floating-Point Numbers and Rounding Error
#
# **Companion Lesson:** [Lesson 00 — Floating-Point Numbers and Rounding Error](../notebooks/00_floating_point_and_rounding_error.ipynb) | **Exercises Covered:** 0.1 [Verify], 0.2 [Diagnose], 0.3 [Extend]
#
# Use these worked solutions to check your own loop output and pocket-calculator arithmetic after attempting the exercises in Lesson 00. Pay special attention to where accuracy is lost: individual additions and multiplications are accurate to roughly 16 decimal digits, whereas subtracting two nearly equal numbers discards their shared leading digits in a single step.
#
# ---
#
# ## Exercise 0.1 [Verify]: Adding `0.1` One Thousand Times
#
# ### Goal and Physical Idea
# In base 10, the fraction $1/10 = 0.1$ terminates after one digit. In binary (`float64`), however,
#
# $$\frac{1}{10} = (0.0001100110011\ldots)_2$$
#
# repeats forever and must be rounded at bit 53 to the nearest representable binary float, which is slightly larger than $0.1$ by about $5.55 \times 10^{-18}$. When a sensor acquisition loop increments a time stamp via `t = t + dt` thousands of times instead of computing `t = k * dt`, those tiny binary rounding remainders accumulate systematically.
#
# ### Step-by-Step Setup
# 1. Start from `total_loop = 0.0` and add `0.1` inside a 1,000-step `for` loop, recording the running absolute discrepancy $\lvert S_k - 0.1 k\rvert$ after every step $k$.
# 2. Compare the final plain-loop sum against Python's built-in `sum([0.1] * 1000)` and `math.fsum([0.1] * 1000)`, which tracks exact low-order rounding remainders in a separate compensation list.
# 3. Verify that `math.fsum` recovers exact `100.0`, while the plain accumulator drifts by roughly $1.4 \times 10^{-12}$.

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

print(
    f"Plain loop total : {total_loop:.16f} | abs err = {errors.absolute_error(total_loop, 100.0):.3e}"
    f" | rel err = {errors.relative_error(total_loop, 100.0):.3e}"
)
print(f"Python sum()     : {sum_builtin:.16f} | abs err = {errors.absolute_error(sum_builtin, 100.0):.3e}")
print(f"math.fsum()      : {sum_fsum:.16f} | abs err = {errors.absolute_error(sum_fsum, 100.0):.3e}")

assert sum_fsum == 100.0
assert errors.absolute_error(total_loop, 100.0) > 1e-13

# %% [markdown]
# ### What the Numbers Mean in Practice
# After 1,000 additions, `total_loop` lands at `99.9999999999985931`, an absolute drift of $1.41 \times 10^{-12}$ (about $6{,}300 \varepsilon_{\text{mach}}$ ). Notice in modern Python (`3.12+`) that built-in `sum()` uses pairwise/compensated accumulation on floats, whereas a hand-written `total += dt` loop does not. In engineering time-stepping codes, always compute grid times directly as `t_k = t0 + k * dt` rather than repeatedly adding `dt` to a running variable.
#
# ---
#
# ## Exercise 0.2 [Diagnose]: Pipe-Bend Sagitta $R(1 - \cos\theta)$ at Tiny Angles
#
# ### Goal and Algebraic Diagnosis
# When a long pipeline of radius of curvature $R = 10\ \text{m}$ bends through a small angle $\theta$, the mid-arc deflection (sagitta) is $s(\theta) = R(1 - \cos\theta)$. Using the Taylor expansion $\cos\theta = 1 - \theta^2 / 2 + \theta^4 / 24 - \cdots$:
#
# - At $\theta = 10^{-8}\ \text{rad}$, the deviation from unity is $\theta^2 / 2 = 0.5 \times 10^{-16}$.
# - Because the spacing between `1.0` and the next smaller 64-bit float is $\varepsilon_{\text{mach}} / 2 = 2^{-53} \approx 1.11 \times 10^{-16}$, the perturbation $0.5 \times 10^{-16}$ is less than half a unit in the last place, so `math.cos(1e-8)` rounds to **exact** `1.0`.
# - Subtracting `1.0 - 1.0` then wipes out 100% of the physical deflection, returning `0.0`.
#
# Applying the half-angle trigonometric identity
#
# $$s(\theta) = R(1 - \cos\theta) = 2 R \sin^2\left(\frac{\theta}{2}\right)$$
#
# replaces the catastrophic subtraction near `1.0` with the square of $\sin(\theta / 2) \approx \theta / 2$, which retains all 53 mantissa bits down to underflow.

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
# ### What the Numbers Mean in Practice
# Look across the `Naive Rel Err` column: every time $\theta$ shrinks by $10^2$, $\cos\theta$ gains four more leading nines (`0.9999...`), so `1 - cos(theta)` loses **four decimal digits** of relative accuracy ( $10^{-11} \to 10^{-7} \to 10^{-3} \to 1.0$ ). Meanwhile, `2 * R * sin(theta / 2)**2` keeps a relative error below $10^{-16}$ at every single angle.
#
# ---
#
# ## Exercise 0.3 [Extend]: 4-Digit Pocket-Calculator Simulation of $\sqrt{501} - \sqrt{500}$
#
# ### Goal and By-Hand 4-Digit Trace
# Simulating a 4-significant-digit calculator with `nm101.errors.round_sig(..., 4)` lets us watch subtractive cancellation happen digit by digit in plain sight:
#
# - **Direct subtraction:** $\sqrt{501} = 22.383029\ldots \to 22.38$, and $\sqrt{500} = 22.360679\ldots \to 22.36$. Subtracting the two rounded numbers leaves $22.38 - 22.36 = 0.02000$: the leading `22.3` cancelled, leaving **only one** reliable significant digit (`2`).
# - **Rationalized conjugate form:** Multiply top and bottom by $\sqrt{501} + \sqrt{500}$:
#
# $$\sqrt{501} - \sqrt{500} = \frac{(501) - (500)}{\sqrt{501} + \sqrt{500}} = \frac{1}{\sqrt{501} + \sqrt{500}}.$$
#
# Now we **add** two positive numbers of the same magnitude: $22.38 + 22.36 = 44.74$, and divide $1 / 44.74 = 0.02235136\ldots \to 0.02235$, preserving all 4 significant digits.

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
# **Figure S0.1.** (a) Accumulated absolute rounding drift during 1,000 repeated additions of `0.1` in `float64`. (b) Relative error of the pipe-bend sagitta formula as $\theta \to 10^{-8}\ \text{rad}$, comparing naive subtraction $R(1 - \cos\theta)$ against the cancellation-free identity $2 R \sin^2(\theta / 2)$.
#
# ### How to Read Figure S0.1
# - **Panel (a):** Notice the piecewise-linear ramps in the running drift: whenever `total_loop` crosses a power of two (`16`, `32`, `64`), the binary exponent increments and the ULP spacing doubles, changing the slope of the per-step rounding remainder.
# - **Panel (b):** Reading from left ( $\theta = 10^{-1}\ \text{rad}$ ) to right ( $\theta = 10^{-8}\ \text{rad}$ ), the red naive curve climbs with slope $+2$ on inverted log-log axes (since error grows like $\varepsilon_{\text{mach}} / \theta^2$ ), whereas the teal half-angle formula stays flat at machine precision.
# - **Key Takeaway:** Direct 4-digit subtraction gave a **10.5% error**, whereas rationalizing the numerator reduced the 4-digit error to **0.0022%** without needing extra bits of precision.
