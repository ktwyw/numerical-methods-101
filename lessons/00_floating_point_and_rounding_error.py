# %% [markdown]
# # Lesson 00: Floating-Point Numbers and Rounding Error
#
# **Part I — Numbers, Errors & Root-Finding** | **Prerequisites:** First-year Python (`for`/`while`), high-school algebra & calculus | **Study Time:** ~45 min | **Worked Solutions:** [00_solutions.ipynb](../solutions/00_solutions.ipynb)
#
# ## 1. Learning Objectives and Engineering Problem
#
# **Engineering Problem:** Why does a Python calculation of `0.1 + 0.2 - 0.3` print `5.55e-17`
# instead of `0.0`, and why can the familiar quadratic formula
# $x = (-b + \sqrt{b^2 - 4ac}) / (2a)$ lose almost all accurate digits when sizing the wall
# thickness $x$ of a thin pressurized pipe of inner radius $R \gg x$?
#
# Before solving equations or differential equations on a computer, every second-year engineer
# needs one foundational habit: knowing how many decimal digits a computer actually stores, and
# recognizing the single algebraic operation — **subtracting two nearly equal numbers** — that
# quietly erases those digits.
#
# By the end of this lesson you will be able to:
# 1. Measure **machine epsilon** $\varepsilon_{\text{mach}}$ with a five-line `while` loop and
#    explain why standard 64-bit `float` values carry about $16$ significant decimal digits.
# 2. Compute **absolute error**, **relative error**, and **percent error**, and distinguish
#    **rounding error** from **Taylor truncation error**.
# 3. Rewrite a cancellation-prone quadratic equation using Vieta's product rule $x_1 x_2 = c / a$
#    so all $16$ digits are preserved.
#
# ## 2. Physical Principles and Geometric Picture
#
# Thin-walled pressure-vessel mechanics equates the internal pressure force on a pipe of inner
# radius $R$ to the hoop stress $\sigma$ carried by cross-sectional area $\pi(R + x)^2 - \pi R^2$:
#
# $$
# \pi (2 R x + x^2) \sigma = \pi R^2 p \quad \Longrightarrow \quad x^2 + 2 R x - \frac{p}{\sigma} R^2 = 0. \tag{0.1}
# $$
#
# Equation (0.1) is a standard quadratic $a x^2 + b x + c = 0$ with $a = 1$, $b = 2 R > 0$, and
# $c = -(p / \sigma) R^2$. When the operating pressure $p$ is tiny compared with the allowable
# steel stress $\sigma$, the ratio $p / \sigma$ is very small, so $\sqrt{b^2 - 4ac}$ is almost
# identical to $b$.
#
# | Symbol | Meaning | Typical Units |
# | :--- | :--- | :--- |
# | $\varepsilon_{\text{mach}}$ | Smallest positive step with $1 + \varepsilon_{\text{mach}} > 1$ in `float64` | Dimensionless ( $\approx 2.22 \times 10^{-16}$ ) |
# | $E_{\text{abs}}, E_{\text{rel}}$ | Absolute error $\lvert \hat{x} - x \rvert$ and relative error $\lvert \hat{x} - x \rvert / \lvert x \rvert$ | Physical units; dimensionless |
# | $R, x$ | Pipe inner radius and required wall thickness | $\text{m}$ |
# | $p, \sigma$ | Internal fluid pressure and allowable hoop stress | $\text{Pa}$ |
#
# ### By-Hand 4-Digit Walkthrough
#
# Suppose a 4-significant-digit pocket calculator solves $x^2 + 200 x - 0.1000 = 0$ ( $a = 1$,
# $b = 200$, $c = -0.1$ ):
# 1. Compute $b^2 - 4ac = 40000 + 0.4 = 40000.4$, which rounds to 4 digits as $40000$, or even
#    with 6 digits gives $\sqrt{40000.4} \approx 200.001$.
# 2. **Naive subtraction:** $x_1 = (-200 + 200.001) / 2 = 0.001 / 2 = 0.0005$ (only **1** accurate
#    digit left after three leading twos and zeros cancelled out).
# 3. **Cancellation-safe rewrite:** Add the two positive magnitudes first to get the large root
#    $x_2 = -(200 + 200.001) / 2 = -200.0005$, then use $x_1 x_2 = c / a \implies x_1 = c / x_2$:
#    $x_1 = -0.1 / (-200.0005) = 0.00049999875$ (**all** digits preserved).
#
# ## 3. Inside the Algorithm: A Plain-Loop Function
#
# Let us write two transparent loop functions from scratch:
# - `find_machine_eps()` halves a number `eps` until `1.0 + eps` rounds back down to `1.0`.
# - `taylor_exp_loop(x, n_terms)` adds `n_terms` of $e^x = 1 + x + \frac{x^2}{2} + \frac{x^3}{6} + \cdots$ so we can
#   watch Taylor truncation error shrink — and see what happens when $x = -12$ causes alternating
#   positive and negative terms to cancel.

# %%
import math


def find_machine_eps() -> tuple[float, int]:
    """Halve eps in a plain while loop until 1.0 + eps / 2.0 rounds back to 1.0."""
    eps = 1.0
    halvings = 0
    while 1.0 + eps / 2.0 > 1.0:
        eps = eps / 2.0
        halvings = halvings + 1
    return eps, halvings


def taylor_exp_loop(x: float, n_terms: int) -> float:
    """Sum 1 + x + x^2/2 + x^3/6 + ... using a plain for loop."""
    total = 1.0
    term = 1.0
    for k in range(1, n_terms):
        term = term * x / k
        total = total + term
    return total


eps_found, n_bits = find_machine_eps()
print(f"Loop machine epsilon = {eps_found:.16e} after {n_bits} halvings (2^-{n_bits})")

# Compare direct alternating sum exp(-12) vs positive-term reciprocal 1 / exp(+12)
exact_em12 = math.exp(-12.0)
direct_neg = taylor_exp_loop(-12.0, 55)
recip_pos = 1.0 / taylor_exp_loop(12.0, 55)
print(f"Exact exp(-12)         = {exact_em12:.12e}")
print(f"Direct Taylor (-12)    = {direct_neg:.12e}  (rel err = {abs(direct_neg - exact_em12) / exact_em12:.2e})")
print(f"Reciprocal 1/Taylor(12)= {recip_pos:.12e}  (rel err = {abs(recip_pos - exact_em12) / exact_em12:.2e})")

assert n_bits == 52 and eps_found == 2.0**-52
assert abs(recip_pos - exact_em12) / exact_em12 < 1e-13
assert abs(direct_neg - exact_em12) / exact_em12 > 1e-7

# %% [markdown]
# ### Common Beginner Pitfalls
#
# - **Never test floating-point equality with `a == b`:** Decimal fractions like `0.1` are repeating
#   fractions in base 2 ( $0.000110011\dots_2$ ). Always check `abs(a - b) <= tol`.
# - **Machine epsilon is NOT the smallest positive float:** `float64` can store tiny positive numbers
#   down to $\approx 2.2 \times 10^{-308}$; $\varepsilon_{\text{mach}} = 2^{-52} \approx 2.22 \times 10^{-16}$
#   is the relative spacing next to `1.0`.
#
# ## 4. Using `nm101` Alongside NumPy and Visualizing the Geometry
#
# Now let us solve the thin-pipe wall thickness problem (0.1) for inner radius $R = 0.50\ \text{m}$
# as the pressure ratio $p / \sigma$ sweeps from $10^{-2}$ down to $10^{-16}$, comparing
# `nm101.errors.quadratic_roots_naive` against `nm101.errors.quadratic_roots_safe` and NumPy's
# `np.finfo(float).eps`.

# %%
from nm101 import errors

assert errors.machine_eps_loop() == float(np.finfo(float).eps)

R_pipe = 0.50  # m
ratios = np.logspace(-2, -16, 15)
naive_rel_err = []
safe_rel_err = []
rows = []

for ratio in ratios:
    # Exact positive root written without subtraction: x = 2*c_abs / (b + sqrt(b^2 + 4*c_abs))
    b_val = 2.0 * R_pipe
    c_val = -ratio * (R_pipe**2)
    x_exact = (ratio * R_pipe**2) / (R_pipe + math.sqrt(R_pipe**2 + ratio * R_pipe**2))
    x_naive, _ = errors.quadratic_roots_naive(1.0, b_val, c_val)
    x_safe, _ = errors.quadratic_roots_safe(1.0, b_val, c_val)
    e_naive = errors.relative_error(x_naive, x_exact)
    e_safe = errors.relative_error(x_safe, x_exact)
    naive_rel_err.append(max(e_naive, 1e-17))
    safe_rel_err.append(max(e_safe, 1e-17))
    if ratio in (1e-4, 1e-8, 1e-12, 1e-16):
        rows.append([f"{ratio:.0e}", f"{x_exact:.6e}", f"{x_naive:.6e}", f"{e_naive:.2e}", f"{e_safe:.2e}"])

print_table(rows, ["p/sigma", "Exact x (m)", "Naive x (m)", "Naive Rel Err", "Safe Rel Err"])
assert max(safe_rel_err) < 1e-15
assert naive_rel_err[-1] >= 0.99  # At p/sigma = 1e-16, naive formula returns 0.0 (100% error)

fig, axes = figure(1, 2)

# Panel (a): Taylor truncation error vs number of terms for exp(2) and exp(-12)
ns = np.arange(1, 58)
err_pos2 = [max(errors.relative_error(errors.taylor_exp(2.0, int(n))["value"], math.exp(2.0)), 1e-17) for n in ns]
err_neg12 = [max(errors.relative_error(errors.taylor_exp(-12.0, int(n))["value"], math.exp(-12.0)), 1e-17) for n in ns]
err_rec12 = [
    max(errors.relative_error(1.0 / errors.taylor_exp(12.0, int(n))["value"], math.exp(-12.0)), 1e-17) for n in ns
]
axes[0].semilogy(ns, err_pos2, "o-", color=COLORS["cobalt"], ms=3.5, lw=1.5, label="Direct $e^{+2}$")
axes[0].semilogy(ns, err_neg12, "s--", color=COLORS["crimson"], ms=3.5, lw=1.5, label="Alternating $e^{-12}$ (cancels)")
axes[0].semilogy(ns, err_rec12, "^-", color=COLORS["teal"], ms=3.5, lw=1.5, label="Positive $1 / e^{+12}$ (safe)")
axes[0].axhline(np.finfo(float).eps, color=COLORS["muted"], ls=":", lw=1.0, label="$\\varepsilon_{\\mathrm{mach}}$")
axes[0].set_xlabel("Number of Taylor terms $N$")
axes[0].set_ylabel("Relative error")
axes[0].set_xlim(-1, 59)
axes[0].set_ylim(5e-18, 5e8)
axes[0].legend(loc="upper right", fontsize=7.6)
panel_label(axes[0], "(a)", "Truncation vs. alternating cancellation")

# Panel (b): Quadratic pipe-wall formula digit loss as p / sigma shrinks
axes[1].loglog(ratios, naive_rel_err, "o-", color=COLORS["crimson"], ms=4.0, lw=1.6, label="Naive $(-b + \\sqrt{\\Delta})/(2a)$")
axes[1].loglog(ratios, safe_rel_err, "s-", color=COLORS["cobalt"], ms=4.0, lw=1.6, label="Safe $c / q$ formula")
slope_triangle(axes[1], 1e-14, 1e-6, -1.0, width_decades=1.5, label="slope $-1$", above=False)
axes[1].invert_xaxis()
axes[1].set_xlabel("Dimensionless pressure ratio $p / \\sigma$")
axes[1].set_ylabel("Relative error in wall thickness $x$")
axes[1].set_ylim(5e-18, 5.0)
axes[1].legend(loc="upper left")
panel_label(axes[1], "(b)", "Quadratic cancellation as $p / \\sigma \\to 0$")

show_figure(fig, "lesson_00_rounding")

# %% [markdown]
# **Figure 0.1.** (a) Relative error of finite Taylor sums: positive terms ( $e^{+2}$ and $1/e^{+12}$ )
# drop smoothly to $\varepsilon_{\text{mach}} \approx 2.2 \times 10^{-16}$, whereas the alternating
# series for $e^{-12}$ stalls nine orders of magnitude higher because intermediate terms near $10^4$
# cancel down to $6 \times 10^{-6}$. (b) Relative error in thin-pipe wall thickness $x$ from equation
# (0.1): the naive quadratic formula loses one decimal digit per decade of $p/\sigma$, while the
# cancellation-safe `c / q` rewrite stays at machine precision across all 15 decades.
#
# ### How to Read Figure 0.1
# - In **Panel (a)**, adding more Taylor terms reduces **truncation error**, until the horizontal floor
#   set by **rounding error** is reached.
# - In **Panel (b)**, reading from left ( $p/\sigma = 10^{-2}$ ) to right ( $10^{-16}$ ), the naive formula
#   loses every single accurate digit once $4\lvert ac\rvert < \varepsilon_{\text{mach}} b^2$.
#
# ## 5. Summary and Self-Check Questions
#
# - A 64-bit `float` stores 52 fraction bits plus 1 hidden leading bit, giving $\varepsilon_{\text{mach}} = 2^{-52} \approx 2.22 \times 10^{-16}$ (roughly 16 decimal digits).
# - Multiplication and division preserve relative accuracy; **subtracting two nearly equal numbers** destroys leading shared digits.
# - Before trusting small differences like $\sqrt{b^2 + \delta} - b$ or $1 - \cos\theta$, factor or rationalize so only like-signed terms are added.
#
# <details>
# <summary>Self-Check 1: Why did our while loop take 52 halvings instead of 53?</summary>
#
# At `halvings = 52`, `eps` equals $2^{-52}$. One more halving tries `1.0 + 2^{-53}`, which falls
# halfway between `1.0` and the next representable float $1 + 2^{-52}$ and rounds to even back down
# to `1.0`, stopping the loop at 52 halvings.
# </details>
#
# <details>
# <summary>Self-Check 2: When is relative error misleading, so absolute error should be used instead?</summary>
#
# Whenever the true answer is zero (or passes very close to zero, such as an oscillating velocity
# crossing $v = 0$ ), dividing by $\lvert x_{\text{exact}}\rvert$ blows up even when the absolute
# discrepancy is tiny.
# </details>
#
# <details>
# <summary>Self-Check 3: How do you fix 1 - cos(theta) for tiny angles theta near zero?</summary>
#
# Use the half-angle trig identity $1 - \cos\theta = 2 \sin^2(\theta / 2)$, which replaces a
# subtraction of two numbers near `1.0` with the square of a single small sine value.
# </details>
#
# ## 6. Exercises
#
# **Exercise 0.1 [Verify]:** Write a plain `for` loop that adds `0.1` one thousand times (`total = 0.0`,
# `for _ in range(1000): total += 0.1`) and compute its absolute and relative error against `100.0`
# using `nm101.errors.absolute_error` and `nm101.errors.relative_error`. Compare with `sum([0.1]*1000)`
# and `math.fsum([0.1]*1000)`.
#
# **Exercise 0.2 [Diagnose]:** For tiny pipe bend angles $\theta \in \{10^{-1}, 10^{-3}, 10^{-5}, 10^{-7}, 10^{-8}\}$
# radians, evaluate the sagitta height $s(\theta) = R(1 - \cos\theta)$ for $R = 10\ \text{m}$ both
# directly via `R * (1.0 - math.cos(theta))` and safely via `2.0 * R * math.sin(theta / 2.0)**2`.
# Explain why `1.0 - math.cos(1e-8)` returns exact `0.0`.
#
# **Exercise 0.3 [Extend]:** Using `nm101.errors.round_sig`, simulate a 4-digit pocket calculator
# evaluating $f(x) = \sqrt{x + 1} - \sqrt{x}$ at $x = 500$ both directly and via the rationalized
# identity $1 / (\sqrt{x + 1} + \sqrt{x})$, rounding every intermediate square root, sum, difference,
# and quotient to 4 significant digits. Compare both percent errors against 64-bit `float`.
#
# ### References
# - Chapra, S. C., & Canale, R. P. (2021). *Numerical Methods for Engineers* (8th ed., §§3.4–4.2). McGraw-Hill.
# - Goldberg, D. (1991). What every computer scientist should know about floating-point arithmetic. *ACM Computing Surveys*, 23(1), 5–48.
# - Recktenwald, G. W. (2000). *Numerical Methods with MATLAB: Implementations and Applications* (§5.1–5.3). Prentice Hall.
