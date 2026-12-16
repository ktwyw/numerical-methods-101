# %% [markdown]
# # Lesson 08: Finite-Difference Derivatives
#
# **Part IV — Numerical Calculus & 1D Optimization** | **Prerequisites:** Lesson 00, Taylor series | **Study Time:** ~45 min | **Worked Solutions:** [08_solutions.ipynb](../solutions/08_solutions.ipynb)
#
# ## 1. Learning Objectives and Engineering Problem
#
# **Engineering Problem:** Five thermocouples embedded every $\Delta x = 2.0\ \text{cm}$ inside a brick
# furnace wall ( $k = 1.20\ \text{W}/(\text{m}\cdot\text{K})$ ) measure temperatures across the wall.
# Fourier's law says conductive heat flux is $q'' = -k \mathrm{d}T / \mathrm{d}x$, so we need a
# numerical derivative at each sensor. Why is the **centered** slope between left and right neighbors
# vastly more accurate than a one-sided slope — and why does shrinking the step $h$ in a computer
# formula $(f(x + h) - f(x - h)) / (2h)$ down to $10^{-14}$ suddenly make the derivative **worse**
# instead of better?
#
# By the end of this lesson you will be able to:
# 1. Derive **forward**, **backward**, and **central** finite-difference formulas from Taylor series
#    and explain geometrically why centering cancels the $\mathcal{O}(h)$ error term.
# 2. Compute $q'' = -k \mathrm{d}T / \mathrm{d}x$ across discrete sensor arrays in a 10-line loop and
#    match `numpy.gradient`.
# 3. Locate the **truncation vs. rounding V-curve** sweet spot ( $h_{\text{opt}} \approx 10^{-5}$ for
#    central differences in `float64`) so you never pick $h = 10^{-15}$ by mistake.
#
# ## 2. Physical Principles and Geometric Picture
#
# Expanding smooth $T(x \pm h)$ in Taylor series around $x$:
#
# $$
# T(x + h) = T(x) + h T'(x) + \frac{h^2}{2} T''(x) + \frac{h^3}{6} T'''(x) + \cdots, \qquad
# T(x - h) = T(x) - h T'(x) + \frac{h^2}{2} T''(x) - \frac{h^3}{6} T'''(x) + \cdots. \tag{8.1}
# $$
#
# Subtracting $T(x)$ from $T(x + h)$ leaves the $\frac{h}{2}T''(x)$ curvature term (**first-order**,
# $\mathcal{O}(h)$ ), whereas subtracting $T(x - h)$ from $T(x + h)$ **cancels the $T''(x)$ terms
# identically**, leaving **second-order** $\mathcal{O}(h^2)$ accuracy — and adding the two series
# gives the **second derivative**:
#
# $$
# D_{+}T(x) = \frac{T(x + h) - T(x)}{h}, \qquad
# D_{0}T(x) = \frac{T(x + h) - T(x - h)}{2h}, \qquad
# D^2 T(x) = \frac{T(x + h) - 2 T(x) + T(x - h)}{h^2}. \tag{8.2}
# $$
#
# | Symbol | Meaning | Units |
# | :--- | :--- | :--- |
# | $h$ (or $\Delta x$ ) | Spatial spacing between neighboring evaluations | $\text{m}$ |
# | $k, q'' = -k T'(x)$ | Thermal conductivity and conductive heat flux | $\text{W}/(\text{m}\cdot\text{K})$; $\text{W/m}^2$ |
# | $h_{\text{opt}} \sim \varepsilon_{\text{mach}}^{1/3}$ | Central-difference step minimizing truncation + rounding error | $\approx 6 \times 10^{-6}$ (scaled by $x$ ) |
#
# ### By-Hand Walkthrough on $T(x) = 800 - 300 x - 200 x^2\ \text{K}$ at $x = 0.04\ \text{m}$, $h = 0.02\ \text{m}$
#
# Exact slope is $T'(0.04) = -300 - 400(0.04) = -316.0\ \text{K/m}$ ( $q'' = -1.2(-316) = +379.2\ \text{W/m}^2$ ).
# Sensor readings: $T(0.02) = 793.92\ \text{K}$, $T(0.04) = 787.68\ \text{K}$, $T(0.06) = 781.28\ \text{K}$:
# 1. **Forward difference:** $(781.28 - 787.68) / 0.02 = -320.0\ \text{K/m}$ (off by $4.0\ \text{K/m}$ ).
# 2. **Backward difference:** $(787.68 - 793.92) / 0.02 = -312.0\ \text{K/m}$ (off by $+4.0\ \text{K/m}$ ).
# 3. **Central difference:** $(781.28 - 793.92) / (2 \times 0.02) = -316.0\ \text{K/m}$ (**exact** on any quadratic).
#
# ## 3. Inside the Algorithm: A Plain-Loop Function
#
# On a discrete array of $N$ wall thermocouples, interior sensors use the central formula while the
# two wall surfaces use one-sided forward/backward differences:

# %%
def wall_heat_flux_loop(x_m, temp_K, k_cond: float = 1.20) -> np.ndarray:
    """Compute q'' = -k * dT/dx across a uniform sensor grid using a plain for loop."""
    n = len(x_m)
    dx = x_m[1] - x_m[0]
    dT_dx = np.zeros(n, dtype=float)

    dT_dx[0] = (temp_K[1] - temp_K[0]) / dx
    for i in range(1, n - 1):
        dT_dx[i] = (temp_K[i + 1] - temp_K[i - 1]) / (2.0 * dx)
    dT_dx[n - 1] = (temp_K[n - 1] - temp_K[n - 2]) / dx
    return -k_cond * dT_dx


x_wall = np.array([0.00, 0.02, 0.04, 0.06, 0.08])
T_wall = 800.0 - 300.0 * x_wall - 200.0 * (x_wall**2)
q_loop = wall_heat_flux_loop(x_wall, T_wall, k_cond=1.20)
q_exact = -1.20 * (-300.0 - 400.0 * x_wall)

print_table(
    [[f"{x_wall[i]:.2f}", f"{T_wall[i]:.2f}", f"{q_loop[i]:.2f}", f"{q_exact[i]:.2f}"] for i in range(len(x_wall))],
    ["x (m)", "T (K)", "Loop q'' (W/m^2)", "Exact q'' (W/m^2)"],
)
# Interior nodes 1, 2, 3 are exact on a quadratic profile
assert np.allclose(q_loop[1:-1], q_exact[1:-1], atol=1e-12)

# %% [markdown]
# ### Common Beginner Pitfalls
#
# - **Picking** $h = 10^{-14}$ **when differentiating a Python function:** Below $h \approx 10^{-5}$,
#   $f(x + h)$ and $f(x - h)$ agree in their first 11+ digits, so subtracting them cancels almost all
#   significant figures (Lesson 00) and dividing by $2h$ magnifies the remaining rounding noise as $1/h$.
# - **Differentiating raw noisy sensor data with tiny** $\Delta x$: If sensors have $\pm 0.05\ \text{K}$
#   jitter and sit $\Delta x = 1\ \text{mm}$ apart, $\Delta T / \Delta x$ amplifies the noise by
#   $1 / 0.001 = 1000\times$. Smooth or fit a local polynomial/spline first when data are noisy.
#
# ## 4. Using `nm101` Alongside NumPy and Visualizing the Geometry
#
# NumPy's `np.gradient(y, x)` implements the exact same interior-central, boundary-one-sided rule. Let
# us verify `nm101.calculus.discrete_derivative` against `np.gradient` and plot the famous V-curve on
# $f(x) = e^x$ at $x = 1.0$.

# %%
from nm101 import calculus

dT_nm = calculus.discrete_derivative(x_wall, T_wall)
dT_np = np.gradient(T_wall, x_wall)
assert np.allclose(dT_nm, dT_np, atol=1e-12)

# Sweep step size h from 1e0 down to 1e-15 on f(x) = exp(x) at x = 1.0 (exact derivative = e)
hs = np.logspace(0, -15, 60)
exact_df = np.exp(1.0)
err_fwd = [abs(calculus.forward_diff(np.exp, 1.0, float(h)) - exact_df) for h in hs]
err_cen = [abs(calculus.central_diff(np.exp, 1.0, float(h)) - exact_df) for h in hs]

best_idx = int(np.argmin(err_cen))
print(f"Best central-difference step h = {hs[best_idx]:.2e} gives error = {err_cen[best_idx]:.2e}")
assert 1e-7 < hs[best_idx] < 1e-4
assert err_cen[best_idx] < 1e-10
assert err_cen[-1] > 1e-3  # At h = 1e-15, round-off ruins the derivative

fig, axes = figure(1, 2)

# Panel (a): Geometric chord comparison on f(x) = exp(x) at x = 1 with wide step h = 0.6
xg = np.linspace(0.2, 1.8, 200)
x0, hw = 1.0, 0.55
y0 = np.exp(x0)
s_true = np.exp(x0)
s_fwd = (np.exp(x0 + hw) - y0) / hw
s_cen = (np.exp(x0 + hw) - np.exp(x0 - hw)) / (2.0 * hw)

axes[0].plot(xg, np.exp(xg), color=COLORS["ink"], lw=1.9, label="$f(x) = e^x$")
axes[0].plot(xg, y0 + s_true * (xg - x0), "-", color=COLORS["teal"], lw=1.6, label=f"True tangent (slope {s_true:.2f})")
axes[0].plot([x0, x0 + hw], [y0, np.exp(x0 + hw)], "o--", color=COLORS["crimson"], lw=1.5, label=f"Forward chord (slope {s_fwd:.2f})")
axes[0].plot([x0 - hw, x0 + hw], [np.exp(x0 - hw), np.exp(x0 + hw)], "s-.", color=COLORS["cobalt"], lw=1.6, label=f"Central chord (slope {s_cen:.2f})")
axes[0].plot(x0, y0, "o", color=COLORS["navy"], ms=6)
axes[0].set_xlabel("$x$")
axes[0].set_ylabel("$f(x)$")
axes[0].legend(loc="upper left", fontsize=7.6)
panel_label(axes[0], "(a)", "Centered chord parallels the tangent")

# Panel (b): Truncation vs rounding V-curve across 15 orders of magnitude in h
axes[1].loglog(hs, err_fwd, "--", color=COLORS["crimson"], lw=1.5, label="Forward $\\mathcal{O}(h)$")
axes[1].loglog(hs, err_cen, "-", color=COLORS["cobalt"], lw=1.8, label="Central $\\mathcal{O}(h^2)$")
axes[1].axvline(hs[best_idx], color=COLORS["teal"], ls=":", lw=1.2, label=f"Sweet spot $h \\approx {hs[best_idx]:.0e}$")
slope_triangle(axes[1], 1e-3, 1e-5, 2.0, width_decades=1.0, label="$h^2$", above=False)
slope_triangle(axes[1], 1e-13, 2e-5, -1.0, width_decades=1.0, label="$h^{-1}$", above=False)
axes[1].set_xlabel("Step size $h$")
axes[1].set_ylabel("Absolute derivative error $|D_h(e^x)|_{x=1} - e|$")
axes[1].legend(loc="upper left", fontsize=7.6)
panel_label(axes[1], "(b)", "The truncation-roundoff V-curve")

show_figure(fig, "lesson_08_finite_differences")

# %% [markdown]
# **Figure 8.1.** (a) Geometric comparison at $x = 1$ with step $h = 0.55$: the forward chord tilts too
# steeply ( $3.62$ vs. $e = 2.72$ ), whereas the symmetric central chord straddling $[x - h, x + h]$ is
# nearly parallel to the true tangent ( $2.86$ ). (b) Log–log error V-curve across $h \in [10^{-15}, 1]$:
# shrinking $h$ reduces Taylor truncation error as $h^2$ down to $h_{\text{opt}} \approx 5 \times 10^{-6}$
# (error $\approx 2 \times 10^{-11}$ ), below which subtractive cancellation climbs back up as $\varepsilon_{\text{mach}} / h$.
#
# ### How to Read Figure 8.1
# - Read **Panel (b)** from right ( $h = 1$ ) to left ( $h = 10^{-15}$ ): the right branch is **calculus**
#   (Taylor remainder shrinking); the left branch is **computer arithmetic** (Lesson 00 cancellation
#   growing). Their intersection gives the rule-of-thumb step sizes:
#   $h \approx \sqrt{\varepsilon_{\text{mach}}} \approx 1.5 \times 10^{-8}$ for forward differences and
#   $h \approx \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}$ for central differences.
#
# ## 5. Summary and Self-Check Questions
#
# - **Forward/backward differences** are $\mathcal{O}(h)$ (halving $h$ cuts error by $2\times$ ); **central differences** are $\mathcal{O}(h^2)$ (halving $h$ cuts error by $4\times$ ) at the same cost of two evaluations.
# - The second derivative $f''(x) \approx (f(x + h) - 2 f(x) + f(x - h)) / h^2$ is also $\mathcal{O}(h^2)$ and forms the building block of 1D heat-conduction differential equations (Lessons 13–14).
# - Never shrink $h$ blindly toward $10^{-15}$: stop near $h \approx 10^{-5} \max(1, \lvert x\rvert)$ for central first derivatives.
#
# <details>
# <summary>Self-Check 1: Why was our central difference in Section 3 completely exact (zero truncation error) on T(x) = 800 - 300x - 200x^2?</summary>
#
# The leading truncation term of the central first difference is $\frac{h^2}{6} T'''(x)$. For any
# quadratic polynomial, $T'''(x) = 0$ everywhere, so the truncation error vanishes identically.
# </details>
#
# <details>
# <summary>Self-Check 2: What is the optimal step scale h_opt for the second-derivative formula (f(x+h) - 2f(x) + f(x-h)) / h^2?</summary>
#
# Truncation scales as $h^2$, while round-off divides by $h^2$ ( $\sim \varepsilon_{\text{mach}} / h^2$ ).
# Balancing $h^2 \sim \varepsilon_{\text{mach}} / h^2$ gives $h_{\text{opt}} \sim \varepsilon_{\text{mach}}^{1/4} \approx 1.2 \times 10^{-4}$
# — even coarser than for a first derivative.
# </details>
#
# <details>
# <summary>Self-Check 3: At the left boundary node i = 0 where no node i = -1 exists, how do you get O(h^2) accuracy if needed?</summary>
#
# Combine **three** one-sided points: $f'(x_0) \approx (-3 f_0 + 4 f_1 - f_2) / (2h)$, which cancels
# the $f''(x_0)$ term using only interior data (`np.gradient(..., edge_order=2)`).
# </details>
#
# ## 6. Exercises
#
# **Exercise 8.1 [Verify]:** For $f(x) = \sin(x)$ at $x = \pi / 3$ (exact $f' = 0.5$, $f'' = -\sqrt{3}/2$ ),
# evaluate `forward_diff`, `central_diff`, and `second_diff` from `nm101.calculus` at $h = 0.1$ and
# $h = 0.05$. Verify by hand and with `assert` that halving $h$ cuts the forward error by $\approx 2\times$
# and both central errors by $\approx 4\times$.
#
# **Exercise 8.2 [Diagnose]:** Sample a clean temperature profile $T(x) = 400 - 150 x$ on a fine grid
# of spacing $\Delta x \in \{0.1, 0.01, 0.001\}\ \text{m}$, then add deterministic $\pm 0.02\ \text{K}$
# alternating thermometer jitter $(-1)^i \cdot 0.02$ to the readings. Compute the maximum error in
# `calculus.discrete_derivative` for each $\Delta x$, showing why differentiating raw noisy data on a
# $1\ \text{mm}$ grid produces a $40\ \text{K/m}$ error.
#
# **Exercise 8.3 [Extend]:** Sweep $h = 10^{-1}, 10^{-2}, \dots, 10^{-8}$ on `nm101.calculus.second_diff`
# applied to $f(x) = e^x$ at $x = 1.0$. Confirm that the error bottoms out near
# $h_{\text{opt}} \approx 10^{-4}$ (around $10^{-8}$ accuracy) and grows rapidly as $1/h^2$ for
# $h \le 10^{-6}$.
#
# ### References
# - Burden, R. L., Faires, J. D., & Burden, A. M. (2015). *Numerical Analysis* (10th ed., §4.1). Cengage Learning.
# - Chapra, S. C., & Canale, R. P. (2021). *Numerical Methods for Engineers* (8th ed., §§4.1 & 23.1). McGraw-Hill.
# - Gilat, A., & Subramaniam, V. (2014). *Numerical Methods for Engineers and Scientists* (3rd ed., §§8.2–8.3). Wiley.
