# %% [markdown]
# # Lesson 06: Straight-Line and Quadratic Least-Squares Fitting
#
# **Part III — Curve Fitting & Interpolation** | **Prerequisites:** Lesson 03, partial derivatives | **Study Time:** ~45 min | **Worked Solutions:** [06_solutions.ipynb](../solutions/06_solutions.ipynb)
#
# ## 1. Learning Objectives and Engineering Problem
#
# **Engineering Problem:** During an undergraduate heat-transfer lab, you immerse a Type-K thermocouple
# in a calibration bath at 11 temperatures from $0\ ^\circ\text{C}$ to $200\ ^\circ\text{C}$ and record
# the millivolt output (`thermocouple_calibration.csv`). Every reading carries $\pm 0.035\ \text{mV}$
# of random voltmeter scatter. If you tried to force a degree-10 polynomial through all 11 points, it
# would wiggle wildly to chase the noise. How do we fit one clean **best-fit straight line** (or gentle
# quadratic) that averages out the random scatter?
#
# This lesson introduces **least-squares regression** — minimizing the sum of squared vertical errors
# between the measured data and a simple physical trend model.
#
# By the end of this lesson you will be able to:
# 1. Distinguish **regression** (a smooth simple model through noisy measurements) from
#    **interpolation** (passing through exact noise-free table entries, Lesson 07).
# 2. Compute the least-squares slope $a_1$, intercept $a_0$, and $R^2$ using a 15-line summation loop
#    and verify a 3-point fit by hand.
# 3. Fit both straight-line and quadratic calibration models and cross-check against
#    `scipy.stats.linregress` and `scipy.optimize.curve_fit`.
#
# ## 2. Physical Principles and Geometric Picture
#
# Given $n$ measured pairs $(x_i, y_i)$ and a straight-line model $\hat{y}(x) = a_0 + a_1 x$, each data
# point has a vertical **residual** $e_i = y_i - (a_0 + a_1 x_i)$. Setting the partial derivatives of
# the total squared error $S(a_0, a_1) = \sum_{i=1}^n e_i^2$ with respect to $a_0$ and $a_1$ to zero
# yields the centered formulas:
#
# $$
# a_1 = \frac{\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^n (x_i - \bar{x})^2},
# \qquad a_0 = \bar{y} - a_1 \bar{x},
# \qquad R^2 = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y})^2}. \tag{6.1}
# $$
#
# Centering around the sample means $(\bar{x}, \bar{y})$ guarantees the fitted line passes directly
# through the center of gravity $(\bar{x}, \bar{y})$ and avoids subtracting two huge numbers
# $\sum x_i^2 - n\bar{x}^2$ (remember Lesson 00).
#
# | Symbol | Meaning | Thermocouple Units |
# | :--- | :--- | :--- |
# | $x_i, y_i$ | Bath temperature $T_i$ and measured voltage $V_i$ | $^\circ\text{C}$; $\text{mV}$ |
# | $a_1, a_0$ | Fitted Seebeck sensitivity (slope) and zero-point offset | $\text{mV}/^\circ\text{C}$; $\text{mV}$ |
# | $e_i = y_i - \hat{y} _i$ | Residual vertical error at measurement $i$ | $\text{mV}$ |
# | $R^2 \in [0, 1]$ | Fraction of total data variance explained by the model | Dimensionless |
#
# ### By-Hand 3-Point Walkthrough
#
# Fit $\hat{y} = a_0 + a_1 x$ to three readings $(0, 0.1)$, $(100, 4.0)$, $(200, 8.2)$:
# 1. Sample means: $\bar{x} = (0 + 100 + 200)/3 = 100$, $\bar{y} = (0.1 + 4.0 + 8.2)/3 = 4.10$.
# 2. Deviations: $x - \bar{x} = [-100, 0, +100]$ and $y - \bar{y} = [-4.0, -0.1, +4.1]$.
#    Sums: $S_{xx} = (-100)^2 + 0 + 100^2 = 20000$; $S_{xy} = (-100)(-4.0) + 0 + (100)(4.1) = 810$.
# 3. Slope $a_1 = 810 / 20000 = 0.0405\ \text{mV}/^\circ\text{C}$, intercept
#    $a_0 = 4.10 - 0.0405(100) = 0.050\ \text{mV}$.
#
# ## 3. Inside the Algorithm: A Plain-Loop Function
#
# Let us write `simple_linear_fit(x, y)` with two transparent `for` loops and verify our 3-point hand
# example first:

# %%
def simple_linear_fit(x, y) -> tuple[float, float, float]:
    """Return (slope, intercept, r_squared) using plain summation loops."""
    n = len(x)
    sum_x = 0.0
    sum_y = 0.0
    for i in range(n):
        sum_x = sum_x + x[i]
        sum_y = sum_y + y[i]
    x_mean = sum_x / n
    y_mean = sum_y / n

    s_xx = 0.0
    s_xy = 0.0
    for i in range(n):
        s_xx = s_xx + (x[i] - x_mean) ** 2
        s_xy = s_xy + (x[i] - x_mean) * (y[i] - y_mean)
    slope = s_xy / s_xx
    intercept = y_mean - slope * x_mean

    ss_res = 0.0
    ss_tot = 0.0
    for i in range(n):
        y_hat = intercept + slope * x[i]
        ss_res = ss_res + (y[i] - y_hat) ** 2
        ss_tot = ss_tot + (y[i] - y_mean) ** 2
    r2 = 1.0 - ss_res / ss_tot
    return slope, intercept, r2


s_hand, b_hand, r2_hand = simple_linear_fit([0.0, 100.0, 200.0], [0.1, 4.0, 8.2])
print(f"3-point check: slope = {s_hand:.5f} mV/degC, intercept = {b_hand:.4f} mV, R^2 = {r2_hand:.6f}")
assert abs(s_hand - 0.0405) < 1e-15 and abs(b_hand - 0.05) < 1e-15

# %% [markdown]
# ### Common Beginner Pitfalls
#
# - **Judging a fit by** $R^2$ **alone without plotting residuals** $e_i = y_i - \hat{y} _i$: A straight
#   line fit to gently curved data can easily show $R^2 = 0.999$, yet plotting the residuals reveals a
#   clear U-shaped bowl showing systematic curvature rather than random noise.
# - **Fitting high-degree polynomials (`degree >= 6`) to noisy data:** High powers $x^k$ overfit the
#   random scatter and make the normal-equation matrix severely ill-conditioned (Lesson 04).
#
# ## 4. Using `nm101` Alongside SciPy and Visualizing the Geometry
#
# Let us load `thermocouple_calibration.csv` with `nm101.datasets.load`, fit both a straight line and a
# quadratic with `nm101.fitting`, and verify against `scipy.stats.linregress` and
# `scipy.optimize.curve_fit`.

# %%
from scipy.optimize import curve_fit
from scipy.stats import linregress

from nm101 import datasets, fitting

cal = datasets.load("thermocouple_calibration.csv")
t_c = cal["temp_C"]
v_mv = cal["voltage_mV"]

lin_nm = fitting.linear_regression(t_c, v_mv)
lin_sp = linregress(t_c, v_mv)

quad_nm = fitting.polynomial_fit(t_c, v_mv, degree=2)
popt_sp, _ = curve_fit(lambda t, c0, c1, c2: c0 + c1 * t + c2 * t * t, t_c, v_mv)

print(f"Linear fit (nm101) : V = {lin_nm['intercept']:+.4f} + {lin_nm['slope']:.6f}*T  (R^2 = {lin_nm['r2']:.6f})")
print(f"Linear fit (SciPy) : V = {lin_sp.intercept:+.4f} + {lin_sp.slope:.6f}*T  (R^2 = {lin_sp.rvalue**2:.6f})")
print(f"Quadratic  (nm101) : c = {np.round(quad_nm['coeffs'], 7)}")
print(f"Quadratic  (SciPy) : c = {np.round(popt_sp, 7)}")

assert abs(lin_nm["slope"] - lin_sp.slope) < 1e-14
assert abs(lin_nm["intercept"] - lin_sp.intercept) < 1e-14
assert np.allclose(quad_nm["coeffs"], popt_sp, rtol=1e-7, atol=1e-9)

fig, axes = figure(1, 2)

# Panel (a): Calibration data, best-fit line, and vertical residual segments (magnified conceptually or actual)
t_fine = np.linspace(0.0, 200.0, 200)
v_line_fine = lin_nm["intercept"] + lin_nm["slope"] * t_fine
axes[0].plot(t_fine, v_line_fine, color=COLORS["cobalt"], lw=1.8, label=f"Best-fit line ($R^2 = {lin_nm['r2']:.5f}$)")
axes[0].plot(t_c, v_mv, "o", color=COLORS["crimson"], ms=5.2, label="Measured Type-K data")
for ti, vi, vhat in zip(t_c, v_mv, lin_nm["y_fit"]):
    axes[0].plot([ti, ti], [vhat, vi], "-", color=COLORS["amber"], lw=1.2)
axes[0].set_xlabel("Bath temperature $T$ ($^\\circ\\mathrm{C}$)")
axes[0].set_ylabel("Thermocouple output $V$ (mV)")
axes[0].legend(loc="upper left")
panel_label(axes[0], "(a)", "Thermocouple calibration line & residuals")

# Panel (b): Residual plot e_i = V_i - V_hat_i comparing straight-line vs quadratic fit
res_lin = (v_mv - lin_nm["y_fit"]) * 1000.0   # microvolts
res_quad = (v_mv - quad_nm["y_fit"]) * 1000.0
axes[1].axhline(0.0, color=COLORS["ink"], lw=0.85)
axes[1].plot(t_c, res_lin, "o--", color=COLORS["cobalt"], ms=4.8, lw=1.3, label="Linear residuals")
axes[1].plot(t_c, res_quad, "s-", color=COLORS["teal"], ms=4.8, lw=1.4, label="Quadratic residuals")
axes[1].set_ylim(-68.0, 76.0)
axes[1].set_xlabel("Bath temperature $T$ ($^\\circ\\mathrm{C}$)")
axes[1].set_ylabel("Residual $V_i - \\hat{V}_i$ ($\\mu\\mathrm{V}$)")
axes[1].legend(loc="upper left")
panel_label(axes[1], "(b)", "Residual scatter reveals subtle curvature")

show_figure(fig, "lesson_06_least_squares")

# %% [markdown]
# **Figure 6.1.** (a) Synthetic Type-K thermocouple calibration dataset (`thermocouple_calibration.csv`,
# 11 bath points from $0$ to $200\ ^\circ\text{C}$ ) fitted by straight-line least squares
# ( $a_1 = 0.0412\ \text{mV}/^\circ\text{C}$, $R^2 = 0.99986$ ). (b) Magnified residuals in microvolts
# ( $\mu\text{V}$ ): the linear model shows a gentle U-shape (negative in the middle, positive at the
# ends) from the thermocouple's physical $T^2$ Seebeck nonlinearity, which the quadratic model removes.
#
# ### How to Read Figure 6.1
# - **Panel (a)** looks like a textbook straight line to the naked eye ( $R^2 = 0.99986$ ).
# - **Panel (b)** is why engineers *always* plot residuals $y_i - \hat{y} _i$: zooming in to microvolts
#   immediately separates systematic curvature (linear dashed curve) from zero-mean random noise
#   (quadratic solid curve).
#
# ## 5. Summary and Self-Check Questions
#
# - **Least squares** chooses model parameters to minimize $\sum_{i=1}^n (y_i - \hat{y} _i)^2$, averaging out random measurement noise.
# - Always center sums around $(\bar{x}, \bar{y})$ in straight-line regression, and always inspect the **residual plot** $e_i$ vs. $x_i$ alongside $R^2$.
# - Nonlinear laws like Arrhenius rate $k = A e^{-E_a / (RT)}$ can either be linearized via $\ln k = \ln A - \frac{E_a}{R}\frac{1}{T}$ for a quick starting guess or fitted directly on original units with `scipy.optimize.curve_fit`.
#
# <details>
# <summary>Self-Check 1: What is the exact sum of residuals sum(y_i - y_hat_i) for any least-squares model that includes an intercept a0?</summary>
#
# **Zero** (up to floating-point roundoff), because setting $\partial S / \partial a_0 = -2 \sum (y_i - \hat{y} _i) = 0$
# forces positive and negative vertical residuals to balance exactly.
# </details>
#
# <details>
# <summary>Self-Check 2: Why do we minimize the sum of SQUARED residuals instead of the plain sum of residuals?</summary>
#
# Plain signed residuals cancel $+10$ against $-10$ (so a terrible vertical line could have zero sum),
# while squaring makes every deviation positive, penalizes large errors smoothly, and yields a linear
# system of equations when differentiated.
# </details>
#
# <details>
# <summary>Self-Check 3: Does passing an extra polynomial degree ALWAYS increase R^2 on a fixed dataset?</summary>
#
# Yes, $R^2$ never decreases when you add powers $x^m$, even when the extra terms are pure overfitting
# of random noise — which is why degree selection must follow physical mechanism and residual patterns,
# not chasing $R^2 \to 1$.
# </details>
#
# ## 6. Exercises
#
# **Exercise 6.1 [Verify]:** Five spring-extension measurements record force $F = [2, 4, 6, 8, 10]\ \text{N}$
# and stretch $x = [4.1, 7.9, 12.2, 15.8, 20.1]\ \text{mm}$. Compute the best-fit compliance slope and
# intercept by hand, then verify with `nm101.fitting.linear_regression` and `scipy.stats.linregress`.
#
# **Exercise 6.2 [Diagnose]:** Replace a single reading at $T = 200\ ^\circ\text{C}$ in
# `thermocouple_calibration.csv` with a faulty loose-wire spike $V = 2.00\ \text{mV}$ (instead of
# $\approx 8.2\ \text{mV}$ ). Show how strongly a single outlier pulls the least-squares slope and drops
# $R^2$, explaining why squared residuals weight a $6\ \text{mV}$ outlier $10,000\times$ more heavily
# than a $0.06\ \text{mV}$ normal scatter point.
#
# **Exercise 6.3 [Extend]:** Chemical rate constants $k = [0.018, 0.056, 0.158, 0.412, 0.995]\ \text{s}^{-1}$
# are measured at temperatures $T = [300, 310, 320, 330, 340]\ \text{K}$. First estimate activation
# energy $E_a$ and prefactor $A$ in $k(T) = A \exp(-E_a / (R T))$ by linear regression of $\ln k$ on
# $1/T$, then refine $(A, E_a)$ directly on $k(T)$ using `scipy.optimize.curve_fit` and compare both
# estimates ( $R = 8.31446\ \text{J}/(\text{mol}\cdot\text{K})$ ).
#
# ### References
# - Chapra, S. C., & Canale, R. P. (2021). *Numerical Methods for Engineers* (8th ed., §§17.1–17.2). McGraw-Hill.
# - Recktenwald, G. W. (2000). *Numerical Methods with MATLAB: Implementations and Applications* (§9.1–9.3). Prentice Hall.
# - Virtanen, P., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods*, 17, 261–272.
