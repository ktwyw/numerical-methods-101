# %% [markdown]
# # Worked Solutions — Lesson 06: Straight-Line and Quadratic Least-Squares Fitting
#
# **Companion Lesson:** [Lesson 06 — Straight-Line and Quadratic Least-Squares Fitting](../notebooks/06_least_squares_line_and_polynomial.ipynb) | **Exercises Covered:** 6.1 [Verify], 6.2 [Diagnose], 6.3 [Extend]
#
# These worked solutions verify the centered least-squares summation formulas by hand on a five-point spring test, diagnose why squaring residuals gives a single loose-wire endpoint huge leverage over the fitted slope, and compare log-linearized versus direct nonlinear Arrhenius rate-law fitting.
#
# ---
#
# ## Exercise 6.1 [Verify]: Five-Point Spring Compliance Calibration
#
# ### Goal and Complete By-Hand Summation Table
# Given five tensile loads $F = [2, 4, 6, 8, 10]\ \text{N}$ and measured extensions $x = [4.1, 7.9, 12.2, 15.8, 20.1]\ \text{mm}$, we fit Hooke's compliance line $\hat{x}(F) = a_0 + a_1 F$ using centered deviations around the sample means:
#
# - **Sample means:** $\bar{F} = \frac{2 + 4 + 6 + 8 + 10}{5} = 6.00\ \text{N}$, and $\bar{x} = \frac{4.1 + 7.9 + 12.2 + 15.8 + 20.1}{5} = \frac{60.1}{5} = 12.02\ \text{mm}$.
# - **Deviations:** $F_i - \bar{F} = [-4, -2, 0, +2, +4]\ \text{N}$ and $x_i - \bar{x} = [-7.92, -4.12, +0.18, +3.78, +8.08]\ \text{mm}$.
# - **Centered sums:**
#   $$S_{FF} = \sum_{i=1}^{5}(F_i - \bar{F})^2 = 16 + 4 + 0 + 4 + 16 = 40.0\ \text{N}^2,$$
#   $$S_{Fx} = \sum_{i=1}^{5}(F_i - \bar{F})(x_i - \bar{x}) = 31.68 + 8.24 + 0 + 7.56 + 32.32 = 79.80\ \text{N}\cdot\text{mm}.$$
# - **Slope and intercept:** Compliance $a_1 = S_{Fx} / S_{FF} = 79.80 / 40.0 = 1.9950\ \text{mm/N}$ (stiffness $k = 1 / a_1 \approx 0.5013\ \text{N/mm}$ ), and preload zero-offset $a_0 = \bar{x} - a_1 \bar{F} = 12.02 - 1.9950(6.00) = 0.0500\ \text{mm}$.

# %%
from scipy.optimize import curve_fit
from scipy.stats import linregress

from nm101 import datasets, fitting

F_n = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
x_mm = np.array([4.1, 7.9, 12.2, 15.8, 20.1])

sp_nm = fitting.linear_regression(F_n, x_mm)
sp_sc = linregress(F_n, x_mm)
print(
    f"Hand: slope = 1.9950 mm/N, intercept = 0.0500 mm | nm101: {sp_nm['slope']:.4f}, {sp_nm['intercept']:.4f}"
    f" (R^2 = {sp_nm['r2']:.6f})"
)
print("Residuals (mm):", np.round(sp_nm["residuals"], 4))

assert abs(sp_nm["slope"] - 1.995) < 1e-14 and abs(sp_nm["intercept"] - 0.05) < 1e-14
assert abs(sp_nm["slope"] - sp_sc.slope) < 1e-14
assert abs(float(np.sum(sp_nm["residuals"]))) < 1e-13

# %% [markdown]
# ### What the Numbers Mean in Practice
# Notice two immediate sanity checks on any straight-line fit: (1) the fitted line passes right through the centroid $(\bar{F}, \bar{x}) = (6.00, 12.02)$, and (2) the residuals $[+0.06, -0.13, +0.18, -0.21, +0.10]\ \text{mm}$ alternate randomly in sign and sum to zero (`< 1e-13`).
#
# ---
#
# ## Exercise 6.2 [Diagnose]: Leverage of a Single Faulty Thermocouple Outlier
#
# ### Goal and Statistical Diagnosis
# Why should an engineer always plot data and residuals rather than trusting a blind regression call? Suppose a loose terminal lug causes the single $200\ ^\circ\text{C}$ bath reading in `thermocouple_calibration.csv` to drop from $8.14\ \text{mV}$ to $2.00\ \text{mV}$ while the other 10 readings ( $0$ to $180\ ^\circ\text{C}$ ) remain clean:
#
# - Because ordinary least squares minimizes $\sum r_i^2$, a $6\ \text{mV}$ drop contributes $36\ \text{mV}^2$ to the objective — thousands of times more penalty than a normal $0.03\ \text{mV}$ scatter point ( $9 \times 10^{-4}\ \text{mV}^2$ ).
# - Worse still, $T = 200\ ^\circ\text{C}$ sits at the extreme end of the domain (maximum lever arm $T_i - \bar{T} = +100\ ^\circ\text{C}$ in $S_{TV}$ ), pulling the entire calibration slope down by nearly 30%.

# %%
cal = datasets.load("thermocouple_calibration.csv")
t_c = cal["temp_C"].copy()
v_clean = cal["voltage_mV"].copy()
v_faulty = v_clean.copy()
v_faulty[-1] = 2.00  # loose-wire drop at 200 degC

fit_clean = fitting.linear_regression(t_c, v_clean)
fit_fault = fitting.linear_regression(t_c, v_faulty)

print(f"Clean dataset  : slope = {fit_clean['slope']:.5f} mV/degC, intercept = {fit_clean['intercept']:+.4f} mV, R^2 = {fit_clean['r2']:.5f}")
print(f"Single outlier : slope = {fit_fault['slope']:.5f} mV/degC, intercept = {fit_fault['intercept']:+.4f} mV, R^2 = {fit_fault['r2']:.5f}")

assert fit_fault["r2"] < 0.65
assert abs(fit_fault["slope"] - fit_clean["slope"]) / fit_clean["slope"] > 0.25

# %% [markdown]
# ### What the Numbers Mean in Practice
# One corrupted point out of 11 dragged $R^2$ from `0.99986` down to `0.552` and shifted the sensitivity from `0.04122 mV/degC` to `0.02702 mV/degC`. Always inspect a scatter + residual plot before accepting calibrated slopes; when outliers cannot be removed at the hardware source, `scipy.optimize.least_squares(..., loss="soft_l1")` reduces outlier leverage.
#
# ---
#
# ## Exercise 6.3 [Extend]: Arrhenius Activation Energy — Log-Linear vs. Direct Nonlinear `curve_fit`
#
# ### Goal and Physical Trade-Off of Log-Linearization
# Taking the natural logarithm of the Arrhenius rate law $k(T) = A \exp[-E_a / (R T)]$ yields a straight line in $x = 1 / T$ and $y = \ln k$:
#
# $$\ln k = \ln A - \frac{E_a}{R}\left(\frac{1}{T}\right).$$
#
# That transformation provides a convenient algebraic initial guess $(A_{\text{lin}}, E_{a,\text{lin}})$ without guessing orders of magnitude. However, minimizing $\sum (\ln k_i - \ln \hat{k} _i)^2$ minimizes **relative** percentage errors (giving equal weight to $k = 0.018\ \text{s}^{-1}$ at $300\ \text{K}$ and $k = 0.995\ \text{s}^{-1}$ at $340\ \text{K}$ ), whereas direct nonlinear least squares (`scipy.optimize.curve_fit`) minimizes $\sum (k_i - \hat{k} _i)^2$ in original rate units ( $\text{s}^{-2}$ ). Passing the log-linear result as `p0=[A_lin, Ea_lin]` gives `curve_fit` rapid, trouble-free convergence.

# %%
R_GAS = 8.314462618
T_k = np.array([300.0, 310.0, 320.0, 330.0, 340.0])
k_s = np.array([0.018, 0.056, 0.158, 0.412, 0.995])

# 1. Linearized ln(k) vs 1 / T
lin_arr = fitting.linear_regression(1.0 / T_k, np.log(k_s))
Ea_lin = -lin_arr["slope"] * R_GAS
A_lin = float(np.exp(lin_arr["intercept"]))

# 2. Direct nonlinear least squares on k(T) using linearized parameters as initial guess
arrhenius = lambda T, A, Ea: A * np.exp(-Ea / (R_GAS * T))
popt_nl, _ = curve_fit(arrhenius, T_k, k_s, p0=[A_lin, Ea_lin])
A_nl, Ea_nl = float(popt_nl[0]), float(popt_nl[1])

sse_lin = float(np.sum((k_s - arrhenius(T_k, A_lin, Ea_lin)) ** 2))
sse_nl = float(np.sum((k_s - arrhenius(T_k, A_nl, Ea_nl)) ** 2))

print(f"Log-linear fit : Ea = {Ea_lin / 1000:.2f} kJ/mol, A = {A_lin:.3e} 1/s (k-space SSE = {sse_lin:.3e})")
print(f"curve_fit (NL) : Ea = {Ea_nl / 1000:.2f} kJ/mol, A = {A_nl:.3e} 1/s (k-space SSE = {sse_nl:.3e})")

assert sse_nl <= sse_lin + 1e-15
assert 80.0e3 < Ea_nl < 90.0e3

fig, axes = figure(1, 2)
axes[0].plot(t_c, v_faulty, "o", color=COLORS["crimson"], ms=5, label="Data with $200\\ ^\\circ\\mathrm{C}$ fault")
axes[0].plot(t_c, fit_clean["y_fit"], "-", color=COLORS["cobalt"], lw=1.7, label="Clean fit")
axes[0].plot(t_c, fit_fault["y_fit"], "--", color=COLORS["crimson"], lw=1.7, label="Pulled outlier fit")
axes[0].set_xlabel("Temperature $T$ ($^\\circ\\mathrm{C}$)")
axes[0].set_ylabel("Voltage $V$ (mV)")
axes[0].legend(loc="upper left", fontsize=7.8)
panel_label(axes[0], "(a)", "One endpoint outlier tilts the line")

T_smooth = np.linspace(298.0, 342.0, 200)
axes[1].plot(T_k, k_s, "o", color=COLORS["navy"], ms=5.5, label="Measured $k(T)$")
axes[1].plot(T_smooth, arrhenius(T_smooth, A_lin, Ea_lin), "--", color=COLORS["amber"], lw=1.5, label="Log-linear starting fit")
axes[1].plot(T_smooth, arrhenius(T_smooth, A_nl, Ea_nl), "-", color=COLORS["teal"], lw=1.7, label="Direct nonlinear curve_fit")
axes[1].set_xlabel("Temperature $T$ (K)")
axes[1].set_ylabel("Rate constant $k$ ($\\mathrm{s^{-1}}$)")
axes[1].legend(loc="upper left", fontsize=7.8)
panel_label(axes[1], "(b)", "Arrhenius rate-law parameter estimation")

show_figure(fig, "solution_06")

# %% [markdown]
# **Figure S6.1.** (a) Effect of a single loose-wire reading at $200\ ^\circ\text{C}$, tilting the least-squares calibration line because squaring weights large errors heavily. (b) Arrhenius rate curve $k(T)$ comparing log-linear initialization against direct nonlinear `scipy.optimize.curve_fit`.
#
# ### How to Read Figure S6.1
# - **Panel (a):** Notice how the dashed red line pivots around the middle temperatures: the intercept jumps artificially upward to $+0.81\ \text{mV}$ (from $-0.04\ \text{mV}$ ) to compensate for the dragged-down right endpoint.
# - **Panel (b):** Log-linear initialization estimates $E_a = 85.07\ \text{kJ/mol}$, while direct nonlinear `curve_fit` refines it to $E_a = 82.89\ \text{kJ/mol}$ and cuts the $k$ space sum of squared errors by $27\times$ (`4.75e-04` down to `1.77e-05`) at the high-rate $330\text{--}340\ \text{K}$ points.
# - **Key Takeaway:** Using a linearized least-squares fit to compute `p0` for `scipy.optimize.curve_fit` combines guaranteed starting guesses with unbiased nonlinear residuals.
