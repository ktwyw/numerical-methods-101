# %% [markdown]
# # Worked Solutions — Lesson 06: Straight-Line and Quadratic Least-Squares Fitting
#
# Complete step-by-step solutions to Exercises 6.1–6.3.
#
# ## Exercise 6.1 [Verify]: Five-Point Spring Compliance Calibration
#
# Means: $\bar{F} = 6.0\ \text{N}$, $\bar{x} = (4.1 + 7.9 + 12.2 + 15.8 + 20.1)/5 = 12.02\ \text{mm}$.
# Deviations $F - \bar{F} = [-4, -2, 0, +2, +4] \implies S_{FF} = 16 + 4 + 0 + 4 + 16 = 40\ \text{N}^2$.
# $S_{Fx} = (-4)(-7.92) + (-2)(-4.12) + 0 + 2(3.78) + 4(8.08) = 31.68 + 8.24 + 7.56 + 32.32 = 79.80\ \text{N}\cdot\text{mm}$.
# Slope $a_1 = 79.80 / 40 = 1.995\ \text{mm/N}$, intercept $a_0 = 12.02 - 1.995(6.0) = 0.050\ \text{mm}$.

# %%
from scipy.optimize import curve_fit
from scipy.stats import linregress

from nm101 import datasets, fitting

F_n = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
x_mm = np.array([4.1, 7.9, 12.2, 15.8, 20.1])

sp_nm = fitting.linear_regression(F_n, x_mm)
sp_sc = linregress(F_n, x_mm)
print(f"Hand: slope = 1.9950 mm/N, intercept = 0.0500 mm | nm101: {sp_nm['slope']:.4f}, {sp_nm['intercept']:.4f} (R^2 = {sp_nm['r2']:.6f})")

assert abs(sp_nm["slope"] - 1.995) < 1e-14 and abs(sp_nm["intercept"] - 0.05) < 1e-14
assert abs(sp_nm["slope"] - sp_sc.slope) < 1e-14

# %% [markdown]
# ## Exercise 6.2 [Diagnose]: Leverage of a Single Faulty Thermocouple Outlier

# %%
cal = datasets.load("thermocouple_calibration.csv")
t_c = cal["temp_C"].copy()
v_clean = cal["voltage_mV"].copy()
v_faulty = v_clean.copy()
v_faulty[-1] = 2.00  # loose-wire drop at 200 degC

fit_clean = fitting.linear_regression(t_c, v_clean)
fit_fault = fitting.linear_regression(t_c, v_faulty)

print(f"Clean dataset  : slope = {fit_clean['slope']:.5f} mV/degC, R^2 = {fit_clean['r2']:.5f}")
print(f"Single outlier : slope = {fit_fault['slope']:.5f} mV/degC, R^2 = {fit_fault['r2']:.5f}")

assert fit_fault["r2"] < 0.65
assert abs(fit_fault["slope"] - fit_clean["slope"]) / fit_clean["slope"] > 0.25

# %% [markdown]
# ## Exercise 6.3 [Extend]: Arrhenius Activation Energy — Log-Linear vs. Direct Nonlinear `curve_fit`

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
axes[1].plot(T_smooth, arrhenius(T_smooth, A_nl, Ea_nl), "-", color=COLORS["teal"], lw=1.7, label="Direct nonlinear `curve_fit`")
axes[1].set_xlabel("Temperature $T$ (K)")
axes[1].set_ylabel("Rate constant $k$ ($\\mathrm{s^{-1}}$)")
axes[1].legend(loc="upper left", fontsize=7.8)
panel_label(axes[1], "(b)", "Arrhenius rate-law parameter estimation")

show_figure(fig, "solution_06")

# %% [markdown]
# **Figure S6.1.** (a) Effect of a single loose-wire reading at $200\ ^\circ\text{C}$, tilting the
# least-squares calibration line because squaring weights large errors heavily. (b) Arrhenius rate
# curve $k(T)$ comparing log-linear initialization against direct nonlinear `scipy.optimize.curve_fit`.
