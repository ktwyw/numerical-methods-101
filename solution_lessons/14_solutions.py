# %% [markdown]
# # Worked Solutions — Lesson 14: 1D Transient Heat Conduction and What Comes Next
#
# Complete step-by-step solutions to Exercises 14.1–14.3.
#
# ## Exercise 14.1 [Verify]: Two Hand FTCS Steps on a Quenched Uniform Rod ( $N_x = 4$, $r = 0.25$ )
#
# Starting from $T^0 = [0, 100, 100, 100, 0]$ with $T_i^{n+1} = 0.25 T_{i-1}^n + 0.50 T_i^n + 0.25 T_{i+1}^n$:
# - **Step 1:** $T_1^1 = 0.25(0) + 0.50(100) + 0.25(100) = 75.0$,
#   $T_2^1 = 0.25(100) + 0.50(100) + 0.25(100) = 100.0$, $T_3^1 = 75.0 \implies [0, 75, 100, 75, 0]$.
# - **Step 2:** $T_1^2 = 0.25(0) + 0.50(75) + 0.25(100) = 62.5$,
#   $T_2^2 = 0.25(75) + 0.50(100) + 0.25(75) = 87.5$, $T_3^2 = 62.5 \implies [0, 62.5, 87.5, 62.5, 0]$.

# %%
import math
from scipy.integrate import solve_ivp

from nm101 import odes

ALPHA, L_ROD = 4.0e-6, 0.20
dx4 = L_ROD / 4
dt4 = 0.25 * (dx4**2) / ALPHA

rod4 = odes.heat_rod_ftcs(ALPHA, L_ROD, nx=4, dt=dt4, n_steps=2, t_left=0.0, t_right=0.0, t_init=100.0)
print("Step 1:", rod4["T"][1])
print("Step 2:", rod4["T"][2])

assert np.allclose(rod4["T"][1], [0.0, 75.0, 100.0, 75.0, 0.0])
assert np.allclose(rod4["T"][2], [0.0, 62.5, 87.5, 62.5, 0.0])

# %% [markdown]
# ## Exercise 14.2 [Diagnose]: Sharp Stability Threshold Right Across $r = 0.50$

# %%
nx_test = 20
dx_test = L_ROD / nx_test
init_p = lambda x: 100.0 * math.sin(math.pi * x / L_ROD) + 1e-2 * math.sin(19.0 * math.pi * x / L_ROD)

r_values = [0.40, 0.48, 0.50, 0.51, 0.55]
peaks = []
r_rows = []
for r_val in r_values:
    dt_val = r_val * (dx_test**2) / ALPHA
    sim = odes.heat_rod_ftcs(ALPHA, L_ROD, nx=nx_test, dt=dt_val, n_steps=120, t_left=0.0, t_right=0.0, t_init=init_p)
    peak = float(np.max(np.abs(sim["T"][-1])))
    peaks.append(peak)
    r_rows.append([f"{r_val:.2f}", f"{dt_val:.2f}", f"{peak:.3f}"])

print_table(r_rows, ["Fourier r", "dt (s)", "Max |T| after 120 steps (degC)"])
assert all(p < 100.0 for r_v, p in zip(r_values, peaks) if r_v <= 0.50)
assert peaks[-1] > 1.0e4

# %% [markdown]
# ## Exercise 14.3 [Extend]: Method of Lines with `scipy.integrate.solve_ivp(..., method="BDF")`

# %%
nx_mol = 20
dx_mol = L_ROD / nx_mol


def mol_rhs(t: float, T_int: np.ndarray) -> np.ndarray:
    """Right-hand side for the 19 interior temperatures with T_0 = T_{20} = 0."""
    n_int = len(T_int)
    dTdt = np.zeros(n_int, dtype=float)
    for i in range(n_int):
        t_left = 0.0 if i == 0 else T_int[i - 1]
        t_right = 0.0 if i == n_int - 1 else T_int[i + 1]
        dTdt[i] = ALPHA * (t_left - 2.0 * T_int[i] + t_right) / (dx_mol * dx_mol)
    return dTdt


T0_int = np.full(nx_mol - 1, 100.0)
mol_sol = solve_ivp(mol_rhs, (0.0, 600.0), T0_int, method="BDF", t_eval=[150.0, 600.0], rtol=1e-8, atol=1e-10)
ftcs_sol = odes.heat_rod_ftcs(ALPHA, L_ROD, nx=nx_mol, dt=3.125, n_steps=192, t_left=0.0, t_right=0.0, t_init=100.0)

T_mol_600 = np.r_[0.0, mol_sol.y[:, -1], 0.0]
T_ftcs_600 = ftcs_sol["T"][-1]
max_diff_mol = float(np.max(np.abs(T_mol_600 - T_ftcs_600)))
print(f"Max |Method-of-Lines BDF - FTCS (r=0.125)| at t = 600 s = {max_diff_mol:.4f} degC")
assert max_diff_mol < 0.10

fig, axes = figure(1, 2)
axes[0].semilogy(r_values, peaks, "o-", color=COLORS["crimson"], ms=5.5, lw=1.7)
axes[0].axvline(0.50, color=COLORS["navy"], ls="--", lw=1.2, label="Stability limit $r = 0.50$")
axes[0].set_xlabel("Mesh Fourier number $r = \\alpha \\Delta t / \\Delta x^2$")
axes[0].set_ylabel("Max $|T|$ after 120 steps ($^\\circ\\mathrm{C}$)")
axes[0].legend(loc="upper left")
panel_label(axes[0], "(a)", "Sharp stability cliff at $r = 0.50$")

T_mol_150 = np.r_[0.0, mol_sol.y[:, 0], 0.0]
axes[1].plot(ftcs_sol["x"] * 100, ftcs_sol["T"][48], "-", color=COLORS["amber"], lw=1.7, label="FTCS $t = 150$ s")
axes[1].plot(ftcs_sol["x"][::2] * 100, T_mol_150[::2], "o", color=COLORS["navy"], ms=4.2, label="SciPy BDF $t = 150$ s")
axes[1].plot(ftcs_sol["x"] * 100, T_ftcs_600, "-", color=COLORS["cobalt"], lw=1.8, label="FTCS $t = 600$ s")
axes[1].plot(ftcs_sol["x"][::2] * 100, T_mol_600[::2], "s", color=COLORS["teal"], ms=4.2, label="SciPy BDF $t = 600$ s")
axes[1].set_xlabel("Position along rod $x$ (cm)")
axes[1].set_ylabel("Temperature $T(x, t)$ ($^\\circ\\mathrm{C}$)")
axes[1].legend(loc="lower center", fontsize=7.5)
panel_label(axes[1], "(b)", "Quenched rod: FTCS vs. Method-of-Lines BDF")

show_figure(fig, "solution_14")

# %% [markdown]
# **Figure S14.1.** (a) Sharp transition across the explicit diffusion limit $r = 0.50$: all runs with
# $r \le 0.50$ cool boundedly while $r > 0.50$ amplifies grid-scale oscillations exponentially.
# (b) Quenched steel-rod profiles at $t = 150\ \text{s}$ and $600\ \text{s}$ showing agreement between
# explicit FTCS ( $r = 0.25$ ) and Method-of-Lines `scipy.integrate.solve_ivp(..., method="BDF")`.
