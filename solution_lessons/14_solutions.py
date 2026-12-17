# %% [markdown]
# # Worked Solutions — Lesson 14: 1D Transient Heat Conduction and What Comes Next
#
# **Companion Lesson:** [Lesson 14 — 1D Transient Heat Conduction and What Comes Next](../notebooks/14_transient_heat_rod_and_next_steps.ipynb) | **Exercises Covered:** 14.1 [Verify], 14.2 [Diagnose], 14.3 [Extend]
#
# These worked solutions trace two explicit FTCS neighbor-averaging steps by hand on a quenched rod, test the sharp Fourier stability cliff across $r = \alpha \Delta t / \Delta x^2 = 0.50$, and connect directly to Method-of-Lines PDE integration using SciPy's stiff implicit solver `solve_ivp(..., method="BDF")`.
#
# ---
#
# ## Exercise 14.1 [Verify]: Two Hand FTCS Steps on a Quenched Uniform Rod ( $N_x = 4$, $r = 0.25$ )
#
# ### Goal and Hand Neighbor-Averaging Trace
# When a hot rod initially at $100\ ^\circ\text{C}$ has both ends suddenly quenched in $0\ ^\circ\text{C}$ ice water on a 4-panel grid ( $x_0, \ldots, x_4$ ), the initial nodal profile (with Dirichlet boundaries enforced at $i = 0$ and $i = 4$ ) is $T^0 = [0,\ 100,\ 100,\ 100,\ 0]\ ^\circ\text{C}$. At Fourier mesh number $r = \alpha \Delta t / \Delta x^2 = 0.25$, the FTCS update
#
# $$T_i^{n+1} = r T_{i-1}^n + (1 - 2 r) T_i^n + r T_{i+1}^n = 0.25 T_{i-1}^n + 0.50 T_i^n + 0.25 T_{i+1}^n$$
#
# is a positive weighted average with weights $(1/4,\ 1/2,\ 1/4)$ summing to $1$:
#
# 1. **Step 1** ( $n = 0 \to 1$  ):
#    - $T_1^1 = 0.25(0) + 0.50(100) + 0.25(100) = 75.0\ ^\circ\text{C}$.
#    - $T_2^1 = 0.25(100) + 0.50(100) + 0.25(100) = 100.0\ ^\circ\text{C}$ (the cold boundary wave has not reached the center yet).
#    - $T_3^1 = 0.25(100) + 0.50(100) + 0.25(0) = 75.0\ ^\circ\text{C} \implies T^1 = [0,\ 75.0,\ 100.0,\ 75.0,\ 0]$.
# 2. **Step 2** ( $n = 1 \to 2$  ):
#    - $T_1^2 = 0.25(0) + 0.50(75.0) + 0.25(100.0) = 62.5\ ^\circ\text{C}$.
#    - $T_2^2 = 0.25(75.0) + 0.50(100.0) + 0.25(75.0) = 87.5\ ^\circ\text{C}$.
#    - $T_3^2 = 62.5\ ^\circ\text{C}$ by left-right symmetry $\implies T^2 = [0,\ 62.5,\ 87.5,\ 62.5,\ 0]$.

# %%
import math
from scipy.integrate import solve_ivp

from nm101 import odes

ALPHA, L_ROD = 4.0e-6, 0.20
dx4 = L_ROD / 4
dt4 = 0.25 * (dx4**2) / ALPHA

rod4 = odes.heat_rod_ftcs(ALPHA, L_ROD, nx=4, dt=dt4, n_steps=2, t_left=0.0, t_right=0.0, t_init=100.0)
print("Step 0:", rod4["T"][0])
print("Step 1:", rod4["T"][1])
print("Step 2:", rod4["T"][2])

assert np.allclose(rod4["T"][1], [0.0, 75.0, 100.0, 75.0, 0.0])
assert np.allclose(rod4["T"][2], [0.0, 62.5, 87.5, 62.5, 0.0])

# %% [markdown]
# ### What the Numbers Mean in Practice
# Notice the **discrete maximum principle** in action: because all three weights $(r,\ 1 - 2 r,\ r)$ are non-negative whenever $r \le 0.50$, no interior node can ever become hotter than its hottest neighbor ( $100\ ^\circ\text{C}$ ) or colder than its coldest neighbor ( $0\ ^\circ\text{C}$ ).
#
# ---
#
# ## Exercise 14.2 [Diagnose]: Sharp Stability Threshold Right Across $r = 0.50$
#
# ### Goal and Sawtooth Mode Diagnosis
# What happens to the shortest grid-scale sawtooth ripple $\sin(19\pi x / L)$ on an $N_x = 20$ mesh (`dx = 0.01 m`) when $r$ inches across $0.50$? Substituting the $k = 19$ discrete Fourier mode $\sin(19\pi i / N_x)$ into the FTCS update gives the exact amplification factor
#
# $$G_{19}(r) = 1 - 4 r \sin^2\left(\frac{19\pi}{40}\right) \approx 1 - 3.9754 r \quad (\to 1 - 4 r \text{ as } N_x \to \infty).$$
#
# - At $r = 0.50$, $\lvert G_{19}\rvert = 0.9877 \leq 1.00$ (just inside the finite-grid stability threshold $r_{\text{crit}} = [4\sin^2(19\pi / 40)]^{-1} \approx 0.5031$, so the $10^{-2}\ ^\circ\text{C}$ ripple damps out).
# - At $r = 0.51$, $\lvert G_{19}\rvert = 1.0274 > 1$, so the $10^{-2}\ ^\circ\text{C}$ sawtooth ripple amplifies $25.7\times$ to $0.257\ ^\circ\text{C}$ over 120 steps (and continues growing exponentially for longer runs); at $r = 0.55$, $\lvert G_{19}\rvert = 1.1865$, exploding by $1.1865^{120} \approx 8.4 \times 10^8$ to $8.13 \times 10^6\ ^\circ\text{C}$ within 120 steps.

# %%
nx_test = 20
dx_test = L_ROD / nx_test
init_clean = lambda x: 100.0 * math.sin(math.pi * x / L_ROD)
init_p = lambda x: 100.0 * math.sin(math.pi * x / L_ROD) + 1e-2 * math.sin(19.0 * math.pi * x / L_ROD)

r_values = [0.40, 0.48, 0.50, 0.51, 0.55]
peaks = []
ripples = []
r_rows = []
for r_val in r_values:
    dt_val = r_val * (dx_test**2) / ALPHA
    sim = odes.heat_rod_ftcs(ALPHA, L_ROD, nx=nx_test, dt=dt_val, n_steps=120, t_left=0.0, t_right=0.0, t_init=init_p)
    sim_clean = odes.heat_rod_ftcs(ALPHA, L_ROD, nx=nx_test, dt=dt_val, n_steps=120, t_left=0.0, t_right=0.0, t_init=init_clean)
    peak = float(np.max(np.abs(sim["T"][-1])))
    ripple = float(np.max(np.abs(sim["T"][-1] - sim_clean["T"][-1])))
    peaks.append(peak)
    ripples.append(ripple)
    r_rows.append([f"{r_val:.2f}", f"{dt_val:.2f}", f"{peak:.3f}", f"{ripple:.3e}"])

print_table(r_rows, ["Fourier r", "dt (s)", "Max |T| (degC)", "Sawtooth |dT_19| (degC)"])
assert all(p < 100.0 for r_v, p in zip(r_values, peaks) if r_v <= 0.50)
assert ripples[3] > 20.0 * 1e-2  # r = 0.51 already amplifies the 1e-2 ripple > 25x
assert peaks[-1] > 1.0e6

# %% [markdown]
# ### What the Numbers Mean in Practice
# Look at both columns across $r = 0.50 \to 0.55$: at $r = 0.50$, the rod cools smoothly to `22.612 degC` while the $10^{-2}\ ^\circ\text{C}$ sawtooth perturbation decays to `2.20e-03 degC`; at $r = 0.51$ the sawtooth mode has already amplified $25\times$ to `2.50e-01 degC`, and by $r = 0.55$ it reaches `8.13e+06 degC`. Because $r = \alpha \Delta t / \Delta x^2$ has $\Delta x^2$ in the denominator, halving $\Delta x$ forces an explicit solver to cut $\Delta t$ by $4\times$.
#
# ---
#
# ## Exercise 14.3 [Extend]: Method of Lines with `scipy.integrate.solve_ivp(..., method="BDF")`
#
# ### Goal and Method-of-Lines Formulation
# How do production engineering codes avoid the $\Delta t \le \Delta x^2 / (2\alpha)$ explicit time-step penalty on fine meshes? Using the **Method of Lines (MOL)**:
#
# 1. Replace only the **spatial** derivative $\partial^2 T / \partial x^2$ with central differences $(T_{i-1} - 2 T_i + T_{i+1}) / \Delta x^2$, turning the PDE into a system of $N_x - 1 = 19$ coupled first-order ODEs in time $\mathrm{d}\mathbf{T} _{\text{int}} / \mathrm{d}t = \mathbf{f}(t, \mathbf{T} _{\text{int}})$.
# 2. Hand that vector ODE directly to SciPy's stiff implicit integrator `solve_ivp(..., method="BDF")`, which solves sparse linear systems internally (using the Lesson 04/13 ideas) so it can take arbitrarily large, stable time steps as the rod cools smoothly.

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
print(
    f"Max |Method-of-Lines BDF - FTCS (r={ftcs_sol['fourier_r']:.3f})| at t = 600 s = {max_diff_mol:.4f} degC"
)
assert max_diff_mol < 0.10

fig, axes = figure(1, 2)
axes[0].semilogy(r_values, peaks, "o-", color=COLORS["crimson"], ms=5.5, lw=1.7, label="Max $|T|$")
axes[0].semilogy(r_values, ripples, "s--", color=COLORS["cobalt"], ms=4.8, lw=1.5, label="Sawtooth ripple $|\\delta T_{19}|$")
axes[0].axvline(0.50, color=COLORS["navy"], ls=":", lw=1.2, label="Stability limit $r = 0.50$")
axes[0].set_xlabel("Mesh Fourier number $r = \\alpha \\Delta t / \\Delta x^2$")
axes[0].set_ylabel("Amplitude after 120 steps ($^\\circ\\mathrm{C}$)")
axes[0].legend(loc="upper left", fontsize=7.5)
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
# **Figure S14.1.** (a) Sharp transition across the explicit diffusion limit $r = 0.50$: all runs with $r \le 0.50$ cool boundedly while $r > 0.50$ amplifies grid-scale oscillations exponentially. (b) Quenched steel-rod profiles at $t = 150\ \text{s}$ and $600\ \text{s}$ showing agreement between explicit FTCS ( $r = 0.125$ ) and Method-of-Lines `scipy.integrate.solve_ivp(..., method="BDF")`.
#
# ### How to Read Figure S14.1
# - **Panel (a):** Look at the dashed blue sawtooth-ripple curve: below $r = 0.50$ the $10^{-2}\ ^\circ\text{C}$ grid ripple decays harmlessly toward $10^{-16}\ ^\circ\text{C}$, whereas crossing past $r \approx 0.503$ sends the ripple upward exponentially (`0.25 degC` at `r = 0.51` and `8.13e+06 degC` at `r = 0.55`).
# - **Panel (b):** Notice how the initial flat-top $100\ ^\circ\text{C}$ profile rounds quickly into a smooth half-sine fundamental mode $\sin(\pi x / L)$, with explicit FTCS (`r = 0.125`) and implicit SciPy `BDF` agreeing within `0.0567 degC`.
# - **Key Takeaway:** You have now connected every building block of `numerical-methods-101` — floating-point hygiene, linear systems, finite differences, and time-stepping — and are ready for implicit Crank-Nicolson, Newton-Krylov, and spectral methods in `engnumeric`.
