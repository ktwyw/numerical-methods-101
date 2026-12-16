# %% [markdown]
# # Worked Solutions — Lesson 13: 1D Boundary-Value Problems by Finite Differences
#
# Complete step-by-step solutions to Exercises 13.1–13.3.
#
# ## Exercise 13.1 [Verify]: Prescribed-Tip Cooling Fin (`T(0) = 100`, `T(L) = 40` $^\circ\text{C}$ )
#
# For $N = 2$ ( $\Delta x = 0.05\ \text{m}$, $m = 10\ \text{m}^{-1} \implies (m\Delta x)^2 = 0.25$ ):
# Single interior equation at $x_1 = 0.05\ \text{m}$:
# $-T_0 + (2 + 0.25) T_1 - T_2 = 0.25(25.0) \implies 2.25 T_1 = 6.25 + 100.0 + 40.0 = 146.25 \implies T_1 = 65.0000\ ^\circ\text{C}$.

# %%
import math
from scipy.integrate import solve_bvp

from nm101 import odes

fin_2 = odes.pin_fin_bvp(0.10, 2, 10.0, t_base=100.0, t_ambient=25.0, t_tip=40.0)
print(f"2-panel midpoint T_1 = {fin_2['T'][1]:.6f} degC (hand = 65.000000)")
assert abs(fin_2["T"][1] - 65.0) < 1e-13

fin_40 = odes.pin_fin_bvp(0.10, 40, 10.0, t_base=100.0, t_ambient=25.0, t_tip=40.0)
rhs_fn = lambda x, y: np.vstack([y[1], 100.0 * (y[0] - 25.0)])
bc_fn = lambda ya, yb: np.array([ya[0] - 100.0, yb[0] - 40.0])
xg = fin_40["x"]
sp_res = solve_bvp(rhs_fn, bc_fn, xg, np.vstack([np.linspace(100.0, 40.0, len(xg)), np.zeros_like(xg)]), tol=1e-9)

diff_40 = float(np.max(np.abs(fin_40["T"] - sp_res.sol(xg)[0])))
print(f"40-panel max |nm101 - solve_bvp| = {diff_40:.3e} degC")
assert diff_40 < 2e-3

# %% [markdown]
# ## Exercise 13.2 [Diagnose]: First-Order Tip Formula $T_N = T_{N-1}$ Degrades Accuracy to $\mathcal{O}(\Delta x)$

# %%
L_F = 0.10
M_F = math.sqrt(160.0)
tip_exact = 25.0 + 75.0 / math.cosh(M_F * L_F)


def naive_first_order_tip_fin(n_int: int) -> float:
    dx = L_F / n_int
    mdx2 = (M_F * dx) ** 2
    lower = -np.ones(n_int - 1, dtype=float)  # last row uses -1*T_{N-1} + 1*T_N = 0 instead of ghost node
    diag = np.full(n_int, 2.0 + mdx2, dtype=float)
    diag[-1] = 1.0
    upper = -np.ones(n_int - 1, dtype=float)
    rhs = np.full(n_int, mdx2 * 25.0, dtype=float)
    rhs[0] += 100.0
    rhs[-1] = 0.0
    return float(odes.tridiagonal_solve(lower, diag, upper, rhs)[-1])


ns_check = [10, 20, 40, 80]
err_naive = [abs(naive_first_order_tip_fin(n) - tip_exact) for n in ns_check]
err_ghost = [abs(odes.pin_fin_bvp(L_F, n, M_F, 100.0, 25.0)["T"][-1] - tip_exact) for n in ns_check]

print("Naive T_N=T_{N-1} tip errors :", [f"{e:.3e}" for e in err_naive], f"(ratio = {err_naive[-2]/err_naive[-1]:.2f}x)")
print("Ghost T_{N+1}=T_{N-1} errors :", [f"{e:.3e}" for e in err_ghost], f"(ratio = {err_ghost[-2]/err_ghost[-1]:.2f}x)")

assert 1.9 < (err_naive[-2] / err_naive[-1]) < 2.2
assert 3.9 < (err_ghost[-2] / err_ghost[-1]) < 4.1

# %% [markdown]
# ## Exercise 13.3 [Extend]: Simply Supported Steel Beam Deflection $\mathrm{d}^2 u / \mathrm{d}x^2 = -M(x)/(E I)$

# %%
L_BEAM, EI, W_LOAD = 4.0, 2.0e5, 3000.0
N_BEAM = 40
dx_b = L_BEAM / N_BEAM
x_beam = np.linspace(0.0, L_BEAM, N_BEAM + 1)
x_int = x_beam[1:-1]
M_int = 0.5 * W_LOAD * x_int * (L_BEAM - x_int)

# With upward deflection u (negative for downward sag), Euler-Bernoulli curvature satisfies d^2 u / dx^2 = +M(x) / (E I):
# (u_{i-1} - 2 u_i + u_{i+1}) / dx^2 = +M_i / (E I)  =>  u_{i-1} - 2 u_i + u_{i+1} = (dx^2 / (E I)) * M_i.
m_int = len(x_int)
u_int = odes.tridiagonal_solve(
    np.ones(m_int - 1),
    np.full(m_int, -2.0),
    np.ones(m_int - 1),
    (dx_b * dx_b / EI) * M_int,
)
u_num = np.r_[0.0, u_int, 0.0]
u_exact = -(W_LOAD * x_beam / (24.0 * EI)) * (L_BEAM**3 - 2.0 * L_BEAM * (x_beam**2) + x_beam**3)

mid_sag = u_num[N_BEAM // 2]
exact_mid_sag = -5.0 * W_LOAD * (L_BEAM**4) / (384.0 * EI)
print(f"Midspan deflection u(L/2): FD = {mid_sag * 1000:.3f} mm, exact formula = {exact_mid_sag * 1000:.3f} mm")
assert abs(mid_sag - exact_mid_sag) < 2e-4

fig, axes = figure(1, 2)
axes[0].loglog(ns_check, err_naive, "o--", color=COLORS["crimson"], lw=1.6, label="First-order $T_N = T_{N-1}$ ($\\propto N^{-1}$)")
axes[0].loglog(ns_check, err_ghost, "s-", color=COLORS["cobalt"], lw=1.7, label="Ghost node $T_{N+1} = T_{N-1}$ ($\\propto N^{-2}$)")
axes[0].set_xlabel("Grid intervals $N$")
axes[0].set_ylabel("Tip temperature error ($^\\circ\\mathrm{C}$)")
axes[0].legend(loc="lower left", fontsize=7.5)
panel_label(axes[0], "(a)", "Boundary accuracy controls global BVP order")

axes[1].plot(x_beam, u_exact * 1000, "-", color=COLORS["navy"], lw=2.0, label="Exact Euler-Bernoulli curve")
axes[1].plot(x_beam[::2], u_num[::2] * 1000, "o", color=COLORS["teal"], ms=4.5, label="Tridiagonal FD ($N = 40$)")
axes[1].set_xlabel("Position along span $x$ (m)")
axes[1].set_ylabel("Vertical deflection $u(x)$ (mm)")
axes[1].legend(loc="lower center")
panel_label(axes[1], "(b)", f"Simply supported beam sag ({mid_sag*1000:.1f} mm)")

show_figure(fig, "solution_13")

# %% [markdown]
# **Figure S13.1.** (a) Tip error scaling comparing naive one-sided $T_N = T_{N-1}$ ( $\mathcal{O}(N^{-1})$ )
# against centered ghost-node symmetry $T_{N+1} = T_{N-1}$ ( $\mathcal{O}(N^{-2})$ ). (b) Elastic deflection
# curve of a $4\ \text{m}$ simply supported steel beam reaching $-50.0\ \text{mm}$ at midspan.
