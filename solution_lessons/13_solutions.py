# %% [markdown]
# # Worked Solutions — Lesson 13: 1D Boundary-Value Problems by Finite Differences
#
# **Companion Lesson:** [Lesson 13 — 1D Boundary-Value Problems by Finite Differences](../notebooks/13_finite_difference_boundary_value_problems.ipynb) | **Exercises Covered:** 13.1 [Verify], 13.2 [Diagnose], 13.3 [Extend]
#
# These worked solutions solve a 2-panel prescribed-tip cooling fin in a single hand equation, diagnose how replacing the centered ghost-node tip condition with a naive first-order $T_N = T_{N-1}$ rule spoils global $\mathcal{O}(\Delta x^2)$ accuracy across the entire fin, and reuse `tridiagonal_solve` to compute the elastic sag of a simply supported steel beam.
#
# ---
#
# ## Exercise 13.1 [Verify]: Prescribed-Tip Cooling Fin ( $T(0) = 100\ ^\circ\text{C}$, $T(L) = 40\ ^\circ\text{C}$ )
#
# ### Goal and Single-Node Hand Calculation
# On a fin of length $L = 0.10\ \text{m}$ with $m = 10\ \text{m}^{-1}$, $T_b = 100\ ^\circ\text{C}$, $T_{\infty} = 25\ ^\circ\text{C}$, and prescribed tip temperature $T(L) = 40\ ^\circ\text{C}$, choosing $N = 2$ intervals ( $\Delta x = 0.05\ \text{m}$ ) leaves just **one** unknown midpoint temperature $T_1$ at $x_1 = 0.05\ \text{m}$. Substituting $(m\Delta x)^2 = (10 \times 0.05)^2 = 0.25$ into the centered fin balance $-T_{i-1} + \bigl[2 + (m\Delta x)^2\bigr] T_i - T_{i+1} = (m\Delta x)^2 T_{\infty}$ at $i = 1$:
#
# $$(2 + 0.25) T_1 - T_0 - T_2 = 0.25(25.0) \implies 2.25 T_1 = 6.25 + 100.0 + 40.0 = 146.25 \implies T_1 = \frac{146.25}{2.25} = 65.0000\ ^\circ\text{C}.$$
#
# Notice the physical interpretation: without side convection ( $m = 0$ ), linear conduction between $100\ ^\circ\text{C}$ and $40\ ^\circ\text{C}$ would put the midpoint at $(100 + 40)/2 = 70.0\ ^\circ\text{C}$; side heat loss into $25\ ^\circ\text{C}$ air pulls the midpoint down by $5.0\ ^\circ\text{C}$ to $65.0\ ^\circ\text{C}$.

# %%
import math
from scipy.integrate import solve_bvp

from nm101 import calculus, odes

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
# ### What the Numbers Mean in Practice
# Refining from $N = 2$ to $N = 40$ tridiagonal equations brings our finite-difference solution within `2.44e-04 degC` of SciPy's collocation solver `solve_bvp` across the entire fin.
#
# ---
#
# ## Exercise 13.2 [Diagnose]: First-Order Tip Formula $T_N = T_{N-1}$ Degrades Accuracy to $\mathcal{O}(\Delta x)$
#
# ### Goal and Boundary-Truncation Diagnosis
# At an insulated fin tip ( $\mathrm{d}T / \mathrm{d}x\big|_{x=L} = 0$ ), it is tempting to approximate the zero slope using the two-point backward difference $(T_N - T_{N-1}) / \Delta x = 0 \implies T_N = T_{N-1}$. Look at why that seemingly harmless boundary row hurts the entire solver:
#
# - By Taylor expansion around $x_N = L$, $T_{N-1} = T(L) - \Delta x T'(L) + \frac{\Delta x^2}{2} T''(L) + \cdots = T(L) + \frac{\Delta x^2}{2} m^2\bigl(T(L) - T_{\infty}\bigr)$. Dividing by $\Delta x$ introduces an $\mathcal{O}(\Delta x)$ slope error at the tip, polluting every coupled node with first-order $\mathcal{O}(\Delta x)$ global error ( $2\times$ reduction per doubling of $N$ ).
# - By contrast, introducing the centered ghost node $(T_{N+1} - T_{N-1})/(2\Delta x) = 0 \implies T_{N+1} = T_{N-1}$ inside the PDE row at $x_N$ preserves $\mathcal{O}(\Delta x^2)$ symmetry ( $4\times$ error drop per doubling of $N$ ).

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

tip_rows = []
for idx, n in enumerate(ns_check):
    p_n = "-" if idx == 0 else f"{calculus.observed_order(err_naive[idx - 1], err_naive[idx]):.2f}"
    p_g = "-" if idx == 0 else f"{calculus.observed_order(err_ghost[idx - 1], err_ghost[idx]):.2f}"
    tip_rows.append([n, f"{err_naive[idx]:.3e}", p_n, f"{err_ghost[idx]:.3e}", p_g])
print_table(tip_rows, ["Intervals N", "Naive Tip Err", "Order p_naive", "Ghost-Node Err", "Order p_ghost"])

assert 1.9 < (err_naive[-2] / err_naive[-1]) < 2.2
assert 3.9 < (err_ghost[-2] / err_ghost[-1]) < 4.1

# %% [markdown]
# ### What the Numbers Mean in Practice
# At $N = 80$, the ghost-node boundary formula is **more than 600 times more accurate** (`4.40e-04` vs. `2.67e-01 degC`) for the exact same tridiagonal solve cost. Remember this golden BVP rule: a second-order interior stencil must always be paired with a second-order boundary approximation.
#
# ---
#
# ## Exercise 13.3 [Extend]: Simply Supported Steel Beam Deflection $\mathrm{d}^2 u / \mathrm{d}x^2 = M(x)/(E I)$
#
# ### Goal and Structural BVP Formulation
# Under a uniform downward load $w = 3000\ \text{N/m}$ across a simply supported span $L = 4.0\ \text{m}$ with flexural rigidity $E I = 2.0 \times 10^5\ \text{N}\cdot\text{m}^2$, static equilibrium gives the sagging bending moment $M(x) = \frac{1}{2} w x(L - x) \ge 0$. Measuring deflection $u(x)$ positive upward ( $u(0) = u(L) = 0$, negative for downward sag), Euler-Bernoulli beam curvature is concave upward ( $\mathrm{d}^2 u / \mathrm{d}x^2 = +M(x)/(E I)$ ):
#
# $$\frac{u_{i-1} - 2 u_i + u_{i+1}}{\Delta x^2} = \frac{M(x_i)}{E I}, \qquad i = 1, \ldots, N - 1.$$
#
# Solving this single tridiagonal system with `odes.tridiagonal_solve` recovers the entire deflection curve in $\mathcal{O}(N)$ operations, which we check against the textbook midspan formula $u_{\text{exact}}(L/2) = -\frac{5 w L^4}{384 E I} = -0.05000\ \text{m} = -50.00\ \text{mm}$.

# %%
L_BEAM, EI, W_LOAD = 4.0, 2.0e5, 3000.0
N_BEAM = 40
dx_b = L_BEAM / N_BEAM
x_beam = np.linspace(0.0, L_BEAM, N_BEAM + 1)
x_int = x_beam[1:-1]
M_int = 0.5 * W_LOAD * x_int * (L_BEAM - x_int)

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
axes[0].set_xticks(ns_check)
axes[0].set_xticklabels([str(n) for n in ns_check])
axes[0].xaxis.minorticks_off()
axes[0].set_xlabel("Grid intervals $N$")
axes[0].set_ylabel("Tip temperature error ($^\\circ\\mathrm{C}$)")
axes[0].legend(loc="lower left", fontsize=7.5)
panel_label(axes[0], "(a)", "Boundary accuracy controls global BVP order")

axes[1].plot(x_beam, u_exact * 1000, "-", color=COLORS["navy"], lw=2.0, label="Exact Euler-Bernoulli curve")
axes[1].plot(x_beam[::2], u_num[::2] * 1000, "o", color=COLORS["teal"], ms=4.5, label="Tridiagonal FD ($N = 40$)")
axes[1].set_xlabel("Position along span $x$ (m)")
axes[1].set_ylabel("Vertical deflection $u(x)$ (mm)")
axes[1].legend(loc="upper center")
panel_label(axes[1], "(b)", f"Simply supported beam sag ({mid_sag * 1000:.1f} mm)")

show_figure(fig, "solution_13")

# %% [markdown]
# **Figure S13.1.** (a) Tip error scaling comparing naive one-sided $T_N = T_{N-1}$ ( $\mathcal{O}(N^{-1})$ ) against centered ghost-node symmetry $T_{N+1} = T_{N-1}$ ( $\mathcal{O}(N^{-2})$ ). (b) Elastic deflection curve of a $4\ \text{m}$ simply supported steel beam reaching $-50.0\ \text{mm}$ at midspan.
#
# ### How to Read Figure S13.1
# - **Panel (a):** The blue ghost-node curve drops twice as steeply on log-log axes as the red naive curve, turning a modest grid refinement into two extra decimal digits of accuracy.
# - **Panel (b):** The 39-unknown tridiagonal finite-difference solve lands right on the analytical quartic deflection curve (`-50.025 mm` vs. `-50.000 mm` at $N = 40$ ), and works identically even when $E I(x)$ or $w(x)$ varies arbitrarily along the span.
# - **Key Takeaway:** Steady conduction, diffusion-reaction, and beam bending all share the exact same second-difference tridiagonal backbone.
