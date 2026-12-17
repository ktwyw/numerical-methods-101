# %% [markdown]
# # Worked Solutions — Lesson 05: Jacobi and Gauss-Seidel Iteration
#
# **Companion Lesson:** [Lesson 05 — Jacobi and Gauss-Seidel Iteration](../notebooks/05_jacobi_and_gauss_seidel.ipynb) | **Exercises Covered:** 5.1 [Verify], 5.2 [Diagnose], 5.3 [Extend]
#
# These worked solutions trace the exact difference between synchronous (Jacobi) and in-place (Gauss-Seidel) updates on Sweep 1, show how placing the largest coefficients off the diagonal causes exponential blow-up, and demonstrate how Successive Over-Relaxation (`nm101.linear.sor`) accelerates diffusive grid sweeps by nearly $3\times$.
#
# ---
#
# ## Exercise 5.1 [Verify]: First Sweep By Hand on a $3 \times 3$ Diagonally Dominant System
#
# ### Goal and Hand Calculation of Sweep 1
# Consider $5 x_1 - x_2 = 9$, $-x_1 + 5 x_2 - x_3 = 4$, and $-x_2 + 5 x_3 = 6$ starting from $\mathbf{x}^{(0)} = [0, 0, 0]^{\mathsf{T}}$. Notice every row has diagonal magnitude $5$, strictly greater than its off-diagonal absolute sum ( $1$, $2$, and $1$ ), so both iterative methods are guaranteed to converge:
#
# - **Jacobi Sweep 1** (reads **only** $\mathbf{x}^{(0)} = [0, 0, 0]$ on the right-hand side):
#   $$x_1^{(1)} = \frac{9 + 0}{5} = 1.800, \qquad x_2^{(1)} = \frac{4 + 0 + 0}{5} = 0.800, \qquad x_3^{(1)} = \frac{6 + 0}{5} = 1.200.$$
# - **Gauss-Seidel Sweep 1** (immediately substitutes fresh values as soon as each row finishes):
#   $$x_1^{(1)} = \frac{9 + 0}{5} = 1.800, \qquad x_2^{(1)} = \frac{4 + 1.800 + 0}{5} = 1.160, \qquad x_3^{(1)} = \frac{6 + 1.160}{5} = 1.432.$$
#
# Already after a single sweep, Gauss-Seidel's $[1.800, 1.160, 1.432]$ sits noticeably closer to the true solution $[2.104, 1.522, 1.504]$ than Jacobi's $[1.800, 0.800, 1.200]$.

# %%
from scipy.linalg import solve as scipy_solve

from nm101 import linear

A_3 = np.array([[5.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 5.0]])
b_3 = np.array([9.0, 4.0, 6.0])

j1 = linear.jacobi(A_3, b_3, max_iter=1)["x"]
gs1 = linear.gauss_seidel(A_3, b_3, max_iter=1)["x"]
j_full = linear.jacobi(A_3, b_3, tol=1e-10)
gs_full = linear.gauss_seidel(A_3, b_3, tol=1e-10)
x_sp = scipy_solve(A_3, b_3)

print("Jacobi Sweep 1      :", j1)
print("Gauss-Seidel Sweep 1:", gs1)
print(f"Converged x = {np.round(gs_full['x'], 6)} (Jacobi {j_full['iterations']} sweeps, GS {gs_full['iterations']} sweeps)")

assert np.allclose(j1, [1.8, 0.8, 1.2])
assert np.allclose(gs1, [1.8, 1.16, 1.432])
assert np.allclose(gs_full["x"], x_sp, atol=1e-9)

# %% [markdown]
# ### What the Numbers Mean in Practice
# Passing fresh neighbor updates forward cuts the total sweeps needed to reach `tol = 1e-10` from 19 (Jacobi) down to 11 (Gauss-Seidel), while using half as much vector storage because `x` is updated in place.
#
# ---
#
# ## Exercise 5.2 [Diagnose]: Divergence When Large Coefficients Sit Off the Diagonal
#
# ### Goal and Algebraic Diagnosis
# Iterative relaxation solves row $i$ for $x_i$ by dividing the off-diagonal terms by $A_{ii}$:
#
# $$x_i \leftarrow \frac{b_i - \sum_{j \ne i} A_{ij} x_j}{A_{ii}}.$$
#
# In the system $x_1 + 3 x_2 = 7$ and $4 x_1 + x_2 = 6$ (true solution $x_1 = 1, x_2 = 2$ ), Row 0 divides by $1$ while multiplying $x_2$ by $-3$, and Row 1 divides by $1$ while multiplying $x_1$ by $-4$. Every full Gauss-Seidel sweep multiplies any error in $x_2$ by $(-3)(-4) = +12$, blowing up like $12^k$. Simply swapping the two equations puts $4$ and $3$ onto the diagonal ( $4 > 1$ and $3 > 1$, strictly diagonally dominant), turning the error multiplier from $12$ into $1/12 \approx 0.0833$.

# %%
A_bad = np.array([[1.0, 3.0], [4.0, 1.0]])
b_bad = np.array([7.0, 6.0])

assert not linear.is_strictly_diagonally_dominant(A_bad)
div_res = linear.gauss_seidel(A_bad, b_bad, max_iter=15)
print("Bad row order: converged =", div_res["converged"], "| magnitude after 15 sweeps =", f"{np.max(np.abs(div_res['x'])):.3e}")

A_good = A_bad[[1, 0], :]
b_good = b_bad[[1, 0]]
assert linear.is_strictly_diagonally_dominant(A_good)
good_res = linear.gauss_seidel(A_good, b_good, tol=1e-10)
print(f"Swapped row order: converged = {good_res['converged']} in {good_res['iterations']} sweeps -> x = {np.round(good_res['x'], 8)}")

assert not div_res["converged"] and np.max(np.abs(div_res["x"])) > 1e6
assert good_res["converged"] and good_res["iterations"] < 15 and np.allclose(good_res["x"], [1.0, 2.0], atol=1e-9)

# %% [markdown]
# ### What the Numbers Mean in Practice
# In 15 sweeps, the unswapped system explodes past $10^{16}$, whereas the row-swapped system reaches 10-digit accuracy in **11 sweeps** ( $12^{-11} \approx 1.3 \times 10^{-12}$ ). Always run `is_strictly_diagonally_dominant(A)` (or pair equations with their primary physical unknown) before launching Jacobi or Gauss-Seidel.
#
# ---
#
# ## Exercise 5.3 [Extend]: Over-Relaxation (SOR) on the 5-Node Heated Copper Bar
#
# ### Goal and Physical Intuition for Over-Relaxation
# On a 1D conduction mesh, Gauss-Seidel ( $\omega = 1.0$ ) marches monotonically toward steady state from one side, taking small steps in the same direction sweep after sweep. **Successive Over-Relaxation (SOR)** (`nm101.linear.sor`) extrapolates slightly further along that Gauss-Seidel step direction:
#
# $$x_i^{(k)} = (1 - \omega) x_i^{(k-1)} + \omega x_{i,\text{GS}}^{(k)}, \qquad 1 < \omega < 2.$$
#
# For the 5-node Dirichlet Poisson matrix (`diag = 2`, `off-diag = -1`), theory predicts the Jacobi spectral radius $\rho_J = \cos(\pi / 6) = \sqrt{3}/2 \approx 0.8660$ and optimal SOR weight $\omega_{\text{opt}} = 2 / \bigl(1 + \sqrt{1 - \rho_J^2}\bigr) = 2 / (1 + 0.5) = \frac{4}{3} \approx 1.333$.

# %%
A_bar = np.array(
    [
        [2.0, -1.0, 0.0, 0.0, 0.0],
        [-1.0, 2.0, -1.0, 0.0, 0.0],
        [0.0, -1.0, 2.0, -1.0, 0.0],
        [0.0, 0.0, -1.0, 2.0, -1.0],
        [0.0, 0.0, 0.0, -1.0, 2.0],
    ]
)
b_bar = np.array([100.0, 0.0, 12.0, 0.0, 20.0])

omegas = [1.00, 1.10, 1.20, 1.30, 1.33, 1.35, 1.50]
sor_counts = []
sor_rows = []
x_bar_ref = scipy_solve(A_bar, b_bar)
for om in omegas:
    res_sor = linear.sor(A_bar, b_bar, omega=om, tol=1e-10, max_iter=300)
    assert res_sor["converged"] and np.allclose(res_sor["x"], x_bar_ref, atol=1e-8)
    sor_counts.append(res_sor["iterations"])
    sor_rows.append([f"{om:.2f}", res_sor["iterations"]])

print_table(sor_rows, ["omega", "Sweeps to 1e-10"])
assert min(sor_counts) < 25

fig, axes = figure(1, 2)
axes[0].semilogy(
    range(1, len(div_res["history"]) + 1),
    div_res["history"],
    "o-",
    color=COLORS["crimson"],
    lw=1.5,
    label="Non-dominant row order",
)
axes[0].semilogy(
    range(1, len(good_res["history"]) + 1),
    good_res["history"],
    "s-",
    color=COLORS["teal"],
    lw=1.6,
    label="Swapped dominant order",
)
axes[0].set_xlabel("Sweep $k$")
axes[0].set_ylabel("Step change $\\max|\\Delta x|$")
axes[0].legend(loc="center right", fontsize=7.8)
panel_label(axes[0], "(a)", "Row dominance decides blow-up vs. decay")

axes[1].plot(omegas, sor_counts, "o-", color=COLORS["cobalt"], ms=5.5, lw=1.7, label="SOR sweep count")
axes[1].axhline(25, color=COLORS["amber"], ls="--", lw=1.1, label="25-sweep target")
axes[1].set_xlabel("Relaxation factor $\\omega$")
axes[1].set_ylabel("Sweeps to reach $10^{-10}$")
axes[1].legend(loc="upper right")
panel_label(axes[1], "(b)", "SOR acceleration near optimal $\\omega \\approx 1.33$")

show_figure(fig, "solution_05")

# %% [markdown]
# **Figure S5.1.** (a) Exponential blow-up vs. exponential convergence on the same $2 \times 2$ linear system before and after swapping the dominant terms onto the diagonal. (b) Sweep count vs. SOR over-relaxation weight $\omega$ on the 5-node bar, dropping from $76$ sweeps at $\omega = 1.00$ (standard Gauss-Seidel) down to $26$ sweeps at $\omega = 1.33$ and $24$ sweeps at $\omega = 1.35$.
#
# ### How to Read Figure S5.1
# - **Panel (a):** Both lines on the semilog plot have nearly equal and opposite slopes ( $\pm\log_{10} 12$ ): row ordering turns an unstable factor-of-12 amplifier into a factor-of-12 damper.
# - **Panel (b):** Notice the V-shaped valley near $\omega^{\ast} \approx 1.33$: gentle over-relaxation cuts iterations by $3\times$, whereas pushing $\omega$ too close to $2.0$ causes oscillatory overshooting and slows convergence back down.
# - **Key Takeaway:** On large 2D/3D heat-transfer grids, choosing $\omega_{\text{opt}}$ reduces iterations from $\mathcal{O}(N^2)$ to $\mathcal{O}(N)$, setting the stage for modern conjugate-gradient and multigrid solvers.
