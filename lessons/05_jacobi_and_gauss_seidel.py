# %% [markdown]
# # Lesson 05: Jacobi and Gauss-Seidel Iteration
#
# **Part II — Small Linear Systems** | **Prerequisites:** Lessons 03–04 | **Study Time:** ~50 min | **Worked Solutions:** [05_solutions.ipynb](../solutions/05_solutions.ipynb)
#
# ## 1. Learning Objectives and Engineering Problem
#
# **Engineering Problem:** A thin insulated copper bar connects a $100\ ^\circ\text{C}$ steam header
# on the left to a $20\ ^\circ\text{C}$ cooling jacket on the right. At steady state with no side heat
# loss, the temperature at each interior sensor node equals the **average of its left and right
# neighbors**: $T_i = \frac{1}{2}(T_{i-1} + T_{i+1})$. Instead of building and factoring a big dense
# matrix full of zeros, what if we simply start every interior node at room temperature and
# **repeatedly average neighbors in a loop** until the temperatures stop changing?
#
# That physical relaxation idea is the heart of **iterative linear solvers** (**Jacobi** and
# **Gauss–Seidel**), which power modern heat-transfer and fluid-flow simulators containing millions of
# grid points where $99.9\%$ of matrix entries are zero.
#
# By the end of this lesson you will be able to:
# 1. Rearrange a diagonally dominant system $\mathbf{A}\mathbf{x} = \mathbf{b}$ so each equation
#    isolates its own diagonal unknown $x_i$.
# 2. Write both **Jacobi** (using last sweep's values) and **Gauss–Seidel** (using freshly updated
#    values immediately in place) in 12 lines of plain `for` loops, and explain why Gauss–Seidel takes
#    roughly half as many sweeps.
# 3. Check **strict diagonal dominance** $\lvert A_{ii}\rvert > \sum_{j \ne i}\lvert A_{ij}\rvert$ so
#    your loop is guaranteed to converge rather than blow up.
#
# ## 2. Physical Principles and Geometric Picture
#
# Divide the copper bar into 5 equally spaced interior nodes $T_1, T_2, T_3, T_4, T_5$ between fixed
# boundary ends $T_0 = 100\ ^\circ\text{C}$ and $T_6 = 20\ ^\circ\text{C}$, and suppose a small
# localized electrical heater adds $+12\ ^\circ\text{C}$ worth of source heat at the middle node 3.
# Steady conduction $2 T_i - T_{i-1} - T_{i+1} = s_i$ gives:
#
# $$
# \begin{bmatrix}
# 2 & -1 & 0 & 0 & 0 \\
# -1 & 2 & -1 & 0 & 0 \\
# 0 & -1 & 2 & -1 & 0 \\
# 0 & 0 & -1 & 2 & -1 \\
# 0 & 0 & 0 & -1 & 2
# \end{bmatrix}
# \begin{bmatrix} T_1 \\ T_2 \\ T_3 \\ T_4 \\ T_5 \end{bmatrix}
# = \begin{bmatrix} 100 \\ 0 \\ 12 \\ 0 \\ 20 \end{bmatrix}. \tag{5.1}
# $$
#
# Solving row $i$ for $T_i$ gives the two classic update rules:
#
# $$
# T_i^{(k+1)} = \frac{1}{A_{ii}}\Biggl(b_i - \sum_{j \ne i} A_{ij} T_j^{(k)}\Biggr) \ \text{(Jacobi)},
# \qquad
# T_i^{(k+1)} = \frac{1}{A_{ii}}\Biggl(b_i - \sum_{j < i} A_{ij} T_j^{(k+1)} - \sum_{j > i} A_{ij} T_j^{(k)}\Biggr) \ \text{(Gauss--Seidel)}. \tag{5.2}
# $$
#
# | Symbol | Meaning | Units |
# | :--- | :--- | :--- |
# | $T_i^{(k)}$ | Temperature estimate at interior node $i$ after sweep $k$ | $^\circ\text{C}$ |
# | $\Delta^{(k)} = \max_i \lvert T_i^{(k+1)} - T_i^{(k)}\rvert$ | Largest nodal change during sweep $k$ (stopping indicator) | $^\circ\text{C}$ |
#
# ### By-Hand First Sweep Walkthrough (Starting from $T^{(0)} = [0, 0, 0, 0, 0]$ )
#
# 1. **Jacobi Sweep 1** (reads only $T^{(0)} = 0$ ):
#    $T_1^{(1)} = (100 + 0)/2 = 50$, $T_2^{(1)} = (0 + 0)/2 = 0$, $T_3^{(1)} = (12 + 0 + 0)/2 = 6$,
#    $T_4^{(1)} = 0$, $T_5^{(1)} = (0 + 20)/2 = 10$. Notice node 2 has not even heard about the
#    $100\ ^\circ\text{C}$ left end yet.
# 2. **Gauss–Seidel Sweep 1** (uses fresh values immediately left-to-right):
#    $T_1^{(1)} = 50.0$, then $T_2^{(1)} = (50.0 + 0)/2 = 25.0$, then
#    $T_3^{(1)} = (12 + 25.0 + 0)/2 = 18.5$, then $T_4^{(1)} = (18.5 + 0)/2 = 9.25$, then
#    $T_5^{(1)} = (9.25 + 20)/2 = 14.625$. Boundary heat travels all the way across the bar in
#    **one** sweep.
#
# ## 3. Inside the Algorithm: A Plain-Loop Function
#
# Look at the single difference between Jacobi and Gauss–Seidel in code — Jacobi writes into a
# separate `x_new` array, whereas Gauss–Seidel updates `x[i]` in place:

# %%
def simple_gauss_seidel(A, b, tol: float = 1e-8, max_iter: int = 200) -> tuple[np.ndarray, list]:
    """Plain in-place Gauss-Seidel relaxation loop."""
    n = len(b)
    x = np.zeros(n, dtype=float)
    changes = []
    for _ in range(max_iter):
        biggest_step = 0.0
        for i in range(n):
            neighbor_sum = 0.0
            for j in range(n):
                if j != i:
                    neighbor_sum = neighbor_sum + A[i, j] * x[j]
            new_val = (b[i] - neighbor_sum) / A[i, i]
            biggest_step = max(biggest_step, abs(new_val - x[i]))
            x[i] = new_val
        changes.append(biggest_step)
        if biggest_step <= tol:
            break
    return x, changes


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

# Check Sweep 1 against our by-hand calculation
x_one, _ = simple_gauss_seidel(A_bar, b_bar, max_iter=1)
print("Gauss-Seidel after Sweep 1:", np.round(x_one, 4))
assert np.allclose(x_one, [50.0, 25.0, 18.5, 9.25, 14.625])

x_gs, gs_hist = simple_gauss_seidel(A_bar, b_bar, tol=1e-10)
print(f"Converged in {len(gs_hist)} sweeps to T = {np.round(x_gs, 3)} degC")

# %% [markdown]
# ### Common Beginner Pitfalls
#
# - **Row order matters enormously:** Suppose you swap the two equations $4 x_1 + x_2 = 9$ and
#   $x_1 + 4 x_2 = 6$ into $x_1 + 4 x_2 = 6$ on Row 0 and $4 x_1 + x_2 = 9$ on Row 1. Now the small
#   coefficients `1` sit on the diagonal while the large `4`s sit off-diagonal — and both Jacobi and
#   Gauss–Seidel **explode to** $\pm\infty$ within a few sweeps. Always put the dominant variable of
#   each equation on the diagonal.
#
# ## 4. Using `nm101` Alongside SciPy and Visualizing the Geometry
#
# Let us compare `nm101.linear.jacobi` and `nm101.linear.gauss_seidel` against `scipy.linalg.solve`
# (and sparse `scipy.sparse.linalg.spsolve` used for large grids).

# %%
from scipy.linalg import solve as scipy_solve

from nm101 import linear

res_jac = linear.jacobi(A_bar, b_bar, tol=1e-10)
res_gs = linear.gauss_seidel(A_bar, b_bar, tol=1e-10)
t_exact = scipy_solve(A_bar, b_bar)

print(f"Jacobi       : {res_jac['iterations']} sweeps | max error vs SciPy = {np.max(np.abs(res_jac['x'] - t_exact)):.2e}")
print(f"Gauss-Seidel : {res_gs['iterations']} sweeps | max error vs SciPy = {np.max(np.abs(res_gs['x'] - t_exact)):.2e}")

assert res_jac["converged"] and res_gs["converged"]
assert res_gs["iterations"] < 0.6 * res_jac["iterations"]
assert np.allclose(res_gs["x"], t_exact, atol=1e-9)

fig, axes = figure(1, 2)

# Panel (a): Physical temperature profile relaxing from 0 degC up to the heated steady profile
x_nodes = np.linspace(0.0, 1.0, 7)
for sweep_n, col, ls in ((1, COLORS["sky"], ":"), (3, COLORS["cerulean"], "--"), (8, COLORS["amber"], "-.")):
    snap = linear.gauss_seidel(A_bar, b_bar, tol=1e-16, max_iter=sweep_n)["x"]
    axes[0].plot(x_nodes, np.r_[100.0, snap, 20.0], "o", ls=ls, color=col, ms=4.2, lw=1.3, label=f"GS sweep {sweep_n}")
axes[0].plot(x_nodes, np.r_[100.0, t_exact, 20.0], "s-", color=COLORS["navy"], ms=5.0, lw=1.9, label="Exact steady state")
axes[0].set_xlabel("Dimensionless position along bar $x / L$")
axes[0].set_ylabel("Temperature $T$ ($^\\circ\\mathrm{C}$)")
axes[0].legend(loc="upper right")
panel_label(axes[0], "(a)", "Bar profile relaxing toward steady state")

# Panel (b): Jacobi vs Gauss-Seidel step-change decay (Gauss-Seidel is 2x faster)
axes[1].semilogy(range(1, len(res_jac["history"]) + 1), res_jac["history"], "--", color=COLORS["crimson"], lw=1.5, label=f"Jacobi ({res_jac['iterations']} sweeps)")
axes[1].semilogy(range(1, len(res_gs["history"]) + 1), res_gs["history"], "-", color=COLORS["cobalt"], lw=1.7, label=f"Gauss-Seidel ({res_gs['iterations']} sweeps)")
axes[1].set_xlabel("Sweep number $k$")
axes[1].set_ylabel("Max nodal update $\\max_i |T_i^{(k)} - T_i^{(k-1)}|$ ($^\\circ\\mathrm{C}$)")
axes[1].legend(loc="upper right")
panel_label(axes[1], "(b)", "Gauss-Seidel converges in half the sweeps")

show_figure(fig, "lesson_05_jacobi_gauss_seidel")

# %% [markdown]
# **Figure 5.1.** (a) Gauss–Seidel temperature profiles across the 5-node copper bar with fixed ends
# ( $100\ ^\circ\text{C}$, $20\ ^\circ\text{C}$ ) and midpoint heating, rising smoothly from the initial
# zero guess to the exact steady profile `[92.67, 85.33, 78.00, 58.67, 39.33]` $^\circ\text{C}$.
# (b) Semilog convergence history showing Gauss–Seidel's slope is twice as steep as Jacobi's
# ( $76$ vs. $152$ sweeps to relative tolerance $10^{-10}$ ).
#
# ### How to Read Figure 5.1
# - In **Panel (a)**, notice the upward kink at $x / L = 0.5$: without the midpoint heater the steady
#   profile would be a straight line from $100$ to $20\ ^\circ\text{C}$; the $+12\ ^\circ\text{C}$
#   source bends the profile upward at node 3.
# - In **Panel (b)**, a straight line of slope $-2\alpha$ vs. $-\alpha$ on a semilog plot reflects the
#   exact theorem for 1D conduction matrices: $\rho_{\text{GS}} = \rho_{\text{Jacobi}}^2$.
#
# ## 5. Summary and Self-Check Questions
#
# - **Jacobi** computes all new values from the previous sweep's vector; **Gauss–Seidel** overwrites `x[i]` immediately so each row uses the newest information.
# - If a matrix is **strictly diagonally dominant** ( $\lvert A_{ii}\rvert > \sum_{j \ne i}\lvert A_{ij}\rvert$ in every row), both Jacobi and Gauss–Seidel are **guaranteed to converge** from *any* starting guess.
# - Iterative methods shine on **large sparse grids** (thousands of nodes with only 3 to 7 neighbors per node), whereas direct elimination (Lesson 04) is faster for small dense systems ( $n \le 200$ ).
#
# <details>
# <summary>Self-Check 1: Is our 5x5 conduction matrix A_bar strictly diagonally dominant in every row?</summary>
#
# Almost: rows 0 and 4 have $\lvert 2\rvert > \lvert -1\rvert$ (strict inequality), while interior rows
# 1–3 have $\lvert 2\rvert = \lvert -1\rvert + \lvert -1\rvert$ (**weak** diagonal dominance). Because
# the matrix is irreducible and strictly dominant at both boundary-adjacent rows, convergence is still
# guaranteed.
# </details>
#
# <details>
# <summary>Self-Check 2: When might an engineer still prefer Jacobi over Gauss-Seidel on modern hardware?</summary>
#
# **Parallel GPUs:** in Jacobi, all $n$ new components $x_i^{(k+1)}$ depend *only* on $x^{(k)}$ and can
# be computed simultaneously on thousands of GPU threads, whereas plain left-to-right Gauss–Seidel
# waits for $x_{i-1}^{(k+1)}$ before computing $x_i^{(k+1)}$.
# </details>
#
# <details>
# <summary>Self-Check 3: How much memory does storing a 10,000-node 1D bar require in a loop vs a dense 10,000 x 10,000 matrix?</summary>
#
# A loop over neighbors needs only the vector `T` ( $10^4 \times 8\ \text{bytes} \approx 80\ \text{KB}$ ),
# whereas allocating a dense $10^4 \times 10^4$ matrix wastes $10^8 \times 8\ \text{bytes} \approx 800\ \text{MB}$
# ( $10,000\times$ more memory, $99.97\%$ zeros).
# </details>
#
# ## 6. Exercises
#
# **Exercise 5.1 [Verify]:** Consider the strictly diagonally dominant $3 \times 3$ system
# $5 x_1 - x_2 = 9$, $-x_1 + 5 x_2 - x_3 = 4$, $-x_2 + 5 x_3 = 6$ starting from $\mathbf{x}^{(0)} = [0, 0, 0]^\top$.
# Compute Sweep 1 of both Jacobi and Gauss–Seidel by hand, then verify to `tol = 1e-10` using
# `nm101.linear.jacobi`, `nm101.linear.gauss_seidel`, and `scipy.linalg.solve`.
#
# **Exercise 5.2 [Diagnose]:** Take the solvable $2 \times 2$ system $x_1 + 3 x_2 = 7$ and
# $4 x_1 + x_2 = 6$ (exact solution $x_1 = 1, x_2 = 2$ ). Confirm with
# `nm101.linear.is_strictly_diagonally_dominant` that this row order fails diagonal dominance and watch
# `nm101.linear.gauss_seidel(..., max_iter=15)` diverge past $10^6$; then swap the two equations so the
# `4` and `3` sit on the diagonal and verify convergence to `[1.0, 2.0]` in under 15 sweeps.
#
# **Exercise 5.3 [Extend]:** Experiment with **over-relaxation (SOR)**: modify `simple_gauss_seidel` on
# `A_bar, b_bar` so each update blends the old and Gauss–Seidel values as
# `x[i] = (1 - omega) * x[i] + omega * new_val`. Sweep $\omega \in \{1.0, 1.1, 1.2, 1.3, 1.35, 1.5\}$
# and find which $\omega > 1$ cuts the iteration count below **25 sweeps** (`tol = 1e-10`).
#
# ### References
# - Chapra, S. C., & Canale, R. P. (2021). *Numerical Methods for Engineers* (8th ed., §11.2). McGraw-Hill.
# - Recktenwald, G. W. (2000). *Numerical Methods with MATLAB: Implementations and Applications* (§8.4). Prentice Hall.
# - Young, D. (1954). Iterative methods for solving partial difference equations of elliptic type. *Transactions of the American Mathematical Society*, 76(1), 92–111.
