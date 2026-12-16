# %% [markdown]
# # Worked Solutions — Lesson 05: Jacobi and Gauss-Seidel Iteration
#
# Complete step-by-step solutions to Exercises 5.1–5.3.
#
# ## Exercise 5.1 [Verify]: First Sweep By Hand on a $3 \times 3$ Diagonally Dominant System
#
# System: $5 x_1 - x_2 = 9$, $-x_1 + 5 x_2 - x_3 = 4$, $-x_2 + 5 x_3 = 6$ from $\mathbf{x}^{(0)} = [0, 0, 0]$:
# - **Jacobi Sweep 1:** $x_1^{(1)} = 9/5 = 1.8$, $x_2^{(1)} = 4/5 = 0.8$, $x_3^{(1)} = 6/5 = 1.2$.
# - **Gauss–Seidel Sweep 1:** $x_1^{(1)} = 1.8$, $x_2^{(1)} = (4 + 1.8)/5 = 1.16$,
#   $x_3^{(1)} = (6 + 1.16)/5 = 1.432$.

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
# ## Exercise 5.2 [Diagnose]: Divergence When Large Coefficients Sit Off the Diagonal

# %%
A_bad = np.array([[1.0, 3.0], [4.0, 1.0]])
b_bad = np.array([7.0, 6.0])

assert not linear.is_strictly_diagonally_dominant(A_bad)
div_res = linear.gauss_seidel(A_bad, b_bad, max_iter=15)
print("Bad row order: converged =", div_res["converged"], "| magnitude after 15 sweeps =", np.max(np.abs(div_res["x"])))

A_good = A_bad[[1, 0], :]
b_good = b_bad[[1, 0]]
assert linear.is_strictly_diagonally_dominant(A_good)
good_res = linear.gauss_seidel(A_good, b_good, tol=1e-10)
print(f"Swapped row order: converged = {good_res['converged']} in {good_res['iterations']} sweeps -> x = {np.round(good_res['x'], 8)}")

assert not div_res["converged"] and np.max(np.abs(div_res["x"])) > 1e6
assert good_res["converged"] and good_res["iterations"] < 15 and np.allclose(good_res["x"], [1.0, 2.0], atol=1e-9)

# %% [markdown]
# ## Exercise 5.3 [Extend]: Over-Relaxation (SOR) on the 5-Node Heated Copper Bar

# %%
def sor_loop(A, b, omega: float, tol: float = 1e-10, max_iter: int = 300) -> tuple[np.ndarray, int, list]:
    n = len(b)
    x = np.zeros(n, dtype=float)
    hist = []
    for step in range(1, max_iter + 1):
        max_change = 0.0
        for i in range(n):
            s = sum(A[i, j] * x[j] for j in range(n) if j != i)
            gs_val = (b[i] - s) / A[i, i]
            new_xi = (1.0 - omega) * x[i] + omega * gs_val
            max_change = max(max_change, abs(new_xi - x[i]))
            x[i] = new_xi
        hist.append(max_change)
        if max_change <= tol * max(1.0, float(np.max(np.abs(x)))):
            return x, step, hist
    return x, max_iter, hist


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

omegas = [1.0, 1.1, 1.2, 1.3, 1.35, 1.5]
sor_counts = []
sor_rows = []
for om in omegas:
    _, cnt, _ = sor_loop(A_bar, b_bar, om)
    sor_counts.append(cnt)
    sor_rows.append([f"{om:.2f}", cnt])

print_table(sor_rows, ["omega", "Sweeps to 1e-10"])
assert min(sor_counts) < 25

fig, axes = figure(1, 2)
axes[0].semilogy(range(1, len(div_res["history"]) + 1), div_res["history"], "o-", color=COLORS["crimson"], lw=1.5, label="Non-dominant row order")
axes[0].semilogy(range(1, len(good_res["history"]) + 1), good_res["history"], "s-", color=COLORS["teal"], lw=1.6, label="Swapped dominant order")
axes[0].set_xlabel("Sweep $k$")
axes[0].set_ylabel("Step change $\\max|\\Delta x|$")
axes[0].legend(loc="center left", fontsize=7.8)
panel_label(axes[0], "(a)", "Row dominance decides blow-up vs. decay")

axes[1].plot(omegas, sor_counts, "o-", color=COLORS["cobalt"], ms=5.5, lw=1.7)
axes[1].axhline(25, color=COLORS["amber"], ls="--", lw=1.1, label="25-sweep target")
axes[1].set_xlabel("Relaxation factor $\\omega$")
axes[1].set_ylabel("Sweeps to reach $10^{-10}$")
axes[1].legend(loc="upper right")
panel_label(axes[1], "(b)", "SOR acceleration near optimal $\\omega \\approx 1.33$")

show_figure(fig, "solution_05")

# %% [markdown]
# **Figure S5.1.** (a) Exponential blow-up vs. exponential convergence on the same $2 \times 2$ linear
# system before and after swapping the dominant terms onto the diagonal. (b) Sweep count vs. SOR
# over-relaxation weight $\omega$ on the 5-node bar, dropping from $55$ sweeps at $\omega = 1.0$
# (standard Gauss–Seidel) down to $19$ sweeps near $\omega = 1.35$.
