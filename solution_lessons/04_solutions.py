# %% [markdown]
# # Worked Solutions — Lesson 04: Partial Pivoting and Ill-Conditioning
#
# Complete step-by-step solutions to Exercises 4.1–4.3.
#
# ## Exercise 4.1 [Verify]: $3 \times 3$ System with a Zero Top-Left Pivot
#
# System: $\mathbf{A} = [[0, 2, 1], [4, 1, -1], [2, -1, 3]]$, $\mathbf{b} = [8, 5, 9]$.
# 1. Column 0 largest pivot is $4$ in Row 1 $\implies$ swap Row 0 and Row 1:
#    $[[4, 1, -1\ |\ 5], [0, 2, 1\ |\ 8], [2, -1, 3\ |\ 9]]$.
# 2. Eliminate Row 2 with $m_{20} = 2/4 = 0.5$: Row 2 becomes $[0, -1.5, 3.5\ |\ 6.5]$.
# 3. Column 1 largest pivot is $2$ in Row 1 (no swap needed); eliminate Row 2 with $m_{21} = -1.5/2 = -0.75$:
#    $U_{22} = 3.5 - (-0.75)(1) = 4.25$, $\tilde{b} _2 = 6.5 - (-0.75)(8) = 12.5 \implies x_3 = 12.5/4.25 = 50/17$.
#    Then $x_2 = (8 - 50/17)/2 = 43/17$, and $x_1 = (5 - 43/17 + 50/17)/4 = 23/17$.

# %%
import math
from scipy.linalg import solve as scipy_solve

from nm101 import linear

A_ex1 = np.array([[0.0, 2.0, 1.0], [4.0, 1.0, -1.0], [2.0, -1.0, 3.0]])
b_ex1 = np.array([8.0, 5.0, 9.0])

x_hand = np.array([23.0 / 17.0, 43.0 / 17.0, 50.0 / 17.0])
x_nm = linear.gaussian_elimination_pivoting(A_ex1, b_ex1)
x_sp = scipy_solve(A_ex1, b_ex1)

print("Hand exact :", np.round(x_hand, 8))
print("nm101      :", np.round(x_nm, 8))
print("SciPy      :", np.round(x_sp, 8))

assert np.allclose(x_nm, x_hand, atol=1e-14)
assert np.allclose(x_nm, x_sp, atol=1e-14)

# %% [markdown]
# ## Exercise 4.2 [Diagnose]: Symmetric V-Sling vs. Nearly Collinear Cable Pair under $5\ \text{N}$ Wind

# %%
th1 = math.radians(45.0)
th2_sym = math.radians(45.0)
th2_near = math.radians(45.2)

A_sym = np.array([[math.cos(th1), -math.cos(th2_sym)], [math.sin(th1), math.sin(th2_sym)]])
A_near = np.array([[math.cos(th1), math.cos(th2_near)], [math.sin(th1), math.sin(th2_near)]])

b_calm = np.array([0.0, 1000.0])
b_wind = np.array([5.0, 1000.0])

t_sym_calm = scipy_solve(A_sym, b_calm)
t_sym_wind = scipy_solve(A_sym, b_wind)
t_near_calm = scipy_solve(A_near, b_calm)
t_near_wind = scipy_solve(A_near, b_wind)

print(f"Symmetric V-sling : cond = {np.linalg.cond(A_sym):.2f} | calm T = {np.round(t_sym_calm, 2)} N | +5 N wind shift = {np.linalg.norm(t_sym_wind - t_sym_calm):.2f} N")
print(f"Collinear cables  : cond = {np.linalg.cond(A_near):.1f} | calm T = {np.round(t_near_calm, 1)} N | +5 N wind shift = {np.linalg.norm(t_near_wind - t_near_calm):.1f} N")

assert np.isclose(np.linalg.cond(A_sym), 1.0, atol=1e-12)
assert np.linalg.cond(A_near) > 500.0

# %% [markdown]
# ## Exercise 4.3 [Extend]: Hilbert Matrix Digit Loss vs. Machine-Zero Residual

# %%
n_list = [2, 4, 6, 8, 10]
h_rows = []
h_conds = []
h_ferrs = []
h_resids = []

for n_val in n_list:
    H = np.zeros((n_val, n_val), dtype=float)
    for i in range(n_val):
        for j in range(n_val):
            H[i, j] = 1.0 / (i + j + 1)
    x_true = np.ones(n_val, dtype=float)
    b_h = H @ x_true
    x_hat = scipy_solve(H, b_h)
    kap = float(np.linalg.cond(H))
    f_err = float(np.max(np.abs(x_hat - x_true)))
    res = linear.residual_norm(H, x_hat, b_h)
    h_conds.append(kap)
    h_ferrs.append(max(f_err, 1e-17))
    h_resids.append(max(res, 1e-17))
    h_rows.append([n_val, f"{kap:.2e}", f"{f_err:.2e}", f"{res:.2e}"])

print_table(h_rows, ["n", "cond(H_n)", "Forward Error max|x - 1|", "Residual max|H x - b|"])
assert h_ferrs[-1] > 1e-5
assert max(h_resids) < 1e-14

fig, axes = figure(1, 2)
axes[0].semilogy(n_list, h_conds, "o-", color=COLORS["navy"], lw=1.7)
axes[0].set_xlabel("Hilbert size $n$")
axes[0].set_ylabel("Condition number $\\kappa(\\mathbf{H}_n)$")
panel_label(axes[0], "(a)", "Exponential conditioning growth of $\\mathbf{H}_n$")

axes[1].semilogy(n_list, h_ferrs, "o-", color=COLORS["crimson"], lw=1.7, label="Forward error $\\max|\\hat{x} - 1|$")
axes[1].semilogy(n_list, h_resids, "s--", color=COLORS["teal"], lw=1.6, label="Residual $\\max|\\mathbf{H}\\hat{x} - b|$")
axes[1].set_xlabel("Hilbert size $n$")
axes[1].set_ylabel("Infinity-norm magnitude")
axes[1].legend(loc="center left")
panel_label(axes[1], "(b)", "Tiny residual despite large forward error")

show_figure(fig, "solution_04")

# %% [markdown]
# **Figure S4.1.** (a) Exponential growth of the Hilbert matrix condition number $\kappa(\mathbf{H} _n)$
# from $19$ at $n = 2$ to $1.6 \times 10^{13}$ at $n = 10$. (b) At $n = 10$, the residual
# $\max\lvert\mathbf{H}\hat{\mathbf{x}} - \mathbf{b}\rvert$ remains below $10^{-15}$ while the forward
# solution error climbs past $10^{-4}$.
