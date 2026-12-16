# %% [markdown]
# # Worked Solutions — Lesson 03: Naive Gaussian Elimination and Back-Substitution
#
# Complete step-by-step solutions to Exercises 3.1–3.3.
#
# ## Exercise 3.1 [Verify]: Three-Loop DC Resistor Circuit
#
# System:
# $5 I_1 - 2 I_2 = 12$, $-2 I_1 + 6 I_2 - 3 I_3 = 0$, $-3 I_2 + 7 I_3 = -4$.
# 1. Eliminate col 0: $m_{10} = -2/5 = -0.4 \implies U_{11} = 6 - (-0.4)(-2) = 5.2$, $\tilde{b}_1 = 0 - (-0.4)(12) = 4.8$.
# 2. Eliminate col 1: $m_{21} = -3 / 5.2 = -15/26 \implies U_{22} = 7 - (-15/26)(-3) = 137/26$,
#    $\tilde{b}_2 = -4 - (-15/26)(4.8) = -32/26$.
# 3. Back-substitute: $I_3 = -32/137 \approx -0.233577\ \text{A}$,
#    $I_2 = (4.8 + 3 I_3)/5.2 = 106.58 / \dots = 108/137 \approx 0.788321\ \text{A}$,
#    $I_1 = (12 + 2 I_2)/5 = 357.6 / \dots = 372/137 \approx 2.715328\ \text{A}$.

# %%
from scipy.linalg import solve as scipy_solve

from nm101 import linear

A_ckt = np.array([[5.0, -2.0, 0.0], [-2.0, 6.0, -3.0], [0.0, -3.0, 7.0]])
b_ckt = np.array([12.0, 0.0, -4.0])

I_nm = linear.gaussian_elimination(A_ckt, b_ckt)
I_sp = scipy_solve(A_ckt, b_ckt)
I_hand = np.array([372.0 / 137.0, 108.0 / 137.0, -32.0 / 137.0])

print("Hand fractions :", np.round(I_hand, 6), "A")
print("nm101 loop     :", np.round(I_nm, 6), "A")
print("SciPy solve    :", np.round(I_sp, 6), "A")

assert np.allclose(I_nm, I_hand, atol=1e-14)
assert np.allclose(I_nm, I_sp, atol=1e-14)

# %% [markdown]
# ## Exercise 3.2 [Diagnose]: Zero Diagonal Pivot on a Perfectly Solvable $2 \times 2$ System

# %%
A_zero = np.array([[0.0, 2.0], [3.0, 4.0]])
b_zero = np.array([6.0, 18.0])

zero_pivot_failed = False
try:
    linear.gaussian_elimination(A_zero, b_zero)
except ZeroDivisionError as err:
    zero_pivot_failed = True
    print("Naive elimination failed as expected:", err)

x_swapped = linear.gaussian_elimination(A_zero[[1, 0], :], b_zero[[1, 0]])
print("After swapping Row 0 and Row 1:", x_swapped)

assert zero_pivot_failed
assert np.allclose(x_swapped, [2.0, 3.0], atol=1e-15)

# %% [markdown]
# ## Exercise 3.3 [Extend]: Counting Exact Multiplications and Divisions vs. $\frac{2}{3}n^3 + n^2$

# %%
def count_gauss_mul_div(n: int) -> tuple[int, int]:
    """Count exact multiplications/divisions in forward elimination and back-substitution."""
    elim_ops = 0
    for k in range(n - 1):
        for _i in range(k + 1, n):
            elim_ops += 1  # factor = U[i, k] / U[k, k]
            for _j in range(k + 1, n):
                elim_ops += 1  # factor * U[k, j]
            elim_ops += 1  # factor * rhs[k]
    back_ops = 0
    for i in range(n - 1, -1, -1):
        for _j in range(i + 1, n):
            back_ops += 1  # U[i, j] * x[j]
        back_ops += 1  # (...) / U[i, i]
    return elim_ops, back_ops


sizes = [5, 10, 20, 40, 80]
op_rows = []
ratios = []
for n_val in sizes:
    e_ops, b_ops = count_gauss_mul_div(n_val)
    total_ops = e_ops + b_ops
    lead_est = (1.0 / 3.0) * (n_val**3) + (n_val**2)  # mul/div only (add/sub gives the other 1/3 n^3)
    # Note: 1 mul + 1 sub per inner step = 2/3 n^3 total flops, or 1/3 n^3 multiplications/divisions
    ratio = total_ops / ((n_val**3) / 3.0 + n_val**2 - n_val / 3.0)
    ratios.append(total_ops / ((n_val**3) / 3.0))
    op_rows.append([n_val, e_ops, b_ops, total_ops, f"{total_ops / ((n_val**3)/3.0):.4f}"])

print_table(op_rows, ["n", "Elim mul/div", "Back mul/div", "Total mul/div", "Total / (n^3 / 3)"])
assert count_gauss_mul_div(10)[0] + count_gauss_mul_div(10)[1] == int(10**3 / 3 + 10**2 - 10 / 3)

fig, axes = figure(1, 2)
axes[0].bar(["$I_1$", "$I_2$", "$I_3$"], I_nm, color=[COLORS["cobalt"], COLORS["teal"], COLORS["crimson"]], width=0.5)
axes[0].axhline(0.0, color=COLORS["ink"], lw=0.8)
axes[0].set_ylabel("Loop current (A)")
panel_label(axes[0], "(a)", "Solved three-loop DC circuit currents")

ns_arr = np.array(sizes, dtype=float)
totals = [sum(count_gauss_mul_div(int(nv))) for nv in sizes]
axes[1].loglog(ns_arr, totals, "o-", color=COLORS["cobalt"], lw=1.7, label="Exact counted mul/div")
axes[1].loglog(ns_arr, (ns_arr**3) / 3.0, "--", color=COLORS["crimson"], lw=1.4, label="Leading $n^3 / 3$ mul/div")
axes[1].set_xlabel("System size $n$")
axes[1].set_ylabel("Multiplications + divisions")
axes[1].legend(loc="upper left")
panel_label(axes[1], "(b)", "Cubic growth of elimination arithmetic")

show_figure(fig, "solution_03")

# %% [markdown]
# **Figure S3.1.** (a) Steady-state loop currents $(I_1, I_2, I_3) = (2.715, 0.788, -0.234)\ \text{A}$
# in the three-loop resistor network. (b) Exact count of multiplications and divisions converging
# asymptotically to $n^3 / 3$ (giving $\frac{2}{3}n^3$ total floating-point operations when paired
# with each inner subtraction).
