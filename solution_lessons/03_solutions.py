# %% [markdown]
# # Worked Solutions — Lesson 03: Naive Gaussian Elimination and Back-Substitution
#
# **Companion Lesson:** [Lesson 03 — Naive Gaussian Elimination and Back-Substitution](../notebooks/03_gaussian_elimination.ipynb) | **Exercises Covered:** 3.1 [Verify], 3.2 [Diagnose], 3.3 [Extend]
#
# These worked solutions carry out exact rational elimination on a three-loop DC resistor circuit, demonstrate how a zero diagonal entry breaks naive elimination even when the equations have a unique intersection, and count the exact arithmetic operations inside the triple `for` loop to verify the cubic $\mathcal{O}(n^3)$ scaling law.
#
# ---
#
# ## Exercise 3.1 [Verify]: Three-Loop DC Resistor Circuit
#
# ### Goal and Step-by-Step Hand Elimination
# Applying Kirchhoff's voltage law around three coupled resistor meshes produces the $3 \times 3$ linear system
#
# $$\begin{bmatrix} 5 & -2 & 0 \\ -2 & 6 & -3 \\ 0 & -3 & 7 \end{bmatrix} \begin{bmatrix} I_1 \\ I_2 \\ I_3 \end{bmatrix} = \begin{bmatrix} 12 \\ 0 \\ -4 \end{bmatrix}.$$
#
# Carrying exact fractions through forward elimination and back-substitution:
#
# 1. **Eliminate column 0 below pivot** $U_{00} = 5$: Multiplier $m_{10} = -2 / 5 = -0.4$ (Row 2 already has a zero in column 0). Updating Row 1 gives
#    $U_{11} = 6 - (-0.4)(-2) = 5.2 = \frac{26}{5}$, $U_{12} = -3 - (-0.4)(0) = -3$, and $\tilde{b}_1 = 0 - (-0.4)(12) = 4.8 = \frac{24}{5}$.
# 2. **Eliminate column 1 below pivot** $U_{11} = 26 / 5$: Multiplier $m_{21} = \frac{-3}{26 / 5} = -\frac{15}{26}$. Updating Row 2 gives
#    $U_{22} = 7 - \bigl(-\frac{15}{26}\bigr)(-3) = 7 - \frac{45}{26} = \frac{137}{26}$ and $\tilde{b}_2 = -4 - \bigl(-\frac{15}{26}\bigr)\bigl(\frac{24}{5}\bigr) = -4 + \frac{72}{26} = -\frac{32}{26}$.
# 3. **Back-substitute from bottom to top:**
#    - $I_3 = \tilde{b} _2 / U_{22} = (-32 / 26) / (137 / 26) = -\frac{32}{137} \approx -0.233577\ \text{A}$ (the minus sign simply means Loop 3 flows opposite to our assumed clockwise arrow).
#    - $I_2 = \bigl(\frac{24}{5} - (-3)(-\frac{32}{137})\bigr) / \bigl(\frac{26}{5}\bigr) = \frac{108}{137} \approx 0.788321\ \text{A}$.
#    - $I_1 = \bigl(12 - (-2)(\frac{108}{137})\bigr) / 5 = \frac{372}{137} \approx 2.715328\ \text{A}$.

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
print("Max KVL voltage mismatch (V):", f"{linear.residual_norm(A_ckt, I_nm, b_ckt):.3e}")

assert np.allclose(I_nm, I_hand, atol=1e-14)
assert np.allclose(I_nm, I_sp, atol=1e-14)

# %% [markdown]
# ### What the Numbers Mean in Practice
# Every mesh voltage balance closes to machine zero ( $< 10^{-15}\ \text{V}$ ), and our plain nested loops match both the exact fractions $(372, 108, -32)/137$ and `scipy.linalg.solve` to 15 decimal digits.
#
# ---
#
# ## Exercise 3.2 [Diagnose]: Zero Diagonal Pivot on a Perfectly Solvable $2 \times 2$ System
#
# ### Goal and Algebraic Diagnosis
# Consider the two perpendicular/well-posed equations $0 x_1 + 2 x_2 = 6$ and $3 x_1 + 4 x_2 = 18$. By inspection, Row 0 immediately says $x_2 = 3$, and substituting into Row 1 gives $3 x_1 + 12 = 18 \implies x_1 = 2$. Yet naive Gaussian elimination blindly tries to divide by the top-left entry $U_{00} = 0$ at step $k = 0$, crashing with `ZeroDivisionError`. Swapping the order in which we write the two equations puts $3$ on the pivot without altering the physical solution at all.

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
# ### What the Numbers Mean in Practice
# The order in which an engineer numbers balance equations is completely arbitrary, so a reliable linear solver must never depend on which equation happens to sit in Row 0. That observation directly motivates **partial pivoting** (`gaussian_elimination_pivoting`) in Lesson 04.
#
# ---
#
# ## Exercise 3.3 [Extend]: Counting Exact Multiplications and Divisions vs. $\frac{2}{3}n^3 + n^2$
#
# ### Goal and Operation-Count Derivation
# Inside forward elimination (`k = 0 .. n-2`, `i = k+1 .. n-1`), each row update computes 1 division (`factor = U[i, k] / U[k, k]`), `n - 1 - k` multiplications across the remaining matrix columns, and 1 multiplication on the right-hand side `rhs[i]`. Summing over $m = n - k$ from $2$ to $n$:
#
# $$N_{\text{elim, mul/div}} = \sum_{k=0}^{n-2} (n - 1 - k)(n - k + 1) = \frac{n^3}{3} + \frac{n^2}{2} - \frac{5 n}{6}, \qquad N_{\text{back, mul/div}} = \sum_{i=0}^{n-1} (n - i) = \frac{n^2 + n}{2}.$$
#
# Adding the two stages gives exact total multiplications + divisions equal to $\frac{1}{3}n^3 + n^2 - \frac{1}{3}n$. Since each inner multiplication is paired with one subtraction, total floating-point operations (`mul/div + add/sub`) grow as $\frac{2}{3}n^3 + \mathcal{O}(n^2)$: doubling $n$ multiplies forward-elimination work by $2^3 = 8$, while back-substitution only grows by $2^2 = 4$.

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
for n_val in sizes:
    e_ops, b_ops = count_gauss_mul_div(n_val)
    total_ops = e_ops + b_ops
    op_rows.append([n_val, e_ops, b_ops, total_ops, f"{total_ops / ((n_val**3) / 3.0):.4f}"])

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
axes[1].set_xticks(sizes)
axes[1].set_xticklabels([str(s) for s in sizes])
axes[1].xaxis.minorticks_off()
axes[1].set_xlabel("System size $n$")
axes[1].set_ylabel("Multiplications + divisions")
axes[1].legend(loc="upper left")
panel_label(axes[1], "(b)", "Cubic growth of elimination arithmetic")

show_figure(fig, "solution_03")

# %% [markdown]
# **Figure S3.1.** (a) Steady-state loop currents $(I_1, I_2, I_3) = (2.715, 0.788, -0.234)\ \text{A}$ in the three-loop resistor network. (b) Exact count of multiplications and divisions converging asymptotically to $n^3 / 3$ (giving $\frac{2}{3}n^3$ total floating-point operations when paired with each inner subtraction).
#
# ### How to Read Figure S3.1
# - **Panel (a):** Loop 1 (driven directly by the $+12\ \text{V}$ source) carries $+2.715\ \text{A}$, coupling through the $2\ \Omega$ shared resistor to drive $+0.788\ \text{A}$ in Loop 2, while the opposing $-4\ \text{V}$ source pulls Loop 3 weakly negative ( $-0.234\ \text{A}$ ).
# - **Panel (b):** At $n = 80$, forward elimination performs $173{,}800$ multiplications/divisions while back-substitution performs only $3{,}240$ (less than 2% of the total).
# - **Key Takeaway:** Because elimination costs $\mathcal{O}(n^3)$ while back-substitution costs only $\mathcal{O}(n^2)$, `scipy.linalg.lu_factor` + `lu_solve` lets you factor $\mathbf{A}$ once and solve dozens of new load vectors $\mathbf{b}$ almost for free.
