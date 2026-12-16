# %% [markdown]
# # Lesson 03: Naive Gaussian Elimination and Back-Substitution
#
# **Part II — Small Linear Systems** | **Prerequisites:** Lesson 00, $2\times 2$ and $3\times 3$ linear equations | **Study Time:** ~50 min | **Worked Solutions:** [03_solutions.ipynb](../solutions/03_solutions.ipynb)
#
# ## 1. Learning Objectives and Engineering Problem
#
# **Engineering Problem:** Three well-stirred mixing tanks in a water-treatment pilot plant are
# connected by feed and recycle pipes. Given the salt feed rates into each tank, what are the
# steady-state salt concentrations $c_1, c_2, c_3$ ( $\text{kg/m}^3$ ) in the three tanks?
#
# Writing "salt flow in $=$ salt flow out" for each tank produces three coupled linear equations in
# three unknowns, $\mathbf{A}\mathbf{c} = \mathbf{b}$. Solving by Cramer's determinants takes more
# than $n (n - 1) \cdots 1$ factorial operations and breaks completely beyond $n = 4$; **Gaussian elimination** systematically
# turns $\mathbf{A}$ into a clean upper-triangular staircase in $\frac{2}{3}n^3$ operations so we can
# read off the unknowns from the bottom row up.
#
# By the end of this lesson you will be able to:
# 1. Formulate a steady-state multi-unit engineering balance as a matrix equation $\mathbf{A}\mathbf{x} = \mathbf{b}$.
# 2. Trace **forward elimination** and **back-substitution** by hand on a $3 \times 3$ system and
#    translate every row operation directly into plain nested `for` loops.
# 3. Verify your solution both by substituting back into the residual $\mathbf{A}\mathbf{x} - \mathbf{b}$
#    and by calling `scipy.linalg.solve`.
#
# ## 2. Physical Principles and Geometric Picture
#
# Consider three stirred tanks connected in series with recycle streams:
# - **Tank 1** receives fresh feed ( $20\ \text{kg/min}$ salt) plus $1\ \text{m}^3/\text{min}$ recycle
#   from Tank 2, and discharges $4\ \text{m}^3/\text{min}$: $4 c_1 - c_2 = 20$.
# - **Tank 2** receives $2\ \text{m}^3/\text{min}$ from Tank 1 plus $1\ \text{m}^3/\text{min}$ recycle
#   from Tank 3, and discharges $5\ \text{m}^3/\text{min}$: $-2 c_1 + 5 c_2 - c_3 = 10$ (with $10\ \text{kg/min}$ side dosing).
# - **Tank 3** receives $2\ \text{m}^3/\text{min}$ from Tank 2 and discharges $4\ \text{m}^3/\text{min}$
#   (plus $22\ \text{kg/min}$ side dosing): $-2 c_2 + 4 c_3 = 22$.
#
# In matrix form $\mathbf{A}\mathbf{c} = \mathbf{b}$:
#
# $$
# \begin{bmatrix} 4 & -1 & 0 \\ -2 & 5 & -1 \\ 0 & -2 & 4 \end{bmatrix}
# \begin{bmatrix} c_1 \\ c_2 \\ c_3 \end{bmatrix}
# = \begin{bmatrix} 20 \\ 10 \\ 22 \end{bmatrix}. \tag{3.1}
# $$
#
# Geometrically, each row of (3.1) is a flat plane in $(c_1, c_2, c_3)$ space, and the solution is
# the single point where all three planes intersect.
#
# | Symbol | Meaning | Units |
# | :--- | :--- | :--- |
# | $\mathbf{A}$ | $n \times n$ flow-rate coefficient matrix | $\text{m}^3/\text{min}$ |
# | $\mathbf{c} = [c_1, c_2, c_3]^\top$ | Unknown steady-state tank concentrations | $\text{kg/m}^3$ |
# | $\mathbf{b}$ | External salt mass-addition rates | $\text{kg/min}$ |
# | $m_{ik} = U_{ik} / U_{kk}$ | Row multiplier used to zero column $k$ in row $i > k$ | Dimensionless |
#
# ### By-Hand Elimination Walkthrough
#
# 1. **Eliminate column 0 below pivot** $U_{00} = 4$: Multiplier for row 1 is $m_{10} = (-2)/4 = -0.5$.
#    Subtract $(-0.5) \times \text{Row 0}$ from Row 1:
#    new Row 1 becomes $[0,\ 5 - (-0.5)(-1),\ -1] = [0,\ 4.5,\ -1]$ with RHS $10 - (-0.5)(20) = 20$.
# 2. **Eliminate column 1 below pivot** $U_{11} = 4.5$: Multiplier for row 2 is $m_{21} = (-2)/4.5 = -4/9$.
#    Subtract $(-4/9) \times \text{Row 1}$ from Row 2:
#    new $U_{22} = 4 - (-4/9)(-1) = 32/9$, new RHS $22 - (-4/9)(20) = 278/9$.
# 3. **Back-substitute upward:**
#    $c_3 = (278/9) / (32/9) = 278/32 = 8.6875\ \text{kg/m}^3$,
#    $c_2 = (20 - (-1)(8.6875)) / 4.5 = 6.3750\ \text{kg/m}^3$,
#    $c_1 = (20 - (-1)(6.3750)) / 4 = 6.59375\ \text{kg/m}^3$.
#
# ## 3. Inside the Algorithm: A Plain-Loop Function
#
# Look how each line of our by-hand procedure maps 1-to-1 onto three nested `for` loops:

# %%
def simple_gauss_elim(A_in, b_in):
    """Forward elimination + back-substitution in plain nested for loops."""
    U = np.array(A_in, dtype=float, copy=True)
    rhs = np.array(b_in, dtype=float, copy=True)
    n = len(rhs)

    # 1. Forward elimination: create zeros below diagonal U[k, k]
    for k in range(n - 1):
        for i in range(k + 1, n):
            factor = U[i, k] / U[k, k]
            U[i, k] = 0.0
            for j in range(k + 1, n):
                U[i, j] = U[i, j] - factor * U[k, j]
            rhs[i] = rhs[i] - factor * rhs[k]

    # 2. Back-substitution: solve from bottom row n - 1 up to row 0
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        known_sum = 0.0
        for j in range(i + 1, n):
            known_sum = known_sum + U[i, j] * x[j]
        x[i] = (rhs[i] - known_sum) / U[i, i]
    return x, U, rhs


A_tanks = np.array([[4.0, -1.0, 0.0], [-2.0, 5.0, -1.0], [0.0, -2.0, 4.0]])
b_tanks = np.array([20.0, 10.0, 22.0])

c_loop, U_stair, rhs_stair = simple_gauss_elim(A_tanks, b_tanks)
print("Upper-triangular U after forward elimination:\n", np.round(U_stair, 4))
print("Modified RHS:", np.round(rhs_stair, 4))
print_table(
    [[f"Tank {i+1}", f"{c_loop[i]:.5f}", f"{(A_tanks @ c_loop)[i]:.5f}", f"{b_tanks[i]:.5f}"] for i in range(3)],
    ["Unit", "c_i (kg/m^3)", "(A c)_i (kg/min)", "b_i (kg/min)"],
)

assert np.allclose(c_loop, [6.59375, 6.375, 8.6875], atol=1e-14)
assert abs(U_stair[2, 2] - 32.0 / 9.0) < 1e-14

# %% [markdown]
# ### Common Beginner Pitfalls
#
# - **Forgetting to update the right-hand side `rhs[i]`:** Every row subtraction must be applied to
#   both `U[i, :]` and `rhs[i]`, otherwise the equation changes.
# - **Computing** $\mathbf{A}^{-1}$ **first (`np.linalg.inv(A) @ b`):** Never invert a matrix just to
#   solve $\mathbf{A}\mathbf{x} = \mathbf{b}$ — matrix inversion does $3\times$ more arithmetic and
#   accumulates extra rounding error. Always call `scipy.linalg.solve(A, b)`.
# - **Zero on the diagonal `U[k, k] == 0`:** Naive elimination divides by `U[k, k]`, which crashes if
#   a zero sits on the pivot even when the system is perfectly solvable (fixed in Lesson 04).
#
# ## 4. Using `nm101` Alongside SciPy and Visualizing the Geometry
#
# Let us verify `nm101.linear.gaussian_elimination` against `scipy.linalg.solve`, and visualize both
# a $2 \times 2$ line-intersection geometry and the $\frac{2}{3}n^3$ operation count scaling.

# %%
from scipy.linalg import solve as scipy_solve

from nm101 import linear

c_nm = linear.gaussian_elimination(A_tanks, b_tanks)
c_sp = scipy_solve(A_tanks, b_tanks)
print(f"Max difference |nm101 - scipy.linalg.solve| = {np.max(np.abs(c_nm - c_sp)):.2e}")
print(f"Equation residual max |A c - b|             = {linear.residual_norm(A_tanks, c_nm, b_tanks):.2e}")

assert np.allclose(c_nm, c_sp, atol=1e-14)
assert linear.residual_norm(A_tanks, c_nm, b_tanks) < 1e-13

fig, axes = figure(1, 2)

# Panel (a): Geometric picture on a 2-tank sub-problem (4 c1 - c2 = 20 and -2 c1 + 5 c2 = 18.6875)
c1_vals = np.linspace(3.0, 9.0, 200)
line_row0 = 4.0 * c1_vals - 20.0
line_row1 = (18.6875 + 2.0 * c1_vals) / 5.0
axes[0].plot(c1_vals, line_row0, color=COLORS["cobalt"], lw=1.8, label="Tank 1 balance: $4c_1 - c_2 = 20$")
axes[0].plot(c1_vals, line_row1, color=COLORS["teal"], lw=1.8, label="Tank 2 balance: $-2c_1 + 5c_2 = 18.69$")
axes[0].axhline(c_nm[1], color=COLORS["crimson"], ls="--", lw=1.3, label=f"Eliminated staircase: $c_2 = {c_nm[1]:.3f}$")
axes[0].plot(c_nm[0], c_nm[1], "o", color=COLORS["navy"], ms=7)
axes[0].set_xlabel("Concentration $c_1$ ($\\mathrm{kg/m^3}$)")
axes[0].set_ylabel("Concentration $c_2$ ($\\mathrm{kg/m^3}$)")
axes[0].legend(loc="upper left")
panel_label(axes[0], "(a)", "Elimination turns tilted lines horizontal")

# Panel (b): Arithmetic operation counts — forward elimination (2/3 n^3) vs back-substitution (n^2)
n_sizes = np.array([3, 5, 10, 20, 50, 100, 200], dtype=float)
ops_elim = (2.0 / 3.0) * (n_sizes**3)
ops_back = n_sizes**2
axes[1].loglog(n_sizes, ops_elim, "o-", color=COLORS["crimson"], ms=4.5, lw=1.6, label="Forward elimination $\\approx \\frac{2}{3}n^3$")
axes[1].loglog(n_sizes, ops_back, "s--", color=COLORS["cobalt"], ms=4.5, lw=1.5, label="Back-substitution $\\approx n^2$")
slope_triangle(axes[1], 20.0, 8e3, 3.0, width_decades=0.6, label="slope $3$", above=True)
axes[1].set_xlabel("Number of equations $n$")
axes[1].set_ylabel("Floating-point operations")
axes[1].legend(loc="upper left")
panel_label(axes[1], "(b)", "Elimination cost $\\frac{2}{3}n^3$ vs. back-solve $n^2$")

show_figure(fig, "lesson_03_gaussian_elimination")

# %% [markdown]
# **Figure 3.1.** (a) Geometric meaning of forward elimination on the Tank 1–Tank 2 slice: replacing
# Row 1 by a combination of Row 0 and Row 1 rotates the green balance line into the horizontal
# dashed red line $c_2 = 6.375\ \text{kg/m}^3$ without moving the intersection point. (b) Operation
# count scaling: forward elimination grows cubically as $\frac{2}{3}n^3$, whereas back-substitution
# grows only quadratically as $n^2$.
#
# ### How to Read Figure 3.1
# - **Panel (a)** explains why row operations preserve the true solution: adding a multiple of one
#   equation to another pivots the plane around the common intersection point until one coordinate
#   stands alone.
# - **Panel (b)** shows that at $n = 200$, elimination takes $\approx 5.3 \times 10^6$ operations while
#   back-substitution takes only $4 \times 10^4$ ( $133\times$ cheaper).
#
# ## 5. Summary and Self-Check Questions
#
# - **Forward elimination** uses row multipliers $m_{ik} = U_{ik} / U_{kk}$ to clear zeros below the diagonal in $\frac{2}{3}n^3$ operations.
# - **Back-substitution** solves the upper-triangular system $\mathbf{U}\mathbf{x} = \tilde{\mathbf{b}}$ from the bottom up in $n^2$ operations.
# - Always verify any linear solve by checking that the residual norm $\max_i \lvert (\mathbf{A}\mathbf{x} - \mathbf{b}) _i \rvert$ is near machine zero.
#
# <details>
# <summary>Self-Check 1: If doubling the number of tanks from 50 to 100 takes 1 ms at n = 50, roughly how long does forward elimination take at n = 100?</summary>
#
# Because $\frac{2}{3}n^3$ scales with the **cube** of $n$, doubling $n$ multiplies arithmetic work
# by $2^3 = 8$, taking roughly **8 ms**.
# </details>
#
# <details>
# <summary>Self-Check 2: Why do we start back-substitution at the last row n - 1 instead of row 0?</summary>
#
# In an upper-triangular matrix $\mathbf{U}$, only the last row has a **single** unknown
# $U_{n-1,n-1} x_{n-1} = \tilde{b} _{n-1}$; once $x_{n-1}$ is known, row $n - 2$ has only one remaining
# unknown $x_{n-2}$, and so on up to $x_0$.
# </details>
#
# <details>
# <summary>Self-Check 3: Does a tiny residual A x - b ALWAYS guarantee that x is close to the exact answer?</summary>
#
# Almost always for well-behaved systems, **except** when the equations are nearly parallel
# (ill-conditioned), which we diagnose in Lesson 04.
# </details>
#
# ## 6. Exercises
#
# **Exercise 3.1 [Verify]:** Apply Kirchhoff's voltage law to a three-loop DC resistor circuit:
# $5 I_1 - 2 I_2 = 12$, $-2 I_1 + 6 I_2 - 3 I_3 = 0$, and $-3 I_2 + 7 I_3 = -4$ (currents in amperes).
# Perform forward elimination and back-substitution by hand, then verify your loop currents against
# `nm101.linear.gaussian_elimination` and `scipy.linalg.solve`.
#
# **Exercise 3.2 [Diagnose]:** Consider the perfectly solvable $2 \times 2$ system $0 \cdot x_1 + 2 x_2 = 6$
# and $3 x_1 + 4 x_2 = 18$ (whose unique solution by inspection is $x_2 = 3, x_1 = 2$ ). Show that
# `nm101.linear.gaussian_elimination` raises a `ZeroDivisionError`, then swap the two rows first and
# confirm it returns `[2.0, 3.0]`.
#
# **Exercise 3.3 [Extend]:** Write a loop that counts the exact number of multiplications/divisions
# performed inside `simple_gauss_elim` for matrix sizes $n \in \{5, 10, 20, 40\}$ on random diagonally
# dominant systems, and compare the ratio `counted_ops / ((2/3)*n**3 + n**2)` as $n$ grows.
#
# ### References
# - Chapra, S. C., & Canale, R. P. (2021). *Numerical Methods for Engineers* (8th ed., §9.2). McGraw-Hill.
# - Gilat, A., & Subramaniam, V. (2014). *Numerical Methods for Engineers and Scientists* (3rd ed., §4.2). Wiley.
# - Strang, G. (2016). *Introduction to Linear Algebra* (5th ed., §§2.2–2.3). Wellesley-Cambridge Press.
