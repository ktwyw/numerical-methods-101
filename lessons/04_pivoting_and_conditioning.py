# %% [markdown]
# # Lesson 04: Partial Pivoting and Ill-Conditioning
#
# **Part II — Small Linear Systems** | **Prerequisites:** Lesson 03 | **Study Time:** ~50 min | **Worked Solutions:** [04_solutions.ipynb](../solutions/04_solutions.ipynb)
#
# ## 1. Learning Objectives and Engineering Problem
#
# **Engineering Problem:** Two steel cables support a $1000\ \text{N}$ instrument package on a planar
# bracket. First, if one cable happens to be purely horizontal ( $\cos 90^\circ = 0$ ), naive Gaussian
# elimination divides by a zero pivot even though the forces are completely well-defined. Second, what
# if the two cables are attached at nearly the *same* angle ( $30.0^\circ$ and $30.1^\circ$ )? Then row
# swapping cannot save you — a $0.1\%$ sensor uncertainty in the load swings the computed cable
# tensions by huge amounts.
#
# This lesson separates **an algorithm mistake** (forgetting to swap rows — cured completely by
# **partial pivoting**) from **a physical geometry problem** (nearly parallel equations — measured by
# the **condition number** $\kappa(\mathbf{A})$ ).
#
# By the end of this lesson you will be able to:
# 1. Implement **partial pivoting** by scanning column $k$ in a `for` loop and swapping the largest
#    entry onto the diagonal before dividing.
# 2. Explain why dividing by a tiny pivot $10^{-17}$ without row swapping destroys `float64` answers
#    on Forsythe and Moler's classic $2 \times 2$ test system.
# 3. Interpret the **condition number** $\kappa(\mathbf{A})$ (`np.linalg.cond`) geometrically as how
#    nearly parallel the equations are, and estimate how many decimal digits can be lost ( $\approx \log_{10}\kappa$ ).
#
# ## 2. Physical Principles and Geometric Picture
#
# Horizontal and vertical force equilibrium $\sum F_x = 0$, $\sum F_y = W$ for two cables at angles
# $\theta_1, \theta_2$ from the horizontal gives:
#
# $$
# \begin{bmatrix} \cos\theta_1 & -\cos\theta_2 \\ \sin\theta_1 & \sin\theta_2 \end{bmatrix}
# \begin{bmatrix} T_1 \\ T_2 \end{bmatrix}
# = \begin{bmatrix} 0 \\ W \end{bmatrix}. \tag{4.1}
# $$
#
# Meanwhile, consider Forsythe and Moler's $2 \times 2$ benchmark with a tiny top-left entry
# $\varepsilon = 10^{-18}$:
#
# $$
# \begin{bmatrix} 10^{-18} & 1 \\ 1 & 1 \end{bmatrix}
# \begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
# = \begin{bmatrix} 1 \\ 2 \end{bmatrix}, \qquad
# x_1^{\text{exact}} = \frac{1}{1 - 10^{-18}} \approx 1.0, \quad x_2^{\text{exact}} \approx 1.0. \tag{4.2}
# $$
#
# | Symbol | Meaning | Units |
# | :--- | :--- | :--- |
# | $T_1, T_2, W$ | Cable tensions and suspended payload weight | $\text{N}$ |
# | $\lvert m_{ik}\rvert \le 1$ | Multiplier bound guaranteed once the largest column entry is swapped onto the pivot | Dimensionless |
# | $\kappa(\mathbf{A})$ | Matrix condition number ( $\kappa \ge 1$; $\kappa = 1$ orthogonal, $\kappa \gg 1$ nearly singular) | Dimensionless |
#
# ### By-Hand Walkthrough: Why Tiny Pivots Fail Without Swapping
#
# 1. **Without swapping on (4.2):** Multiplier is $m_{10} = 1 / 10^{-18} = 10^{18}$. Row 1 becomes
#    $U_{11} = 1 - 10^{18}(1)$ and $\tilde{b}_1 = 2 - 10^{18}(1)$. In 16-digit `float64`, both round
#    to **exact** $-10^{18}$, giving $x_2 = (-10^{18})/(-10^{18}) = 1.0$ and then
#    $x_1 = (1.0 - 1.0)/10^{-18} = 0.0$ ( $100\%$ **wrong** — $x_1$ should be $1.0$ ).
# 2. **With partial pivoting (swap Row 0 and Row 1 first):** Pivot is $1.0$, multiplier is
#    $m_{10} = 10^{-18}/1 = 10^{-18} \le 1$. Then $U_{11} = 1 - 10^{-18} \approx 1.0$,
#    $\tilde{b}_1 = 1 - 2 \times 10^{-18} \approx 1.0$, giving $x_2 = 1.0$ and $x_1 = 2.0 - 1.0 = 1.0$
#    (**all 16 digits accurate**).
#
# ## 3. Inside the Algorithm: A Plain-Loop Function
#
# Adding partial pivoting to Lesson 03's loop takes just six lines that find the largest entry in
# column `k` at or below row `k` and swap rows:

# %%
def gauss_elim_with_pivoting(A_in, b_in) -> np.ndarray:
    """Gaussian elimination with partial row pivoting in plain loops."""
    U = np.array(A_in, dtype=float, copy=True)
    rhs = np.array(b_in, dtype=float, copy=True)
    n = len(rhs)

    for k in range(n - 1):
        # Scan column k from row k..n-1 for the largest absolute pivot
        pivot_row = k
        for r in range(k + 1, n):
            if abs(U[r, k]) > abs(U[pivot_row, k]):
                pivot_row = r
        if pivot_row != k:
            U[[k, pivot_row], :] = U[[pivot_row, k], :]
            rhs[k], rhs[pivot_row] = rhs[pivot_row], rhs[k]

        for i in range(k + 1, n):
            factor = U[i, k] / U[k, k]
            U[i, k] = 0.0
            for j in range(k + 1, n):
                U[i, j] = U[i, j] - factor * U[k, j]
            rhs[i] = rhs[i] - factor * rhs[k]

    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        s = 0.0
        for j in range(i + 1, n):
            s = s + U[i, j] * x[j]
        x[i] = (rhs[i] - s) / U[i, i]
    return x


from nm101 import linear

A_tiny = np.array([[1e-18, 1.0], [1.0, 1.0]])
b_tiny = np.array([1.0, 2.0])

x_no_pivot = linear.gaussian_elimination(A_tiny, b_tiny)
x_pivoted = gauss_elim_with_pivoting(A_tiny, b_tiny)
print(f"Naive (no swap) : x = {x_no_pivot}  <-- x1 wiped out to 0.0")
print(f"Partial pivoting: x = {x_pivoted}  <-- exact [1.0, 1.0]")

assert x_no_pivot[0] == 0.0
assert np.allclose(x_pivoted, [1.0, 1.0], atol=1e-15)

# %% [markdown]
# ### Common Beginner Pitfalls
#
# - **Confusing a bad pivot with an ill-conditioned matrix:** Notice `np.linalg.cond(A_tiny)` is only
#   $\approx 2.62$ — the lines $x_2 = 1$ and $x_1 + x_2 = 2$ cross at a healthy $45^\circ$ angle. Only
#   the *unswapped algorithm* failed.
# - **Trusting a tiny residual when** $\kappa(\mathbf{A})$ **is huge:** When two lines are nearly parallel
#   ( $\kappa = 10^8$ ), an answer far from the true intersection can still sit almost on both lines
#   (giving a deceptively tiny residual $\mathbf{A}\hat{\mathbf{x}} - \mathbf{b}$ ).
#
# ## 4. Using `nm101` Alongside SciPy and Visualizing the Geometry
#
# `scipy.linalg.solve` automatically uses partial pivoting (via LAPACK's `dgesv`). Let us sweep a
# two-cable bracket where cable 1 stays at $\theta_1 = 30^\circ$ while cable 2 rotates toward the
# *opposite* collinear direction ( $\theta_2 \to -30^\circ$, i.e. lines becoming parallel in $(T_1, T_2)$ )
# and inspect `np.linalg.cond`.

# %%
from scipy.linalg import solve as scipy_solve

# Compare well-conditioned perpendicular cables vs nearly collinear cables
W = 1000.0
rows = []
gaps_deg = np.logspace(1.7, -6.0, 30)  # angle separation from collinear degeneracy
conds = []
sens_err = []

for gap in gaps_deg:
    # Two equations: x1 + x2 = 2 and x1 + (1 + delta) x2 = 2 + delta, true solution [1, 1]
    delta = math.radians(gap)
    A_sys = np.array([[1.0, 1.0], [1.0, 1.0 + delta]])
    b_sys = np.array([2.0, 2.0 + delta])
    # Add a tiny 1e-6 sensor perturbation to b_sys[1]
    b_noisy = np.array([2.0, 2.0 + delta + 1e-6])
    x_clean = linear.gaussian_elimination_pivoting(A_sys, b_sys)
    x_noisy = scipy_solve(A_sys, b_noisy)
    kappa = np.linalg.cond(A_sys)
    rel_shift = np.linalg.norm(x_noisy - x_clean) / np.linalg.norm(x_clean)
    conds.append(kappa)
    sens_err.append(rel_shift)
    if gap in (gaps_deg[0], gaps_deg[10], gaps_deg[20], gaps_deg[-1]):
        rows.append([f"{gap:.3f}", f"{kappa:.2e}", f"{rel_shift * 100:.3f}%"])

print_table(rows, ["Angle gap (deg)", "cond(A)", "Solution shift from 1e-6 load noise"])
assert abs(linear.condition_number_2(A_tiny) - np.linalg.cond(A_tiny)) < 1e-12
assert conds[-1] > 1e8

fig, axes = figure(1, 2)

# Panel (a): Well-conditioned crossing lines vs nearly parallel ill-conditioned lines
xg = np.linspace(0.0, 2.0, 100)
axes[0].plot(xg, 2.0 - xg, color=COLORS["cobalt"], lw=1.9, label="$x_1 + x_2 = 2$")
axes[0].plot(xg, 2.0 * xg, "--", color=COLORS["teal"], lw=1.7, label="Well-angled: $-2x_1 + x_2 = 0$ ($\\kappa \\approx 2$)")
axes[0].plot(xg, (2.08 - xg) / 1.08, "-.", color=COLORS["crimson"], lw=1.7, label="Nearly parallel: $x_1 + 1.08 x_2 = 2.08$ ($\\kappa \\approx 52$)")
axes[0].plot(1.0, 1.0, "o", color=COLORS["navy"], ms=6.5, label="Exact intersection $(1, 1)$")
axes[0].set_xlabel("Unknown $x_1$")
axes[0].set_ylabel("Unknown $x_2$")
axes[0].set_ylim(0.0, 2.2)
axes[0].legend(loc="upper right", fontsize=7.6)
panel_label(axes[0], "(a)", "Crisp intersection vs. grazing lines")

# Panel (b): Relative solution amplification tracks cond(A) * relative_input_noise
rel_input_noise = 1e-6 / np.sqrt(8.0)
axes[1].loglog(conds, sens_err, "o-", color=COLORS["crimson"], ms=3.8, lw=1.5, label="Measured $\\|\\Delta x\\| / \\|x\\|$")
axes[1].loglog(conds, np.array(conds) * rel_input_noise, "--", color=COLORS["navy"], lw=1.3, label="Bound $\\kappa(\\mathbf{A}) \\cdot \\|\\Delta b\\|/\\|b\\|$")
axes[1].set_xlabel("Condition number $\\kappa(\\mathbf{A})$")
axes[1].set_ylabel("Relative error in solution $\\|\\Delta x\\| / \\|x\\|$")
axes[1].legend(loc="upper left")
panel_label(axes[1], "(b)", "Error magnification proportional to $\\kappa(\\mathbf{A})$")

show_figure(fig, "lesson_04_pivoting_conditioning")

# %% [markdown]
# **Figure 4.1.** (a) Two lines crossing at a wide angle fix $(1, 1)$ tightly, whereas two nearly
# parallel lines ( $x_1 + x_2 = 2$ and $x_1 + 1.08 x_2 = 2.08$ ) create a long grazing zone where a tiny
# vertical nudge slides the intersection sideways. (b) Relative change in the solved vector under a
# fixed $10^{-6}$ perturbation in $\mathbf{b}$, tracking the theoretical ceiling
# $\kappa(\mathbf{A}) \lVert\Delta\mathbf{b}\rVert / \lVert\mathbf{b}\rVert$ across seven decades.
#
# ### How to Read Figure 4.1
# - **Rule of thumb for accurate digits:** If `np.linalg.cond(A)` is $10^k$, expect up to **$k$
#   decimal digits** of input uncertainty (or `float64`'s 16 digits) to be lost in $\mathbf{x}$.
#
# ## 5. Summary and Self-Check Questions
#
# - **Partial pivoting** swaps the largest entry in column $k$ onto the pivot so all multipliers satisfy $\lvert m_{ik}\rvert \le 1$, preventing division by zero or accidental tiny-pivot wipeout.
# - **Condition number** $\kappa(\mathbf{A}) \ge 1$ is a property of the **physical equations**, not the solver: $\frac{\lVert\Delta\mathbf{x}\rVert}{\lVert\mathbf{x}\rVert} \le \kappa(\mathbf{A})\frac{\lVert\Delta\mathbf{b}\rVert}{\lVert\mathbf{b}\rVert}$.
# - Check `np.linalg.cond(A)` whenever physical measurements enter $\mathbf{A}$ or $\mathbf{b}$; if $\kappa(\mathbf{A}) > 10^{12}$, redesign the sensor placement or scaling before trusting the answer.
#
# <details>
# <summary>Self-Check 1: Can partial pivoting fix an ill-conditioned matrix with cond(A) = 1e14?</summary>
#
# No. Partial pivoting fixes **algorithmic instability** (bad row ordering when $\kappa(\mathbf{A})$
# is small), whereas $\kappa(\mathbf{A}) = 10^{14}$ means the equations themselves are nearly linearly
# dependent, leaving at most $16 - 14 \approx 2$ reliable digits in `float64`.
# </details>
#
# <details>
# <summary>Self-Check 2: What is the smallest possible value of cond(A), and what kind of matrix achieves it?</summary>
#
# $\kappa(\mathbf{A}) = 1$, achieved by orthogonal matrices (pure rotations/reflections) and nonzero
# scalar multiples of the identity matrix $\mathbf{I}$, whose rows are mutually perpendicular with equal norms.
# </details>
#
# <details>
# <summary>Self-Check 3: If your pressure sensors have 3 digits of accuracy (0.1% noise) and cond(A) = 500, how accurate is the solved flow vector?</summary>
#
# Noise can be magnified up to $500 \times 0.1\% = 50\%$, leaving barely **1 reliable digit** despite
# using 16-digit `float64` arithmetic.
# </details>
#
# ## 6. Exercises
#
# **Exercise 4.1 [Verify]:** Solve the $3 \times 3$ system with a zero top-left pivot
# $\mathbf{A} = [[0, 2, 1], [4, 1, -1], [2, -1, 3]]$, $\mathbf{b} = [8, 5, 9]$ by hand using row
# swapping, then confirm `nm101.linear.gaussian_elimination_pivoting` and `scipy.linalg.solve` match
# to machine precision.
#
# **Exercise 4.2 [Diagnose]:** Solve equation (4.1) for a $W = 1000\ \text{N}$ payload supported by
# two cables at $\theta_1 = 45^\circ$ and $\theta_2 = 45^\circ$ (symmetric V-sling) versus a nearly
# degenerate rig where both cables pull up-and-right on the same side ( $\theta_1 = 45.0^\circ$, so replace $-\cos\theta_2$ by $+\cos\theta_2$ for a second cable at $\theta_2 = 45.2^\circ$ ). Compare `np.linalg.cond` and the cable tensions when the horizontal wind load fluctuates from $0$ to $5\ \text{N}$.
#
# **Exercise 4.3 [Extend]:** Build the $n \times n$ Hilbert matrix $H_{ij} = 1 / (i + j + 1)$ for
# $n = 2, 4, 6, 8, 10$ with right-hand side $\mathbf{b} = \mathbf{H}\mathbf{1}$ (true solution all
# ones). Use `scipy.linalg.solve` to compute $\hat{\mathbf{x}}$, print `np.linalg.cond(H)`, the
# forward error $\max\lvert\hat{\mathbf{x}} - \mathbf{1}\rvert$, and the residual
# $\max\lvert\mathbf{H}\hat{\mathbf{x}} - \mathbf{b}\rvert$, verifying that the residual stays near
# $10^{-16}$ even when the forward error loses 10+ digits.
#
# ### References
# - Chapra, S. C., & Canale, R. P. (2021). *Numerical Methods for Engineers* (8th ed., §§9.3 & 10.3). McGraw-Hill.
# - Forsythe, G. E., & Moler, C. B. (1967). *Computer Solution of Linear Algebraic Systems* (Ch. 8–13). Prentice-Hall.
# - Strang, G. (2016). *Introduction to Linear Algebra* (5th ed., §11.1). Wellesley-Cambridge Press.
