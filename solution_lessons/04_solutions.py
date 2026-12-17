# %% [markdown]
# # Worked Solutions — Lesson 04: Partial Pivoting and Ill-Conditioning
#
# **Companion Lesson:** [Lesson 04 — Partial Pivoting and Ill-Conditioning](../notebooks/04_pivoting_and_conditioning.ipynb) | **Exercises Covered:** 4.1 [Verify], 4.2 [Diagnose], 4.3 [Extend]
#
# These worked solutions distinguish two very different linear-algebra pitfalls: an **algorithmic** zero/tiny pivot (cured completely by partial row pivoting) versus an **intrinsic physical** ill-conditioning (where nearly parallel equations amplify tiny load perturbations by $\kappa(\mathbf{A})$, and a small residual $\lVert\mathbf{A}\hat{\mathbf{x}} - \mathbf{b}\rVert$ hides a large solution error).
#
# ---
#
# ## Exercise 4.1 [Verify]: $3 \times 3$ System with a Zero Top-Left Pivot
#
# ### Goal and Step-by-Step Pivoted Hand Elimination
# We solve $\mathbf{A}\mathbf{x} = \mathbf{b}$ with $\mathbf{A} = [[0, 2, 1], [4, 1, -1], [2, -1, 3]]$ and $\mathbf{b} = [8, 5, 9]$:
#
# 1. **Column 0 pivot search:** Scanning $\lvert U_{r,0}\rvert$ across rows $r \in \{0, 1, 2\}$ gives $\{0, 4, 2\}$. The largest entry is $4$ in Row 1, so we swap Row 0 $\leftrightarrow$ Row 1 to obtain the augmented matrix
#    $[[4, 1, -1 \mid 5],\ [0, 2, 1 \mid 8],\ [2, -1, 3 \mid 9]]$.
# 2. **Eliminate column 0:** Row 1 already has $0$; for Row 2, $m_{20} = 2 / 4 = 0.5$, transforming Row 2 into
#    $[0,\ -1 - 0.5(1),\ 3 - 0.5(-1) \mid 9 - 0.5(5)] = [0,\ -1.5,\ 3.5 \mid 6.5]$.
# 3. **Column 1 pivot search and elimination:** Scanning $\lvert U_{r,1}\rvert$ across $r \in \{1, 2\}$ gives $\{2.0, 1.5\}$, so Row 1 remains the pivot (notice $\lvert m_{21}\rvert = 0.75 \le 1$, guaranteed by partial pivoting). Using $m_{21} = -1.5 / 2.0 = -0.75$ gives
#    $U_{22} = 3.5 - (-0.75)(1.0) = 4.25 = \frac{17}{4}$ and $\tilde{b}_2 = 6.5 - (-0.75)(8.0) = 12.5 = \frac{25}{2}$.
# 4. **Back-substitution:**
#    $x_3 = \frac{25 / 2}{17 / 4} = \frac{50}{17}$, $x_2 = \frac{8 - 50 / 17}{2} = \frac{43}{17}$, and $x_1 = \frac{5 - 43 / 17 + 50 / 17}{4} = \frac{23}{17}$.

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
print(f"Condition number kappa_2(A) = {linear.condition_number_2(A_ex1):.3f}")

assert np.allclose(x_nm, x_hand, atol=1e-14)
assert np.allclose(x_nm, x_sp, atol=1e-14)

# %% [markdown]
# ### What the Numbers Mean in Practice
# Notice that $\kappa_2(\mathbf{A}) \approx 2.06$ is very close to $1$: the three planes intersect at crisp angles, so once partial pivoting swaps the zero off the diagonal and keeps all multipliers $\lvert m_{ik}\rvert \le 1$, we recover all 16 digits of $(23, 43, 50)/17$.
#
# ---
#
# ## Exercise 4.2 [Diagnose]: Symmetric V-Sling vs. Nearly Collinear Cable Pair under $5\ \text{N}$ Wind
#
# ### Goal and Structural Mechanics Interpretation
# Why does a crane rigger spread two lifting slings symmetrically on opposite sides of a $1000\ \text{N}$ crate ( $\pm 45^\circ$ ) rather than attaching two almost parallel cables on the same side ( $45.0^\circ$ and $45.2^\circ$ )?
#
# - **Symmetric V-sling** ( $\mathbf{A}_{\text{sym}}$ ): the two force-direction columns are perpendicular ( $45^\circ$ left vs. $45^\circ$ right), giving an orthogonal matrix up to scale with $\kappa_2(\mathbf{A} _{\text{sym}}) = 1.00$. A tiny $5\ \text{N}$ horizontal breeze shifts the cable tensions by just $5\ \text{N}$.
# - **Nearly collinear cables** ( $\mathbf{A}_{\text{near}}$ ): both cables pull upward and rightward at almost the exact same angle ( $0.2^\circ$ apart). Supporting a purely vertical $1000\ \text{N}$ weight with zero net horizontal force forces one cable into huge compression ( $-201{,}863.2\ \text{N}$ ) and the other into huge tension ( $+202{,}571.6\ \text{N}$ ), with $\kappa_2(\mathbf{A} _{\text{near}}) \approx 573$. Adding a $5\ \text{N}$ side gust shifts the cable-force vector norm by $1{,}434.9\ \text{N}$.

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

print(
    f"Symmetric V-sling : cond = {np.linalg.cond(A_sym):.2f} | calm T = {np.round(t_sym_calm, 2)} N"
    f" | +5 N wind shift = {np.linalg.norm(t_sym_wind - t_sym_calm):.2f} N"
)
print(
    f"Collinear cables  : cond = {np.linalg.cond(A_near):.1f} | calm T = {np.round(t_near_calm, 1)} N"
    f" | +5 N wind shift = {np.linalg.norm(t_near_wind - t_near_calm):.1f} N"
)

assert np.isclose(np.linalg.cond(A_sym), 1.0, atol=1e-12)
assert np.linalg.cond(A_near) > 500.0

# %% [markdown]
# ### What the Numbers Mean in Practice
# Partial pivoting cannot fix $\mathbf{A}_{\text{near}}$ because `scipy.linalg.solve` already solved the mathematical equations accurately; the physical geometry itself has $\kappa \approx 573$, meaning a $0.5\%$ load change genuinely produces a $573 \times 0.5\%$ scale swing relative to the nominal load. High condition numbers in engineering design often warn of a poorly constrained sensor layout or mechanical geometry.
#
# ---
#
# ## Exercise 4.3 [Extend]: Hilbert Matrix Digit Loss vs. Machine-Zero Residual
#
# ### Goal and Digit-Loss Rule of Thumb
# The Hilbert matrix $H_{ij} = 1 / (i + j + 1)$ arises when fitting polynomials in the raw monomial basis $\{1, x, x^2, \ldots\}$ on $[0, 1]$. Setting the exact solution to $\mathbf{x}_{\text{true}} = [1, 1, \ldots, 1]^{\mathsf{T}}$ and computing $\mathbf{b} = \mathbf{H} _n \mathbf{x} _{\text{true}}$ lets us compare the **residual** $\max_i \lvert(\mathbf{H} _n \hat{\mathbf{x}} - \mathbf{b}) _i\rvert$ against the **true forward error** $\max_i \lvert\hat{x} _i - 1\rvert$, testing the rule of thumb:
#
# $$\text{digits lost} \approx \log_{10} \kappa(\mathbf{H}_n), \qquad \text{relative error} \lesssim \kappa(\mathbf{H}_n) \varepsilon_{\text{mach}}.$$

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
# **Figure S4.1.** (a) Exponential growth of the Hilbert matrix condition number $\kappa(\mathbf{H}_n)$ from $19$ at $n = 2$ to $1.6 \times 10^{13}$ at $n = 10$. (b) At $n = 10$, the residual $\max\lvert\mathbf{H}\hat{\mathbf{x}} - \mathbf{b}\rvert$ remains below $10^{-15}$ while the forward solution error climbs past $10^{-4}$.
#
# ### How to Read Figure S4.1
# - **Panel (a):** On semilog axes, $\kappa(\mathbf{H}_n)$ rises along a straight line — gaining roughly $3.5$ orders of magnitude every time $n$ increases by $2$.
# - **Panel (b):** Notice the dangerous gap between the teal residual curve ( $10^{-16}$ ) and the red error curve ( $4.5 \times 10^{-4}$ at $n = 10$ ): checking only `np.allclose(A @ x, b)` tells you the solver is **backward-stable**, not that `x` has 16 accurate digits.
# - **Key Takeaway:** Always pair a residual check with `np.linalg.cond(A)`: at $\kappa \sim 10^{13}$ in 16-digit `float64`, about $16 - 13 = 3$ reliable digits remain in $\hat{\mathbf{x}}$.
