# Sophomore Formula, Failure-Mode & SciPy Quick-Reference Cheat Sheet

Keep this one-page guide open during homework, lab reports, and open-book exams. Every row links the **plain-loop formula** you built from scratch in `nm101` to its **error scaling**, **primary failure mode to check**, and **production SciPy / NumPy call**.

---

## 1. Decision Map: Which Method Fits My Engineering Problem?

1. **One nonlinear equation** $f(x) = 0$ **in one unknown:**
   - Have a physical sign-change bracket $[a, b]$ with $f(a) f(b) < 0$? Use `roots.bisection` (or `scipy.optimize.root_scalar(f, bracket=[a, b], method="brentq")` for $5\times$ fewer evaluations).
   - No bracket, smooth derivative $f'(x)$ available? Use `roots.newton`. No derivative? Use `roots.secant`.
2. **Coupled linear balance equations** $\mathbf{A}\mathbf{x} = \mathbf{b}$:
   - Small or medium dense matrix ( $n \le 200$ )? Use `linear.gaussian_elimination_pivoting` (`scipy.linalg.solve`), and check `np.linalg.cond(A)`.
   - Tridiagonal 1D grid ( $n$ up to $10^6$ )? Use `odes.tridiagonal_solve` in $\mathcal{O}(n)$ time.
   - Large sparse neighbor-coupled mesh? Use `linear.gauss_seidel` or `linear.sor` (`scipy.sparse.linalg.spsolve` or `cg`).
3. **Experimental data points** $(x_i, y_i)$:
   - **Noisy lab measurements** (scatter present)? Do **not** interpolate; fit a low-degree model via `fitting.linear_regression` or `scipy.optimize.curve_fit`, and plot residuals $y_i - \hat{y} _i$.
   - **Clean property table** (steam table, airfoil coordinates)? Interpolate smoothly with `fitting.natural_cubic_spline` (`scipy.interpolate.CubicSpline`), or `PchipInterpolator` near sharp steps.
4. **Derivatives, integrals, and 1D design trade-offs:**
   - Derivative of a function $f(x)$? Use `calculus.central_diff` with $h \approx 10^{-5} \max(1, \lvert x\rvert)$.
   - Area under discrete sensor logs? Use `calculus.trapezoid_table` or `calculus.simpson_table`. Smooth formula $f(x)$? Use `scipy.integrate.quad`.
   - 1D cost or efficiency optimum on $[a, b]$ without derivatives? Use `calculus.golden_section_min` (`scipy.optimize.minimize_scalar`).
5. **Differential equations in time or space:**
   - Initial-value ODE $\mathrm{d}\mathbf{y}/\mathrm{d}t = \mathbf{f}(t, \mathbf{y})$ from $\mathbf{y}(t_0) = \mathbf{y} _0$? Use `odes.rk4_solve` (`scipy.integrate.solve_ivp`; add `method="Radau"` or `"BDF"` if stiff).
   - Two-point 1D boundary-value problem? Discretize $\mathrm{d}^2 T / \mathrm{d}x^2$ on a grid (`odes.pin_fin_bvp`) or call `scipy.integrate.solve_bvp`.
   - 1D transient diffusion $\partial T / \partial t = \alpha \partial^2 T / \partial x^2$? Explicit `odes.heat_rod_ftcs` requires $r = \alpha \Delta t / \Delta x^2 \le 0.50$; otherwise use Method of Lines with `solve_ivp(..., method="BDF")`.

---

## 2. Master Formula & SciPy Reference Table (Lessons 00–14)

| Lesson | Core Update Formula | Scaling / Order | Classic Failure Mode to Check | `nm101` Function | Production `SciPy` / `NumPy` Call |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **00** | $q = -\frac{1}{2}\bigl(b + \operatorname{sgn}(b)\sqrt{b^2 - 4 a c}\bigr)$, $r_2 = c / q$ | $53\ \text{bits} \approx 16\ \text{digits}$ | Subtracting nearly equal numbers ( $\sqrt{b^2 - 4ac} \approx \lvert b\rvert$, $1 - \cos\theta$ ) | `errors.quadratic_roots_safe` | `np.finfo(float).eps`, `math.fsum` |
| **01** | $m_k = \frac{1}{2}(a_k + b_k)$, keep half with $f \cdot f < 0$ | $\lvert e_k\rvert \le (b_0 - a_0)/2^k$ | Even-order touching root $(x - r)^2$ or pole $1/(x - r)$ inside $[a, b]$ | `roots.bisection` | `scipy.optimize.bisect(f, a, b)` |
| **02** | $x_{k+1} = x_k - f(x_k)/f'(x_k)$ (or two-point chord) | Quadratic $p = 2$ (Secant $1.618$ ) | Zero slope $f'(x_k) \approx 0$ or starting on wrong side of extremum | `roots.newton`, `roots.secant` | `root_scalar(f, bracket=[a, b], method="brentq")` |
| **03** | $m_{ik} = U_{ik}/U_{kk}$, $U_{ij} \leftarrow U_{ij} - m_{ik} U_{kj}$ | $\frac{2}{3} n^3$ flops (back-solve $n^2$ ) | Zero diagonal pivot $U_{kk} = 0$ even when $\mathbf{A}$ is invertible | `linear.gaussian_elimination` | `scipy.linalg.solve(A, b)` |
| **04** | Swap largest $\lvert U_{rk}\rvert$ ( $r \ge k$ ) onto row $k$ first | $\frac{\lVert\Delta\mathbf{x}\rVert}{\lVert\mathbf{x}\rVert} \le \kappa(\mathbf{A})\frac{\lVert\Delta\mathbf{b}\rVert}{\lVert\mathbf{b}\rVert}$ | Tiny residual $\mathbf{A}\hat{\mathbf{x}} \approx \mathbf{b}$ hiding $\log_{10}\kappa(\mathbf{A})$ lost digits | `linear.gaussian_elimination_pivoting` | `scipy.linalg.solve`, `np.linalg.cond(A)` |
| **05** | $x_i \leftarrow (1 - \omega)x_i + \frac{\omega}{A_{ii}}\bigl(b_i - \sum_{j \ne i} A_{ij} x_j\bigr)$ | Linear $\rho^k$ ( $\rho_{\text{GS}} = \rho_J^2$ ) | Non-dominant diagonal ( $\lvert A_{ii}\rvert \le \sum_{j\ne i}\lvert A_{ij}\rvert$ ) causing blow-up | `linear.jacobi`, `gauss_seidel`, `sor` | `scipy.sparse.linalg.spsolve`, `cg` |
| **06** | $a_1 = S_{xy}/S_{xx}$, $a_0 = \bar{y} - a_1\bar{x}$ | Averages $\sigma / \sqrt{n}$ scatter | Endpoint outlier pulling squared-error slope; high-degree overfitting | `fitting.linear_regression` | `scipy.stats.linregress`, `curve_fit` |
| **07** | $h_{i-1} M_{i-1} + 2(h_{i-1} + h_i)M_i + h_i M_{i+1} = 6 \Delta\text{slope}$ | Linear $\mathcal{O}(h^2)$; Spline $\mathcal{O}(h^4)$ | Runge edge swings on high-degree poly; $C^2$ spline corner overshoot | `fitting.natural_cubic_spline` | `CubicSpline`, `PchipInterpolator` |
| **08** | $f'(x) \approx \frac{f(x + h) - f(x - h)}{2 h}$, $f''(x) \approx \frac{f_+ - 2 f_0 + f_-}{h^2}$ | Forward $\mathcal{O}(h)$; Central $\mathcal{O}(h^2)$ | Picking tiny $h \ll 10^{-6}$ ( $\varepsilon_{\text{mach}}/h$ noise) or raw sensor jitter | `calculus.central_diff`, `second_diff` | `np.gradient(y, x, edge_order=2)` |
| **09** | $I_{\text{Simp}} = \frac{h}{3}\bigl(y_0 + 4 y_1 + 2 y_2 + \cdots + 4 y_{n-1} + y_n\bigr)$ | Trap $\mathcal{O}(h^2)$; Simp $\mathcal{O}(h^4)$ | Odd panel count $n$ in Simpson 1/3; infinite endpoint slope ( $\sqrt{x}$ ) | `calculus.trapezoid_rule`, `simpson_rule` | `scipy.integrate.trapezoid`, `simpson`, `quad` |
| **10** | Probes $x_1 = b - \tau(b - a)$, $x_2 = a + \tau(b - a)$, $\tau \approx 0.618$ | Bracket $\propto (0.618)^k$ | Multiple valleys inside $[a, b]$; forgetting to negate $-f(x)$ to maximize | `calculus.golden_section_min` | `minimize_scalar(f, bounds=(a, b), method="bounded")` |
| **11** | $y_{n+1} = y_n + \Delta t f(t_n, y_n)$ (Heun averages start & end slopes) | Euler $\mathcal{O}(\Delta t)$; Heun $\mathcal{O}(\Delta t^2)$ | Step $\Delta t > 2/\lambda$ on decaying ODE causing growing sign oscillations | `odes.euler_solve`, `odes.heun_solve` | `scipy.integrate.solve_ivp` |
| **12** | $\mathbf{y} _{n+1} = \mathbf{y} _n + \frac{h}{6}(\mathbf{k} _1 + 2\mathbf{k} _2 + 2\mathbf{k} _3 + \mathbf{k} _4)$ | Global $\mathcal{O}(h^4)$ ( $16\times$ per halving) | Stiff fast mode with $\lvert h\lambda\rvert > 2.785$ blowing up explicit stages | `odes.rk4_solve` | `solve_ivp(f, (t0, tf), y0, method="RK45" / "Radau")` |
| **13** | $-T_{i-1} + (2 + m^2\Delta x^2)T_i - T_{i+1} = m^2\Delta x^2 T_{\infty}$ | Global $\mathcal{O}(\Delta x^2)$ in $\mathcal{O}(N)$ ops | One-sided $T_N = T_{N-1}$ tip rule degrading whole BVP to $\mathcal{O}(\Delta x)$ | `odes.pin_fin_bvp`, `tridiagonal_solve` | `scipy.integrate.solve_bvp` |
| **14** | $T_i^{n+1} = T_i^n + r\bigl(T_{i-1}^n - 2 T_i^n + T_{i+1}^n\bigr)$, $r = \frac{\alpha\Delta t}{\Delta x^2}$ | $\mathcal{O}(\Delta t + \Delta x^2)$ | Fourier number $r > 0.50$ amplifying grid-scale sawtooth waves | `odes.heat_rod_ftcs` | `solve_ivp(..., method="BDF")` (Method of Lines) |

---

## 3. Four Pocket Rules of Thumb Every Sophomore Should Memorize

1. **Significant Digits Lost to Conditioning (Lessons 00 & 04):**
   In 16-digit `float64` arithmetic ( $\varepsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$ ), solving $\mathbf{A}\mathbf{x} = \mathbf{b}$ loses roughly $\log_{10}\kappa(\mathbf{A})$ decimal digits, leaving about $16 - \log_{10}\kappa(\mathbf{A})$ reliable digits in $\hat{\mathbf{x}}$ even when $\lVert\mathbf{A}\hat{\mathbf{x}} - \mathbf{b}\rVert \approx 10^{-16}$.
2. **Optimal Finite-Difference Step Sizes in `float64` (Lesson 08):**
   Scale by $\max(1, \lvert x\rvert)$:
   - Forward / backward first derivative: $h_{\text{opt}} \sim \varepsilon_{\text{mach}}^{1/2} \approx 1.5 \times 10^{-8}$ (best accuracy $\sim 10^{-8}$ ).
   - Central first derivative: $h_{\text{opt}} \sim \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}$ (best accuracy $\sim 10^{-11}$ ).
   - Central second derivative: $h_{\text{opt}} \sim \varepsilon_{\text{mach}}^{1/4} \approx 1.2 \times 10^{-4}$ (best accuracy $\sim 10^{-8}$ ).
3. **Empirical Convergence-Order Self-Test (Lessons 07–14):**
   Whenever you write a grid or time-step solver without knowing the exact answer, run on three grids ( $h$, $h/2$, $h/4$ ) or measure against a reference benchmark using `nm101.calculus.observed_order(err_coarse, err_fine)`:
   - $p \approx 1$ ( $2\times$ error drop per halving): Forward difference, Forward Euler, or a boundary bug in a 2nd-order BVP.
   - $p \approx 2$ ( $4\times$ error drop per halving): Central differences, piecewise linear, trapezoid rule, Heun `RK2`, ghost-node BVP.
   - $p \approx 4$ ( $16\times$ error drop per halving): Cubic spline, Simpson's 1/3 rule, classical `RK4`.
4. **Explicit Stability Barriers on Decaying / Diffusive Physics (Lessons 11, 12 & 14):**
   - Forward Euler on $\dot{y} = -\lambda y$ ( $\lambda > 0$ ): monotone for $\lambda\Delta t \le 1$, stable for $\lambda\Delta t \le 2$.
   - Classical `RK4` on $\dot{y} = -\lambda y$: stable for $\lambda\Delta t \le 2.785$.
   - Explicit 1D FTCS diffusion $\partial T / \partial t = \alpha \partial^2 T / \partial x^2$: monotone for $r \le 0.50$, stable for $r = \alpha\Delta t / \Delta x^2 \le 0.50$ (halving $\Delta x$ requires $4\times$ smaller $\Delta t$ ).
