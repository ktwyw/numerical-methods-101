# Symbols and Notation

Consistent notation is used across all 15 lessons, worked solutions, and `nm101` functions.

| Symbol | Meaning | Where Introduced |
|---|---|---|
| $\varepsilon_{\text{mach}}$ | Machine epsilon $2^{-52} \approx 2.22 \times 10^{-16}$, smallest step with $1 + \varepsilon_{\text{mach}} > 1$ | Lesson 00 (`errors.machine_eps_loop`) |
| $E_{\text{abs}}, E_{\text{rel}}$ | Absolute error $\lvert \hat{x} - x\rvert$ and relative error $\lvert \hat{x} - x\rvert / \lvert x\rvert$ | Lesson 00 (`errors.absolute_error`, `relative_error`) |
| $[a_k, b_k],\ m_k$ | Bracket endpoints and midpoint $m_k = \frac{1}{2}(a_k + b_k)$ at step $k$ | Lesson 01 (`roots.bisection`) |
| $f'(x_k)$ | First derivative (tangent slope) evaluated at iterate $x_k$ | Lesson 02 (`roots.newton`) |
| $\mathbf{A},\ \mathbf{b},\ \mathbf{x}$ | $n \times n$ coefficient matrix, right-hand side vector, and unknown vector | Lesson 03 (`linear.gaussian_elimination`) |
| $m_{ik} = U_{ik} / U_{kk}$ | Elimination row multiplier zeroing entry $(i, k)$ below pivot $U_{kk}$ | Lessons 03–04 |
| $\kappa(\mathbf{A})$ | 2-norm matrix condition number $\sigma_{\max} / \sigma_{\min} \ge 1$ | Lesson 04 (`linear.condition_number_2`) |
| $\mathbf{x}^{(k)}$ | Approximate solution vector after relaxation sweep $k$ | Lesson 05 (`linear.jacobi`, `gauss_seidel`) |
| $\bar{x},\ \bar{y}$ | Sample means $\frac{1}{n}\sum x_i$ and $\frac{1}{n}\sum y_i$ | Lesson 06 (`fitting.linear_regression`) |
| $a_0,\ a_1,\ R^2$ | Least-squares intercept, slope, and coefficient of determination | Lesson 06 (`fitting.linear_regression`, `r_squared`) |
| $S_i(x),\ M_i$ | Cubic spline piece on $[x_i, x_{i+1}]$ and knot second derivative $S''(x_i)$ | Lesson 07 (`fitting.natural_cubic_spline`) |
| $h,\ \Delta x,\ \Delta t$ | Finite-difference step, spatial grid spacing, and time step | Lessons 08–14 |
| $\mathcal{O}(h^p)$ | Truncation error of order $p$: halving $h$ divides error by $2^p$ | Lessons 07–14 |
| $\tau = (\sqrt{5} - 1)/2$ | Golden-section bracket reduction ratio $\approx 0.6180339887$ | Lesson 10 (`calculus.golden_section_min`) |
| $\mathbf{k} _1, \mathbf{k} _2, \mathbf{k} _3, \mathbf{k} _4$ | Classical fourth-order Runge–Kutta stage slope vectors | Lesson 12 (`odes.rk4_solve`) |
| $m = \sqrt{4 h_c / (k D)}$ | Pin-fin axial temperature-decay parameter ( $\text{m}^{-1}$ ) | Lesson 13 (`odes.pin_fin_bvp`) |
| $r = \alpha \Delta t / \Delta x^2$ | Dimensionless mesh Fourier number (explicit FTCS stability bound $r \le 0.5$ ) | Lesson 14 (`odes.heat_rod_ftcs`) |
