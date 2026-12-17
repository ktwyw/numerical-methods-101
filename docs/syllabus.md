# 15-Week Semester Syllabus

This schedule outlines a one-semester **introductory undergraduate engineering numerical methods course** (Chemical, Mechanical, Civil, or Electrical/Aerospace Engineering) assuming **Calculus I–II** and **one semester of introductory Python** (such as [`python-for-engineers`](https://github.com/ktwyw/python-for-engineers) or [`from-formulas-to-programs`](https://github.com/ktwyw/from-formulas-to-programs)).

- **Weekly pace:** **One method, one short notebook (~45 minutes reading + 60 minutes hands-on coding lab), and three graded exercises.**
- **By-hand + loop + SciPy triad:** Every week students compute 2–3 steps with a pocket calculator, write a 12-line `for`/`while` loop, and verify their loop against the matching `scipy` function.

## Weekly Schedule

| Week | Lesson | Engineering Application | Homework Exercises (`solutions/`) |
|:-:|---|---|---|
| **1** | [00. Floating-Point Numbers and Rounding Error](../notebooks/00_floating_point_and_rounding_error.ipynb) | Pressurized thin-pipe wall thickness & alternating Taylor sums | Ex 0.1 (`0.1` sum drift), Ex 0.2 (pipe-bend sagitta), Ex 0.3 (4-digit calculator) |
| **2** | [01. The Bisection Method](../notebooks/01_bisection_method.ipynb) | Liquid depth in a spherical solvent storage tank | Ex 1.1 (75%-full tank), Ex 1.2 (touching root), Ex 1.3 (Colebrook friction) |
| **3** | [02. Newton–Raphson and Secant Root-Finding](../notebooks/02_newton_and_secant_methods.ipynb) | Real-gas $\mathrm{CO}_2$ molar volume at $6\ \text{MPa}$ | Ex 2.1 (Babylonian $\sqrt{2}$ ), Ex 2.2 ( $0 \leftrightarrow 1$ cycle trap), Ex 2.3 (Secant/`brentq` Colebrook) |
| **4** | [03. Naive Gaussian Elimination and Back-Substitution](../notebooks/03_gaussian_elimination.ipynb) | Steady salt balance across three coupled mixing tanks | Ex 3.1 (3-loop DC circuit), Ex 3.2 (zero diagonal pivot), Ex 3.3 ( $\frac{2}{3}n^3$ op count) |
| **5** | [04. Partial Pivoting and Ill-Conditioning](../notebooks/04_pivoting_and_conditioning.ipynb) | Two-cable bracket equilibrium & grazing lines | Ex 4.1 ( $3\times 3$ row swap), Ex 4.2 (V-sling vs. collinear cables), Ex 4.3 (Hilbert digit loss) |
| **6** | [05. Jacobi and Gauss–Seidel Iteration](../notebooks/05_jacobi_and_gauss_seidel.ipynb) | Steady temperatures along a 5-node heated copper bar | Ex 5.1 (hand sweep 1), Ex 5.2 (off-diagonal blow-up), Ex 5.3 (SOR over-relaxation) |
| **7** | [06. Straight-Line and Quadratic Least-Squares Fitting](../notebooks/06_least_squares_line_and_polynomial.ipynb) | Type-K thermocouple bath calibration (`thermocouple_calibration.csv`) | Ex 6.1 (Hooke spring fit), Ex 6.2 (loose-wire outlier), Ex 6.3 (Arrhenius `curve_fit`) |
| **8** | [07. Piecewise Linear and Cubic Spline Interpolation](../notebooks/07_linear_and_cubic_spline_interpolation.ipynb) | Saturated-steam enthalpy table lookup (`steam_saturation_table.csv`) | Ex 7.1 (3-knot hand spline), Ex 7.2 (step overshoot vs. PCHIP), Ex 7.3 ( $\mathcal{O}(h^4)$ refinement) |
| **9** | [08. Finite-Difference Derivatives](../notebooks/08_finite_difference_derivatives.ipynb) | Conductive heat flux across a brick furnace wall & the V-curve | Ex 8.1 ( $\mathcal{O}(h)$ vs. $\mathcal{O}(h^2)$ ), Ex 8.2 (sensor jitter $1/\Delta x$ ), Ex 8.3 (2nd-diff V-curve) |
| **10** | [09. Trapezoidal and Simpson's Rules for Integration](../notebooks/09_trapezoid_and_simpson_integration.ipynb) | Centrifugal pump startup discharge (`pump_flow_rate.csv`) | Ex 9.1 ( $\sin x$ by hand), Ex 9.2 ( $\sqrt{x}$ endpoint slope), Ex 9.3 (exact cubic $\mathrm{N}_2$ $C_p$ ) |
| **11** | [10. 1D Optimization with Golden-Section Search](../notebooks/10_golden_section_optimization.ipynb) | Economic steam-pipe fiberglass insulation thickness | Ex 10.1 (hand steps), Ex 10.2 (critical wire radius), Ex 10.3 ( $1\ \text{m}^3$ welded tank cost) |
| **12** | [11. Euler's Method for Initial-Value ODEs](../notebooks/11_euler_method_for_odes.ipynb) | Newton's law of cooling (`coffee_cooling.csv`) | Ex 11.1 (Torricelli draining tank), Ex 11.2 ( $k\Delta t > 2$ instability), Ex 11.3 (Heun `RK2`) |
| **13** | [12. Classical Fourth-Order Runge–Kutta (`RK4`)](../notebooks/12_runge_kutta_rk4.ipynb) | Consecutive batch kinetics $A \to B \to C$ harvest timing | Ex 12.1 (hand `RK4` step), Ex 12.2 (stiff step limit vs. `Radau`), Ex 12.3 (spring–mass damper) |
| **14** | [13. 1D Boundary-Value Problems by Finite Differences](../notebooks/13_finite_difference_boundary_value_problems.ipynb) | Air-cooled aluminum electronics pin fin | Ex 13.1 (fixed-tip fin), Ex 13.2 (1st-order tip slowdown), Ex 13.3 (steel beam sag) |
| **15** | [14. 1D Transient Heat Conduction and What Comes Next](../notebooks/14_transient_heat_rod_and_next_steps.ipynb) | Quenched stainless-steel rod ( $r \le 0.5$ FTCS) & bridge to `engnumeric` | Ex 14.1 (hand stencil), Ex 14.2 ( $r = 0.50$ cliff), Ex 14.3 (Method-of-Lines `BDF`) |

## Recommended Assessment Mix

- **Weekly Lab Checkpoints (45%):** Exercises `X.1 [Verify]` and `X.2 [Diagnose]` (confirming hand traces and diagnosing failure modes).
- **Midterm Practical (20%, after Week 8):** Root-finding, $3 \times 3$ linear balance, and sensor curve-fitting/interpolation notebook exam.
- **Engineering SciPy Extensions & Final Practicum (35%):** Exercises `X.3 [Extend]` culminating in a 2-page engineering design memo combining root-finding, quadrature, or ODE/BVP simulation.
