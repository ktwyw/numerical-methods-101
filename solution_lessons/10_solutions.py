# %% [markdown]
# # Worked Solutions — Lesson 10: 1D Optimization with Golden-Section Search
#
# Complete step-by-step solutions to Exercises 10.1–10.3.
#
# ## Exercise 10.1 [Verify]: Two Hand Golden-Section Steps on $f(x) = x^2 - 6x + 11$ over $[0, 5]$
#
# With $\tau = (\sqrt{5} - 1)/2 \approx 0.618034$:
# - **Step 1:** $[a, b] = [0, 5]$, $x_1 = 5 - 5\tau = 1.90983$ ( $f_1 = 3.1889$ ), $x_2 = 5\tau = 3.09017$ ( $f_2 = 2.0081$ ).
#   Since $f_1 > f_2$, discard $[0, x_1) \implies [1.90983, 5.0]$.
# - **Step 2:** New $x_1 = 3.09017$ ( $f_1 = 2.0081$ ), new $x_2 = 1.90983 + 3.09017\tau = 3.81966$ ( $f_2 = 2.6718$ ).
#   Since $f_1 < f_2$, discard $(x_2, 5] \implies [1.90983, 3.81966]$.

# %%
import math
from scipy.optimize import minimize_scalar

from nm101 import calculus

f_quad = lambda x: x * x - 6.0 * x + 11.0
res_q = calculus.golden_section_min(f_quad, 0.0, 5.0, tol=1e-10)
tau = 0.5 * (math.sqrt(5.0) - 1.0)

# history row is (step, low, high, mid, width); row index 2 is the bracket entering step 3 (after 2 updates)
_, low_after2, high_after2, _, _ = res_q["history"][2]
print(f"Bracket after 2 steps: [{low_after2:.5f}, {high_after2:.5f}]")
print(f"Converged optimum: x* = {res_q['x_min']:.9f}, f* = {res_q['f_min']:.10f}")

assert abs(low_after2 - (5.0 - 5.0 * tau)) < 1e-12
assert abs(high_after2 - (10.0 * tau - 5.0 + (5.0 - 5.0 * tau))) or abs(high_after2 - 3.8196601125) < 1e-9
assert abs(res_q["x_min"] - 3.0) < 1e-7 and abs(res_q["f_min"] - 2.0) < 1e-13

# %% [markdown]
# ## Exercise 10.2 [Diagnose]: Critical Radius of Insulation on a Thin Electrical Wire

# %%
r1_wire = 0.002
k_plastic = 0.18
h_wire = 15.0  # r_crit = k / h = 0.012 m -> x_crit = 0.010 m


def wire_heat_loss_per_m(x: float) -> float:
    r2 = r1_wire + x
    return (2.0 * math.pi * 40.0) / (math.log(r2 / r1_wire) / k_plastic + 1.0 / (h_wire * r2))


res_wire = calculus.golden_section_min(lambda x: -wire_heat_loss_per_m(x), 0.0, 0.04, tol=1e-10)
x_crit_theory = k_plastic / h_wire - r1_wire
print(f"Maximum heat-loss thickness x_crit = {res_wire['x_min']*1000:.6f} mm (theory k/h - r1 = {x_crit_theory*1000:.6f} mm)")
print(f"Bare wire Q = {wire_heat_loss_per_m(0.0):.2f} W/m -> Peak insulated Q = {-res_wire['f_min']:.2f} W/m")

assert abs(res_wire["x_min"] - x_crit_theory) < 1e-7
assert -res_wire["f_min"] > wire_heat_loss_per_m(0.0)

# %% [markdown]
# ## Exercise 10.3 [Extend]: Minimum Fabrication Cost of a $1\ \text{m}^3$ Welded Storage Can

# %%
def can_cost(r: float, vol: float = 1.0) -> float:
    h = vol / (math.pi * r * r)
    sheet_area = 2.0 * math.pi * r * r + 2.0 * math.pi * r * h
    weld_length = 4.0 * math.pi * r + h
    return 120.0 * sheet_area + 45.0 * weld_length


res_can_nm = calculus.golden_section_min(can_cost, 0.2, 1.5, tol=1e-10)
res_can_sp = minimize_scalar(can_cost, bounds=(0.2, 1.5), method="bounded", options={"xatol": 1e-10})
h_opt = 1.0 / (math.pi * res_can_nm["x_min"] ** 2)

print(f"Optimal radius r* = {res_can_nm['x_min']:.6f} m, height h* = {h_opt:.6f} m, min cost = {res_can_nm['f_min']:.2f} USD")
print(f"SciPy r*          = {res_can_sp.x:.6f} m, min cost = {res_can_sp.fun:.2f} USD")

assert abs(res_can_nm["x_min"] - res_can_sp.x) < 1e-6

fig, axes = figure(1, 2)
xs_mm = np.linspace(0.0, 40.0, 250)
axes[0].plot(xs_mm, [wire_heat_loss_per_m(float(xm) / 1000.0) for xm in xs_mm], color=COLORS["crimson"], lw=1.8)
axes[0].axvline(res_wire["x_min"] * 1000.0, color=COLORS["navy"], ls="--", lw=1.2, label=f"$x_{{\\mathrm{{crit}}}} = {res_wire['x_min']*1000:.1f}$ mm")
axes[0].set_xlabel("Plastic insulation thickness $x$ (mm)")
axes[0].set_ylabel("Wire heat dissipation $\\dot{Q}$ (W/m)")
axes[0].legend(loc="upper right")
panel_label(axes[0], "(a)", "Critical insulation radius maximizes wire cooling")

rs = np.linspace(0.25, 1.2, 250)
axes[1].plot(rs, [can_cost(float(rv)) for rv in rs], color=COLORS["cobalt"], lw=1.8, label="Sheet + weld cost $C(r)$")
axes[1].plot(res_can_nm["x_min"], res_can_nm["f_min"], "*", color=COLORS["amber"], ms=11, label=f"$r^* = {res_can_nm['x_min']:.3f}$ m")
axes[1].set_xlabel("Cylinder radius $r$ (m)")
axes[1].set_ylabel("Fabrication cost (USD)")
axes[1].legend(loc="upper right")
panel_label(axes[1], "(b)", "Optimal welded $1\\ \\mathrm{m^3}$ storage vessel")

show_figure(fig, "solution_10")

# %% [markdown]
# **Figure S10.1.** (a) Heat dissipation from a $2\ \text{mm}$ radius wire peaking at the critical
# insulation thickness $x_{\text{crit}} = k / h_o - r_1 = 10.0\ \text{mm}$. (b) Total steel-sheet plus
# seam-welding cost of a $1\ \text{m}^3$ cylindrical vessel minimized at $r^{\ast} = 0.453\ \text{m}$.
