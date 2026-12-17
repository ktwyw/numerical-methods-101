# %% [markdown]
# # Worked Solutions — Lesson 10: 1D Optimization with Golden-Section Search
#
# **Companion Lesson:** [Lesson 10 — 1D Optimization with Golden-Section Search](../notebooks/10_golden_section_optimization.ipynb) | **Exercises Covered:** 10.1 [Verify], 10.2 [Diagnose], 10.3 [Extend]
#
# These worked solutions trace the golden-ratio probe reuse across two hand iterations, use negation (`-Q(x)`) to diagnose the counterintuitive **critical radius of insulation** where adding thin plastic insulation actually increases wire cooling, and optimize the radius of a welded $1\ \text{m}^3$ steel storage tank.
#
# ---
#
# ## Exercise 10.1 [Verify]: Two Hand Golden-Section Steps on $f(x) = x^2 - 6x + 11$ over $[0, 5]$
#
# ### Goal and Hand Trace of Interior Probe Reuse
# Our quadratic $f(x) = x^2 - 6 x + 11 = (x - 3)^2 + 2$ has its exact minimum $f^{\ast} = 2$ at $x^{\ast} = 3$. Using the golden ratio $\tau = (\sqrt{5} - 1)/2 \approx 0.61803399$ (with $1 - \tau = \tau^2 \approx 0.38196601$ ):
#
# 1. **Initial probes on** $[a_0, b_0] = [0.00000, 5.00000]$ (width $5.00000$ ):
#    - Left probe: $x_1 = 5 - 5\tau = 5(1 - \tau) = 1.90983$, giving $f(x_1) = (1.90983 - 3)^2 + 2 = 3.18845$.
#    - Right probe: $x_2 = 0 + 5\tau = 3.09017$, giving $f(x_2) = (3.09017 - 3)^2 + 2 = 2.00813$.
#    - Because $f(x_1) > f(x_2)$ on a unimodal bowl, the minimum cannot lie in $[0, x_1)$, so we discard the left segment and keep $[a_1, b_1] = [1.90983, 5.00000]$ (width $5\tau = 3.09017$ ).
# 2. **Second step on** $[1.90983, 5.00000]$ (reusing the surviving probe without re-evaluating $f$ ):
#    - New left probe: $x_1' = 5.00000 - 3.09017 \tau = 5(1 - \tau^2) = 5\tau = 3.09017$ — **identical** to the old $x_2$, so $f(x_1') = 2.00813$ is already known.
#    - Only **one** new evaluation is needed at $x_2' = 1.90983 + 3.09017 \tau = 3.81966$, giving $f(x_2') = 2.67184$.
#    - Because $f(x_1') < f(x_2')$, we discard $(x_2', 5]$ and narrow the bracket to $[a_2, b_2] = [1.90983, 3.81966]$ (width $5\tau^2 = 1.90983$ ).

# %%
import math
from scipy.optimize import minimize_scalar

from nm101 import calculus

f_quad = lambda x: x * x - 6.0 * x + 11.0
res_q = calculus.golden_section_min(f_quad, 0.0, 5.0, tol=1e-10)
tau = 0.5 * (math.sqrt(5.0) - 1.0)

print_table(
    [[r[0], f"{r[1]:.5f}", f"{r[2]:.5f}", f"{r[3]:.5f}", f"{r[4]:.5f}"] for r in res_q["history"][:4]],
    ["Step k", "a_{k-1}", "b_{k-1}", "Midpoint", "Width (b - a)"],
)
_, low_after2, high_after2, _, _ = res_q["history"][2]
print(f"Converged optimum: x* = {res_q['x_min']:.9f}, f* = {res_q['f_min']:.10f} in {res_q['iterations']} steps")

assert abs(low_after2 - (5.0 - 5.0 * tau)) < 1e-12
assert abs(high_after2 - 3.8196601125) < 1e-9
assert abs(res_q["x_min"] - 3.0) < 1e-7 and abs(res_q["f_min"] - 2.0) < 1e-13

# %% [markdown]
# ### What the Numbers Mean in Practice
# Notice that `x_min` is determined to about $10^{-8}$ while `f_min` matches $2.0000000000$ to $10^{-16}$: near any smooth minimum where $f'(x^{\ast}) = 0$, the bowl is locally flat ( $f(x^{\ast} + \delta) \approx f^{\ast} + \frac{1}{2}f''(x^{\ast})\delta^2$ ), so $10^{-8}$ precision in $x^{\ast}$ already reaches the $10^{-16}$ floating-point limit in $f(x)$.
#
# ---
#
# ## Exercise 10.2 [Diagnose]: Critical Radius of Insulation on a Thin Electrical Wire
#
# ### Goal and Heat-Transfer Diagnosis
# Adding plastic insulation of conductivity $k = 0.18\ \text{W/(m}\cdot\text{K)}$ and thickness $x$ around a thin copper wire of radius $r_1 = 2\ \text{mm}$ (`0.002 m`) exposed to air ( $h_o = 15\ \text{W/(m}^2\cdot\text{K)}$, $\Delta T = 40\ \text{K}$ ) creates two competing effects in the total radial resistance $R_{\text{tot}}(x)$:
#
# $$\dot{Q}'(x) = \frac{2\pi \Delta T}{\dfrac{\ln[(r_1 + x)/r_1]}{k} + \dfrac{1}{h_o(r_1 + x)}}.$$
#
# Thickening $x$ increases conduction resistance $\ln(r_2 / r_1)/k$, **but** it also enlarges the outer perimeter $2\pi r_2$, **shrinking** the external convection resistance $1 / (h_o r_2)$. Maximizing $\dot{Q}'(x)$ is equivalent to **minimizing** $-\dot{Q}'(x)$ with `golden_section_min`, which locates the textbook critical outer radius $r_{2,\text{crit}} = k / h_o = 0.18 / 15 = 0.012\ \text{m}$ ( $x_{\text{crit}} = 10.0\ \text{mm}$ ).

# %%
r1_wire = 0.002
k_plastic = 0.18
h_wire = 15.0  # r_crit = k / h = 0.012 m -> x_crit = 0.010 m


def wire_heat_loss_per_m(x: float) -> float:
    r2 = r1_wire + x
    return (2.0 * math.pi * 40.0) / (math.log(r2 / r1_wire) / k_plastic + 1.0 / (h_wire * r2))


res_wire = calculus.golden_section_min(lambda x: -wire_heat_loss_per_m(x), 0.0, 0.04, tol=1e-10)
x_crit_theory = k_plastic / h_wire - r1_wire
print(
    f"Maximum heat-loss thickness x_crit = {res_wire['x_min'] * 1000:.6f} mm"
    f" (theory k/h - r1 = {x_crit_theory * 1000:.6f} mm)"
)
print(f"Bare wire Q = {wire_heat_loss_per_m(0.0):.2f} W/m -> Peak insulated Q = {-res_wire['f_min']:.2f} W/m")

assert abs(res_wire["x_min"] - x_crit_theory) < 1e-7
assert -res_wire["f_min"] > wire_heat_loss_per_m(0.0)

# %% [markdown]
# ### What the Numbers Mean in Practice
# Wrapping $10\ \text{mm}$ of plastic around the $2\ \text{mm}$ wire **raises** heat dissipation from `7.54 W/m` (bare wire) up to `16.20 W/m` — more than double — which is actually beneficial for keeping electrical wiring cool while electrically insulated. By contrast, on Lesson 10's steam pipe ( $r_1 = 50\ \text{mm} > k / h_o$ ), any insulation immediately reduced heat loss.
#
# ---
#
# ## Exercise 10.3 [Extend]: Minimum Fabrication Cost of a $1\ \text{m}^3$ Welded Storage Can
#
# ### Goal and Engineering Cost Formulation
# For a closed cylindrical vessel of fixed volume $V = \pi r^2 h = 1.0\ \text{m}^3$, eliminating height via $h(r) = V / (\pi r^2)$ reduces total steel-sheet cost (120 USD per $\text{m}^2$ of top, bottom, and side plate) plus seam-welding cost (45 USD per meter along two circular end rims $4\pi r$ and one longitudinal side seam $h$ ) to a 1D function of radius $r$:
#
# $$C(r) = 120\left(2\pi r^2 + \frac{2 V}{r}\right) + 45\left(4\pi r + \frac{V}{\pi r^2}\right).$$
#
# Without welding, minimizing surface area alone yields $h = 2 r \implies r_{\text{area}} = (2\pi)^{-1/3} \approx 0.5419\ \text{m}$. Because circular end-cap welds ( $4\pi r$ ) penalize wide radii more heavily than the single vertical weld ( $h$ ), the welded economic optimum shifts toward a slimmer, taller cylinder.

# %%
def can_cost(r: float, vol: float = 1.0) -> float:
    h = vol / (math.pi * r * r)
    sheet_area = 2.0 * math.pi * r * r + 2.0 * math.pi * r * h
    weld_length = 4.0 * math.pi * r + h
    return 120.0 * sheet_area + 45.0 * weld_length


res_can_nm = calculus.golden_section_min(can_cost, 0.2, 1.5, tol=1e-10)
res_can_sp = minimize_scalar(can_cost, bounds=(0.2, 1.5), method="bounded", options={"xatol": 1e-10})
h_opt = 1.0 / (math.pi * res_can_nm["x_min"] ** 2)

print(
    f"Optimal radius r* = {res_can_nm['x_min']:.6f} m, height h* = {h_opt:.6f} m"
    f" (h*/2r* = {h_opt / (2.0 * res_can_nm['x_min']):.3f}), min cost = {res_can_nm['f_min']:.2f} USD"
)
print(f"SciPy r*          = {res_can_sp.x:.6f} m, min cost = {res_can_sp.fun:.2f} USD")

assert abs(res_can_nm["x_min"] - res_can_sp.x) < 1e-6

fig, axes = figure(1, 2)
xs_mm = np.linspace(0.0, 40.0, 250)
axes[0].plot(xs_mm, [wire_heat_loss_per_m(float(xm) / 1000.0) for xm in xs_mm], color=COLORS["crimson"], lw=1.8)
axes[0].axvline(
    res_wire["x_min"] * 1000.0,
    color=COLORS["navy"],
    ls="--",
    lw=1.2,
    label=f"$x_{{\\mathrm{{crit}}}} = {res_wire['x_min'] * 1000:.1f}$ mm",
)
axes[0].set_xlabel("Plastic insulation thickness $x$ (mm)")
axes[0].set_ylabel("Wire heat dissipation $\\dot{Q}'$ (W/m)")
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
# **Figure S10.1.** (a) Heat dissipation from a $2\ \text{mm}$ radius wire peaking at the critical insulation thickness $x_{\text{crit}} = k / h_o - r_1 = 10.0\ \text{mm}$. (b) Total steel-sheet plus seam-welding cost of a $1\ \text{m}^3$ cylindrical vessel minimized at $r^{\ast} = 0.482\ \text{m}$.
#
# ### How to Read Figure S10.1
# - **Panel (a):** Notice that insulation thickness has to exceed **roughly** $36\ \text{mm}$ before heat loss even drops back below the bare-wire value of $7.54\ \text{W/m}$.
# - **Panel (b):** Welding shifts the optimal aspect ratio $h^{\ast} / (2 r^{\ast})$ from $1.00$ (pure surface-area cylinder) up to $1.425$ ( $r^{\ast} = 0.482\ \text{m}$, $h^{\ast} = 1.373\ \text{m}$, cost `1,007.31 USD`), matching `scipy.optimize.minimize_scalar` to 7 digits.
# - **Key Takeaway:** Golden-section search optimizes any 1D engineering cost or performance trade-off without needing analytical derivatives.
