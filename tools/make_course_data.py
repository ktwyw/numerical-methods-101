"""Deterministically generate the 4 `[SYNTHETIC TEACHING DATASET]` CSV files in `src/nm101/data/`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "src" / "nm101" / "data"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    # 1. Lesson 06: Type-K thermocouple voltage vs bath temperature (0 to 200 degC)
    t_bath = np.linspace(0.0, 200.0, 11)
    # Near-linear Seebeck response ~0.0405 mV/degC + slight quadratic curvature + +-0.035 mV sensor noise
    mv_true = 0.0402 * t_bath + 4.5e-6 * (t_bath**2)
    mv_meas = mv_true + rng.normal(0.0, 0.035, size=len(t_bath))
    lines = [
        "# [SYNTHETIC TEACHING DATASET] Type-K thermocouple calibration log (seed=2026).",
        "# Generated from V(T) = 0.0402*T + 4.5e-6*T^2 + Normal(0, 0.035 mV) for Lesson 06.",
        "temp_C,voltage_mV",
    ]
    for t_val, v_val in zip(t_bath, mv_meas):
        lines.append(f"{t_val:.1f},{v_val:.4f}")
    (DATA_DIR / "thermocouple_calibration.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Lesson 07: Coarse saturated-steam enthalpy lookup table (50 to 250 degC)
    t_steam = np.array([50.0, 90.0, 130.0, 170.0, 210.0, 250.0])
    # Smooth synthetic correlation matching saturated water vapor h_g(T) shape (peak near ~235 degC)
    hg_kj_kg = 2501.0 + 1.86 * t_steam - 0.0021 * (t_steam**2) - 4.2e-6 * (t_steam**3)
    lines = [
        "# [SYNTHETIC TEACHING DATASET] Coarse saturated-steam vapor enthalpy table for Lesson 07.",
        "# Generated from smooth reference polynomial h_g(T) in kJ/kg on 50..250 degC.",
        "temp_C,enthalpy_kJ_kg",
    ]
    for t_val, h_val in zip(t_steam, hg_kj_kg):
        lines.append(f"{t_val:.1f},{h_val:.2f}")
    (DATA_DIR / "steam_saturation_table.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. Lesson 09: Centrifugal pump startup volumetric flow rate (13 points = 12 even panels of 5 s)
    t_sec = np.linspace(0.0, 60.0, 13)
    # Smooth startup ramp Q(t) = 18 * (1 - exp(-t/15)) * (1 + 0.12*sin(pi*t/60)) in L/s
    q_ls = 18.0 * (1.0 - np.exp(-t_sec / 15.0)) * (1.0 + 0.12 * np.sin(np.pi * t_sec / 60.0))
    lines = [
        "# [SYNTHETIC TEACHING DATASET] Centrifugal pump startup flow-meter log for Lesson 09.",
        "# 13 readings (12 panels of dt = 5 s) generated from smooth startup ramp Q(t) in L/s.",
        "time_s,flow_L_s",
    ]
    for t_val, q_val in zip(t_sec, q_ls):
        lines.append(f"{t_val:.1f},{q_val:.4f}")
    (DATA_DIR / "pump_flow_rate.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 4. Lesson 11: Stirred hot-water vessel cooling log (Newton's law of cooling, T_amb = 22 degC, k = 0.045 1/min)
    t_min = np.linspace(0.0, 50.0, 11)
    t_vessel = 22.0 + (92.0 - 22.0) * np.exp(-0.045 * t_min)
    lines = [
        "# [SYNTHETIC TEACHING DATASET] Stirred hot-water vessel cooling reference log for Lesson 11.",
        "# Exact Newton cooling curve T(t) = 22 + 70*exp(-0.045*t) in degC (T_amb = 22 degC, k = 0.045 1/min).",
        "time_min,temp_C",
    ]
    for t_val, temp_val in zip(t_min, t_vessel):
        lines.append(f"{t_val:.1f},{temp_val:.4f}")
    (DATA_DIR / "coffee_cooling.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote 4 synthetic teaching CSV datasets to {DATA_DIR}")


if __name__ == "__main__":
    main()
