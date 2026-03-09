"""
Star Tracker – Batch Processor

Usage:
    python app.py <all_observations.csv> [output_prefix]

Input CSV columns (required):
    JD          Julian date of observation
    RA          Right ascension (degrees)
    DEC         Declination (degrees)
    BODY_ID     Observed body name
    ICRF_X/Y/Z  Body position in ICRF/J2000 (km)

Observations within 0.05 JD (~72 min) are grouped into the same epoch.
Each epoch needs ≥3 body observations to triangulate.
Velocity (Gibbs method) requires ≥3 solved epochs.

Outputs (written to ../output/):
    <prefix>_los_vectors.csv  – LOS unit vectors per observation
    <prefix>_solutions.csv    – Position (ICRF & ECL) + velocity per epoch
    <prefix>_report.txt       – Detailed text report per epoch
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from constants import EPS_J2000_DEG, cd de_SUN
from frames import equatorial_to_ecliptic
from gibbs import gibbs_velocity
from input_output import (
    REQUIRED_COLUMNS,
    build_observation_data,
    write_batch_los_vectors,
    write_batch_solutions,
    write_batch_report,
)
from triangulation import solve_spacecraft_position

JD_GROUP_TOL = 0.05  # days (~72 min); observations within this window = one epoch


def group_epochs(df: pd.DataFrame, tol: float = JD_GROUP_TOL) -> list:
    """Split DataFrame into epoch groups by detecting gaps larger than tol in JD."""
    df_s = df.sort_values("JD").reset_index(drop=True)
    jds = df_s["JD"].to_numpy()

    groups = []
    start = 0
    for i in range(1, len(jds)):
        if jds[i] - jds[start] > tol:
            groups.append(df_s.iloc[start:i].copy())
            start = i
    groups.append(df_s.iloc[start:].copy())
    return groups


def compute_gibbs_velocities(valid_epochs: list) -> None:
    """
    Attach Gibbs velocity to each solved epoch in-place.

    Slides a window of 3 consecutive positions one step at a time. Each triplet
    (r_i, r_{i+1}, r_{i+2}) yields velocities at all three points. Estimates for
    the same epoch from different triplets are averaged.
    """
    n = len(valid_epochs)
    if n < 3:
        return

    pos = [e["r_sc_ecl"] for e in valid_epochs]
    vel_sums = [np.zeros(3)] * n
    counts = [0] * n

    for i in range(n - 2):
        vs = gibbs_velocity(pos[i], pos[i + 1], pos[i + 2], MU_SUN)
        for j, v in enumerate(vs):
            vel_sums[i + j] = vel_sums[i + j] + v
            counts[i + j] += 1

    for i, epoch in enumerate(valid_epochs):
        epoch["velocity"] = vel_sums[i] / counts[i]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print("Usage: python app.py <observations.csv> [output_prefix]")
        return 2

    infile = Path(argv[0])
    prefix = argv[1] if len(argv) > 1 else infile.stem

    output_dir = infile.parent.parent / "output"
    output_dir.mkdir(exist_ok=True)

    # ── Load ──────────────────────────────────────────────────────────────────
    df = pd.read_csv(infile)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        print(f"Missing columns: {sorted(missing)}")
        return 1

    epoch_groups = group_epochs(df)
    print(f"Loaded {len(df)} observations across {len(epoch_groups)} epoch(s).")

    # ── LOS vectors + triangulation per epoch ─────────────────────────────────
    epoch_results = []
    for group_df in epoch_groups:
        data = build_observation_data(group_df)
        jd = float(group_df["JD"].mean())
        er = {"jd": jd, "data": data}

        if len(data.los_unit) < 3:
            print(f"  JD {jd:.4f}: skipped (need ≥3 observations, got {len(data.los_unit)})")
            epoch_results.append(er)
            continue

        r_sc_icrf, rho, rmse, _ = solve_spacecraft_position(data.planets_icrf, data.los_unit)
        er.update({
            "r_sc_icrf": r_sc_icrf,
            "r_sc_ecl": equatorial_to_ecliptic(r_sc_icrf, EPS_J2000_DEG),
            "rho": rho,
            "rmse": rmse,
        })
        print(f"  JD {jd:.4f}: position solved, RMSE={rmse:.1f} km")
        epoch_results.append(er)

    # ── Gibbs velocities ──────────────────────────────────────────────────────
    valid = [e for e in epoch_results if "r_sc_ecl" in e]
    compute_gibbs_velocities(valid)
    n_vel = sum("velocity" in e for e in valid)
    print(f"Velocities computed for {n_vel}/{len(valid)} solved epoch(s).")

    # ── Write outputs ─────────────────────────────────────────────────────────
    los_path = output_dir / f"{prefix}_los_vectors.csv"
    sol_path = output_dir / f"{prefix}_solutions.csv"
    rpt_path = output_dir / f"{prefix}_report.txt"

    write_batch_los_vectors(epoch_results, los_path)
    write_batch_solutions(epoch_results, sol_path)
    write_batch_report(epoch_results, rpt_path)

    print(f"\nOutputs written to {output_dir}/")
    print(f"  {prefix}_los_vectors.csv")
    print(f"  {prefix}_solutions.csv")
    print(f"  {prefix}_report.txt")
    return 0


main()
