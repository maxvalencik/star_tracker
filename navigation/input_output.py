"""
I/O utilities for Star-Tracker observation CSV format.

Expected CSV columns:
  JD, RA, DEC, BODY_ID, ICRF_X, ICRF_Y, ICRF_Z

- RA, DEC are in degrees
- ICRF_* are planet position components in ICRF/J2000 (km)
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from los import radec_to_unit_vector


REQUIRED_COLUMNS = {"JD", "RA", "DEC", "BODY_ID", "ICRF_X", "ICRF_Y", "ICRF_Z"}


@dataclass
class ObservationData:
    jd: np.ndarray
    bodies: list[str]
    ra_deg: np.ndarray
    dec_deg: np.ndarray
    los_unit: np.ndarray
    planets_icrf: np.ndarray
    df: pd.DataFrame


def build_observation_data(df: pd.DataFrame) -> ObservationData:
    """Build ObservationData from a DataFrame slice."""
    ra_deg = df["RA"].to_numpy(dtype=float)
    dec_deg = df["DEC"].to_numpy(dtype=float)
    jd = df["JD"].to_numpy(dtype=float)
    bodies = df["BODY_ID"].astype(str).tolist()

    los_unit = np.array(
        [radec_to_unit_vector(ra, dec) for ra, dec in zip(ra_deg, dec_deg)],
        dtype=float,
    )

    planets_icrf = df[["ICRF_X", "ICRF_Y", "ICRF_Z"]].to_numpy(dtype=float)

    return ObservationData(
        jd=jd,
        bodies=bodies,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        los_unit=los_unit,
        planets_icrf=planets_icrf,
        df=df,
    )


def write_batch_los_vectors(epoch_results: list, out_path) -> None:
    """Write LOS vectors for all epochs into a single CSV."""
    rows = []
    for er in epoch_results:
        data = er["data"]
        for i in range(len(data.jd)):
            rows.append({
                "JD": data.jd[i],
                "BODY_ID": data.bodies[i],
                "LOS_X": data.los_unit[i, 0],
                "LOS_Y": data.los_unit[i, 1],
                "LOS_Z": data.los_unit[i, 2],
            })
    pd.DataFrame(rows).to_csv(out_path, index=False)


def write_batch_solutions(epoch_results: list, out_path) -> None:
    """Write triangulated positions and Gibbs velocities for all epochs."""
    rows = []
    for er in epoch_results:
        if "r_sc_icrf" not in er:
            continue
        v = er.get("velocity")
        rows.append({
            "JD": er["jd"],
            "POS_ICRF_X": er["r_sc_icrf"][0],
            "POS_ICRF_Y": er["r_sc_icrf"][1],
            "POS_ICRF_Z": er["r_sc_icrf"][2],
            "POS_ECL_X": er["r_sc_ecl"][0],
            "POS_ECL_Y": er["r_sc_ecl"][1],
            "POS_ECL_Z": er["r_sc_ecl"][2],
            "VEL_ECL_X": v[0] if v is not None else np.nan,
            "VEL_ECL_Y": v[1] if v is not None else np.nan,
            "VEL_ECL_Z": v[2] if v is not None else np.nan,
            "SPEED_KM_S": np.linalg.norm(v) if v is not None else np.nan,
            "RMSE_KM": er["rmse"],
        })
    pd.DataFrame(rows).to_csv(out_path, index=False, float_format="%.6f")


def write_batch_report(epoch_results: list, out_path) -> None:
    """Write a detailed text report for all epochs."""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("Star Tracker – Batch Solution Report\n")
        f.write("=" * 60 + "\n\n")

        for er in epoch_results:
            data = er["data"]
            f.write(f"Epoch JD: {er['jd']:.6f}\n")
            f.write("-" * 40 + "\n")

            f.write("Observations:\n")
            for jd, body in zip(data.jd, data.bodies):
                f.write(f"  JD {jd:.6f} : {body}\n")

            if "r_sc_icrf" not in er:
                f.write("  [Skipped: need ≥3 observations]\n\n")
                continue

            r_icrf = er["r_sc_icrf"]
            r_ecl = er["r_sc_ecl"]
            f.write(f"\nSpacecraft position (ICRF/J2000, km):\n")
            f.write(f"  [{r_icrf[0]: .6f}, {r_icrf[1]: .6f}, {r_icrf[2]: .6f}]\n")

            f.write(f"\nSpacecraft position (Heliocentric ECLIP/J2000, km):\n")
            f.write(f"  [{r_ecl[0]: .6f}, {r_ecl[1]: .6f}, {r_ecl[2]: .6f}]\n")

            f.write(f"\nRanges along LOS to each body (km):\n")
            for body, rho in zip(data.bodies, er["rho"]):
                f.write(f"  {body}: {rho: .6f}\n")

            f.write(f"\nResidual RMSE: {er['rmse']:.6f} km\n")

            v = er.get("velocity")
            if v is not None:
                f.write(f"\nVelocity (Heliocentric ECLIP/J2000, km/s):\n")
                f.write(f"  [{v[0]: .6f}, {v[1]: .6f}, {v[2]: .6f}]\n")
                f.write(f"  Speed: {np.linalg.norm(v):.6f} km/s\n")
            else:
                f.write(f"\nVelocity: not computed (need ≥3 solved epochs)\n")

            f.write("\n")
