"""
Star Tracker – Solar System Orbit Plot

Reads the solutions CSV and observations CSV, then plots:
  - Sun at origin
  - Planet positions (heliocentric ecliptic, one marker per unique body)
  - Spacecraft trajectory with velocity arrows
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, str(Path(__file__).parent))
from constants import EPS_J2000_DEG
from frames import equatorial_to_ecliptic

AU = 1.495978707e8  # km

PLANET_COLORS = {
    "MERCURY": "#b5b5b5",
    "VENUS":   "#e8cda0",
    "EARTH":   "#4fa3e0",
    "MARS":    "#c1440e",
    "JUPITER": "#c88b3a",
    "SATURN":  "#e8d5a3",
    "URANUS":  "#7de8e8",
    "NEPTUNE": "#4b70dd",
}


def icrf_to_ecl(df_row):
    r = np.array([df_row["ICRF_X"], df_row["ICRF_Y"], df_row["ICRF_Z"]], dtype=float)
    return equatorial_to_ecliptic(r, EPS_J2000_DEG)


def main():
    root = Path(__file__).parent.parent
    sol_path = root / "output" / "all_observations_solutions.csv"
    obs_path = root / "input"  / "all_observations.csv"

    sol = pd.read_csv(sol_path)
    obs = pd.read_csv(obs_path)

    # ── Spacecraft positions & velocities (already heliocentric ecliptic) ──
    sc_x = sol["POS_ECL_X"].to_numpy() / AU
    sc_y = sol["POS_ECL_Y"].to_numpy() / AU
    vel_x = sol["VEL_ECL_X"].to_numpy()
    vel_y = sol["VEL_ECL_Y"].to_numpy()

    # ── Planet positions: use the first occurrence of each body ────────────
    planets = {}
    for _, row in obs.iterrows():
        body = str(row["BODY_ID"]).strip()
        if body not in planets:
            ecl = icrf_to_ecl(row)
            planets[body] = ecl / AU  # AU, ecliptic

    # ── Plot ───────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_facecolor("#0d0d1a")
    fig.patch.set_facecolor("#0d0d1a")

    # Sun
    ax.scatter(0, 0, s=300, color="#ffe87c", zorder=5, label="Sun")

    # Planets
    for body, pos in planets.items():
        color = PLANET_COLORS.get(body, "white")
        ax.scatter(pos[0], pos[1], s=80, color=color, zorder=4)
        ax.annotate(body.capitalize(), (pos[0], pos[1]),
                    textcoords="offset points", xytext=(6, 4),
                    color=color, fontsize=8)

    # Spacecraft trajectory
    ax.plot(sc_x, sc_y, color="#00ff99", linewidth=1.5,
            linestyle="--", zorder=3, label="Spacecraft trajectory")
    ax.scatter(sc_x, sc_y, s=40, color="#00ff99", zorder=4)

    # Velocity arrows (normalised for display)
    speeds = np.hypot(vel_x, vel_y)
    arrow_scale = 0.04 / speeds.mean()
    for x, y, vx, vy in zip(sc_x, sc_y, vel_x, vel_y):
        ax.annotate("", xy=(x + vx * arrow_scale, y + vy * arrow_scale),
                    xytext=(x, y),
                    arrowprops=dict(arrowstyle="->", color="#00ff99",
                                   lw=1.2, mutation_scale=10))

    # Epoch labels
    for i, (x, y, jd) in enumerate(zip(sc_x, sc_y, sol["JD"])):
        ax.annotate(f"  t{i}", (x, y), color="#aaffcc", fontsize=7,
                    textcoords="offset points", xytext=(4, -10))

    # ── Zoom inset: spacecraft region ±300 000 km ─────────────────────────
    ZOOM_KM = 300_000
    ZOOM_AU = ZOOM_KM / AU
    cx, cy = sc_x.mean(), sc_y.mean()

    from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
    axins = inset_axes(ax, width="38%", height="38%", loc="lower left",
                       bbox_to_anchor=ax.bbox, bbox_transform=ax.transData,
                       borderpad=0)
    axins.set_facecolor("#0d0d1a")

    axins.plot(sc_x, sc_y, color="#00ff99", linewidth=1.5, linestyle="--", zorder=3)
    axins.scatter(sc_x, sc_y, s=40, color="#00ff99", zorder=4)
    for x, y, vx, vy in zip(sc_x, sc_y, vel_x, vel_y):
        axins.annotate("", xy=(x + vx * arrow_scale, y + vy * arrow_scale),
                       xytext=(x, y),
                       arrowprops=dict(arrowstyle="->", color="#00ff99",
                                      lw=1.2, mutation_scale=10))
    for i, (x, y) in enumerate(zip(sc_x, sc_y)):
        axins.annotate(f"  t{i}", (x, y), color="#aaffcc", fontsize=7,
                       textcoords="offset points", xytext=(4, -10))

    axins.set_xlim(cx - ZOOM_AU, cx + ZOOM_AU)
    axins.set_ylim(cy - ZOOM_AU, cy + ZOOM_AU)
    axins.set_aspect("equal")
    axins.tick_params(colors="white", labelsize=6)
    for spine in axins.spines.values():
        spine.set_edgecolor("#00ff99")
    axins.set_title("±300 000 km", color="#aaffcc", fontsize=7, pad=3)

    # Tick labels in km (offset from centre)
    from matplotlib.ticker import FixedLocator, FixedFormatter
    for axis, center in [(axins.xaxis, cx), (axins.yaxis, cy)]:
        ticks = axis.get_ticklocs()
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FixedFormatter(
            [f"{(t - center) * AU / 1e3:.0f}" for t in ticks]))

    mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="#00ff9966", lw=0.8)

    # Formatting
    all_x = np.concatenate([sc_x, [p[0] for p in planets.values()]])
    all_y = np.concatenate([sc_y, [p[1] for p in planets.values()]])
    pad = 0.15
    ax.set_xlim(all_x.min() - pad, all_x.max() + pad)
    ax.set_ylim(all_y.min() - pad, all_y.max() + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("X  (AU) – Heliocentric Ecliptic J2000", color="white")
    ax.set_ylabel("Y  (AU) – Heliocentric Ecliptic J2000", color="white")
    ax.set_title("Estimated Spacecraft Orbit – Solar System View", color="white", fontsize=13)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    legend_handles = [mpatches.Patch(color=c, label=b.capitalize())
                      for b, c in PLANET_COLORS.items() if b in planets]
    legend_handles += [
        plt.Line2D([0], [0], color="#00ff99", linestyle="--", label="Spacecraft"),
        plt.scatter([], [], s=300, color="#ffe87c", label="Sun"),
    ]
    ax.legend(handles=legend_handles, loc="upper right",
              facecolor="#1a1a2e", edgecolor="#444", labelcolor="white", fontsize=8)

    out = root / "output" / "orbit_plot.png"
    fig.subplots_adjust(left=0.1, right=0.97, top=0.93, bottom=0.08)
    plt.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    print(f"Plot saved to {out}")
    plt.show()


if __name__ == "__main__":
    main()
