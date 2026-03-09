"""
Implements Gibbs' method to compute spacecraft velocity from three
position vectors under two-body dynamics.

mu value for the center body.
"""

import numpy as np

def gibbs_velocity(r1, r2, r3, mu):

    r1 = np.asarray(r1, dtype=float)
    r2 = np.asarray(r2, dtype=float)
    r3 = np.asarray(r3, dtype=float)

    r1_mag = np.linalg.norm(r1)
    r2_mag = np.linalg.norm(r2)
    r3_mag = np.linalg.norm(r3)

    # Cross products
    c12 = np.cross(r1, r2)
    c23 = np.cross(r2, r3)
    c31 = np.cross(r3, r1)

    # Coplanarity check
    if np.linalg.norm(c12) < 1e-8 or np.linalg.norm(c23) < 1e-8:
        raise ValueError("Position vectors are nearly collinear.")

    # N, D, S vectors
    N = (
        r1_mag * c23 +
        r2_mag * c31 +
        r3_mag * c12
    )

    D = c12 + c23 + c31

    S = (
        r1 * (r2_mag - r3_mag) +
        r2 * (r3_mag - r1_mag) +
        r3 * (r1_mag - r2_mag)
    )

    N_mag = np.linalg.norm(N)
    D_mag = np.linalg.norm(D)

    if N_mag < 1e-10 or D_mag < 1e-10:
        raise ValueError("Gibbs method failed: degenerate geometry.")

    # Velocity at r1
    v1 = np.sqrt(mu / (N_mag * D_mag)) * (
                np.cross(D, r1) / r1_mag + S
    )

    # Velocity at r2
    v2 = np.sqrt(mu / (N_mag * D_mag)) * (
        np.cross(D, r2) / r2_mag + S
    )

    # Velocity at r3
    v3 = np.sqrt(mu / (N_mag * D_mag)) * (
            np.cross(D, r3) / r3_mag + S
    )

    solution_velocity=[v1,v2,v3]

    return solution_velocity

