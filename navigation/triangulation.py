"""
Triangulation solver for spacecraft position.

Model per body i:
  r_i = r_sc + rho_i * s_i

"""

import math
import numpy as np


def solve_spacecraft_position(planets_icrf: np.ndarray, los_unit: np.ndarray):
    """
    planets_icrf : (n,3) planet position vectors (ICRF/J2000), km
    los_unit     : (n,3) unit LOS vectors from spacecraft to each planet

    Returns:
      r_sc_icrf : (3,) spacecraft position vector, km
      rho       : (n,) ranges along LOS to each planet, km
      rmse_km   : float residual RMSE (km) across all component equations
      residuals : (3n,) residual vector
    """
    n = planets_icrf.shape[0]
    if n < 3:
        raise ValueError("Need at least 3 bodies to triangulate.")

    A = np.zeros((3 * n, 3 + n), dtype=float)
    b = planets_icrf.reshape(3 * n)

    for i in range(n):
        A[3*i:3*i+3, 0:3] = np.eye(3)
        A[3*i:3*i+3, 3+i] = los_unit[i]

    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    r_sc = x[:3]
    rho = x[3:]

    residuals = A @ x - b
    rmse = math.sqrt(float(np.mean(residuals**2)))

    return r_sc, rho, rmse, residuals