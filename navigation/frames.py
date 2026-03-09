"""
Reference frame utilities.

Rotate spacecraft position from ICRF/J2000 (equatorial) to
Heliocentric ECLIP/J2000 (ecliptic), using J2000 obliquity.

Rotation about +X by +epsilon:
  [1, 0,  0]
  [0, c,  s]
  [0, -s, c]
"""

import math
import numpy as np
from constants import EPS_J2000_DEG


def equatorial_to_ecliptic(r_icrf: np.ndarray, eps_deg: float = EPS_J2000_DEG) -> np.ndarray:
    eps = math.radians(eps_deg)
    c, s = math.cos(eps), math.sin(eps)

    R = np.array([
        [1.0, 0.0, 0.0],
        [0.0,  c,   s ],
        [0.0, -s,   c ],
    ], dtype=float)

    return R @ r_icrf