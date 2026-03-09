"""
RA/DEC -> unit line-of-sight vectors in ICRF/J2000.
"""

import math
import numpy as np


def radec_to_unit_vector(ra_deg: float, dec_deg: float) -> np.ndarray:
    """
    Convert RA/DEC (deg) to a unit LOS vector in ICRF/J2000.

    s_hat = [cosδ cosα, cosδ sinα, sinδ]
    """
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)

    x = math.cos(dec) * math.cos(ra)
    y = math.cos(dec) * math.sin(ra)
    z = math.sin(dec)

    v = np.array([x, y, z], dtype=float)
    return v / np.linalg.norm(v)