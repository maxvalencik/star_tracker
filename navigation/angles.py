"""
Angle parsing utilities for RA/DEC.

Supported formats:
- RA: degrees ("deg") or hours:min:sec ("hms")
- DEC: degrees ("deg") or deg:min:sec ("dms")
"""

def parse_ra_to_deg(ra, fmt: str) -> float:
    fmt = fmt.strip().lower()
    if fmt == "deg":
        return float(ra)
    if fmt == "hms":
        h, m, s = map(float, str(ra).split(":"))
        return 15.0 * (h + m / 60.0 + s / 3600.0)
    raise ValueError("ra_format must be 'deg' or 'hms'")


def parse_dec_to_deg(dec, fmt: str) -> float:
    fmt = fmt.strip().lower()
    if fmt == "deg":
        return float(dec)
    if fmt == "dms":
        d, m, s = map(float, str(dec).split(":"))
        sign = -1.0 if d < 0 else 1.0
        return sign * (abs(d) + m / 60.0 + s / 3600.0)
    raise ValueError("dec_format must be 'deg' or 'dms'")