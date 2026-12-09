"""Earth-return and internal impedance kernels (design Section 4.2).

``carson_clem`` modified Carson closed form (default for the 60 Hz LEF source, design 4.3),
``deri`` complex-depth plane (default for full conductor matrices), ``exact`` Carson / Pollaczek
integrals by quadrature (reference). Heights are signed: ``z > 0`` overhead, ``z < 0`` buried.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from emitool.engine.impedance import carson, deri, pollaczek

EarthModel = Literal["carson_clem", "deri", "exact"]


def mutual_impedance(frequency_hz: float, rho_ohm_m: float, z_i_m: float, z_j_m: float, x_m: float, method: EarthModel = "carson_clem") -> complex:
    """Mutual earth-return impedance per unit length (Ohm/m) between conductors at signed heights."""
    if method == "carson_clem":
        return carson.modified_carson_mutual(frequency_hz, rho_ohm_m, float(np.hypot(z_i_m - z_j_m, x_m)))
    if method == "deri":
        return deri.deri_mutual(frequency_hz, rho_ohm_m, z_i_m, z_j_m, x_m)
    if method == "exact":
        return pollaczek.exact_mutual(frequency_hz, rho_ohm_m, z_i_m, z_j_m, x_m)
    raise ValueError(f"unknown earth-return method {method!r}")


def self_impedance(
    frequency_hz: float,
    rho_ohm_m: float,
    z_m: float,
    radius_m: float,
    method: EarthModel = "carson_clem",
    z_int: complex = 0j,
    gmr_m: float | None = None,
) -> complex:
    """Self impedance per unit length (Ohm/m) including an explicit internal impedance ``z_int``."""
    if method == "carson_clem":
        return complex(z_int + carson.modified_carson_self(frequency_hz, rho_ohm_m, gmr_m or radius_m))
    if method == "deri":
        return deri.deri_self(frequency_hz, rho_ohm_m, z_m, radius_m, z_int)
    if method == "exact":
        return pollaczek.exact_self(frequency_hz, rho_ohm_m, z_m, radius_m, z_int)
    raise ValueError(f"unknown earth-return method {method!r}")


__all__ = ["EarthModel", "carson", "deri", "mutual_impedance", "pollaczek", "self_impedance"]
