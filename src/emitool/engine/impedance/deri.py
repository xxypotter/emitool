"""Deri, Tevan, Semlyen and Castanheira (1981) complex ground-return plane (design 4.2 default).

The earth is replaced by a perfect image plane at the complex depth
``p = sqrt(rho / (j omega mu0))`` (principal branch, Re p > 0)::

    Z_self = Z_int + j (omega mu0 / 2 pi) ln( 2 (z + p) / r )
    Z_mut  =         j (omega mu0 / 2 pi) ln( sqrt((z_i + z_j + 2p)^2 + x^2) / sqrt((z_i - z_j)^2 + x^2) )

Heights ``z`` are signed: ``z > 0`` overhead, ``z < 0`` buried, so mixed overhead/buried pairs use
the same expression. Accurate to a few percent against the exact Carson / Pollaczek integrals
across power frequency to the low kHz range; fully vectorised.
"""

from __future__ import annotations

import numpy as np

from emitool.engine.units import MU0


def complex_depth_m(frequency_hz: float, rho_ohm_m: float) -> complex:
    omega = 2.0 * np.pi * frequency_hz
    p = np.sqrt(rho_ohm_m / (1j * omega * MU0))
    if p.real < 0:  # pragma: no cover - principal branch already has Re >= 0
        p = -p
    return complex(p)


def _xf(frequency_hz: float) -> float:
    return frequency_hz * MU0  # omega mu0 / (2 pi)


def deri_self(frequency_hz: float, rho_ohm_m: float, z_m: float, radius_m: float, z_int_ohm_per_m: complex = 0j) -> complex:
    p = complex_depth_m(frequency_hz, rho_ohm_m)
    return complex(z_int_ohm_per_m + 1j * _xf(frequency_hz) * np.log(2.0 * (z_m + p) / radius_m))


def deri_mutual(frequency_hz: float, rho_ohm_m: float, z_i_m, z_j_m, x_m) -> complex | np.ndarray:
    p = complex_depth_m(frequency_hz, rho_ohm_m)
    z_i, z_j, x = (np.asarray(v, dtype=float) for v in (z_i_m, z_j_m, x_m))
    num = (z_i + z_j + 2.0 * p) ** 2 + x * x
    den = np.sqrt((z_i - z_j) ** 2 + x * x)
    out = 1j * _xf(frequency_hz) * (0.5 * np.log(num) - np.log(den))
    return complex(out) if np.ndim(out) == 0 else out


def impedance_matrix(frequency_hz: float, rho_ohm_m: float, z_m, x_m, radius_m, z_int_ohm_per_m=None) -> np.ndarray:
    """Full (N x N) series impedance matrix per unit length, Ohm/m, Deri-Semlyen earth return."""
    z = np.asarray(z_m, dtype=float)
    x = np.asarray(x_m, dtype=float)
    r = np.asarray(radius_m, dtype=float)
    n = z.size
    zint = np.zeros(n, dtype=complex) if z_int_ohm_per_m is None else np.asarray(z_int_ohm_per_m, dtype=complex)
    out = np.empty((n, n), dtype=complex)
    for i in range(n):
        out[i, i] = deri_self(frequency_hz, rho_ohm_m, z[i], r[i], zint[i])
    if n > 1:
        ii, jj = np.triu_indices(n, k=1)
        vals = deri_mutual(frequency_hz, rho_ohm_m, z[ii], z[jj], x[ii] - x[jj])
        out[ii, jj] = vals
        out[jj, ii] = vals
    return out
