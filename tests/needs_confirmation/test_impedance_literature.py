"""Literature-anchored impedance and LEF asserts awaiting primary documents (non-strict xfail).

Fill the placeholders from the cited source, then move the test to tests/benchmark.
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.impedance import carson, pollaczek
from emitool.engine.units import ft_to_m, ohm_per_m_to_ohm_per_mile

# Kersting, Distribution System Modeling and Analysis, Example 4.1: full primitive impedance matrix
# (ohm/mile) for the stated 4-wire configuration. Transcribe conductor data and the matrix.
KERSTING_EX41 = {"gmr_ft": None, "r_ohm_per_mile": None, "positions_ft": None, "z_primitive_ohm_per_mile": None}

# Theodoulidis (2012), exact Pollaczek evaluation: one tabulated buried-conductor mutual impedance.
THEODOULIDIS_POINT = {"f_hz": None, "rho_ohm_m": None, "depth_i_m": None, "depth_j_m": None, "x_m": None, "z_ohm_per_m": None}

# Dabkowski & Taflove (1979) field test: 34-in pipeline beside a 525 kV line; peak induced voltage.
DABKOWSKI_TAFLOVE = {"inputs": None, "peak_v": None}

# Carson (1926) / Dommel EMTP Theory Book: P, Q series coefficients to cross-check the integral.
CARSON_PQ_POINT = {"a": None, "theta_deg": None, "P": None, "Q": None}


def test_kersting_example_4_1_primitive_matrix():
    if any(v is None for v in KERSTING_EX41.values()):
        pytest.fail("transcribe Kersting Example 4.1 (conductor data and primitive matrix)")
    gmr = ft_to_m(np.asarray(KERSTING_EX41["gmr_ft"], float))
    r = np.asarray(KERSTING_EX41["r_ohm_per_mile"], float) / 1609.344
    pos = ft_to_m(np.asarray(KERSTING_EX41["positions_ft"], float))
    n = gmr.size
    z = np.empty((n, n), complex)
    for i in range(n):
        for j in range(n):
            if i == j:
                z[i, i] = carson.modified_carson_self(60.0, 100.0, gmr[i], r[i])
            else:
                z[i, j] = carson.modified_carson_mutual(60.0, 100.0, float(np.hypot(*(pos[i] - pos[j]))))
    z_mile = ohm_per_m_to_ohm_per_mile(z)
    assert np.allclose(z_mile, np.asarray(KERSTING_EX41["z_primitive_ohm_per_mile"], complex), rtol=1e-3)


def test_theodoulidis_pollaczek_point():
    if any(v is None for v in THEODOULIDIS_POINT.values()):
        pytest.fail("transcribe one Theodoulidis (2012) tabulated Pollaczek value")
    p = THEODOULIDIS_POINT
    z = pollaczek.pollaczek_mutual(p["f_hz"], p["rho_ohm_m"], p["depth_i_m"], p["depth_j_m"], p["x_m"])
    assert z == pytest.approx(complex(p["z_ohm_per_m"]), rel=1e-3)


def test_dabkowski_taflove_field_case():
    if any(v is None for v in DABKOWSKI_TAFLOVE.values()):
        pytest.fail("transcribe the EPRI EL-904 / IEEE PAS-98 field-test inputs and peak voltage")


def test_carson_pq_series_point():
    if any(v is None for v in CARSON_PQ_POINT.values()):
        pytest.fail("transcribe a Carson P,Q tabulated point from Carson 1926 or the EMTP Theory Book")
