"""Literature-anchored soil asserts awaiting primary documents (non-strict xfail via conftest).

Fill the ``None`` placeholders from the cited primary source, then move the test to
``tests/benchmark``. Keeping them here separates a standards-transcription gap from a code
regression (design 6.1, 6.3).
"""

from __future__ import annotations

import numpy as np
import pytest

from emitool.engine.models import Sounding
from emitool.engine.soil import invert
from emitool.engine.units import ft_to_m

# Telford, Geldart & Sheriff (1990), Applied Geophysics 2nd ed.: interpretation of the Malagash,
# Nova Scotia Wenner sounding (Section 8.6 example). Transcribe rho1, rho2 (ohm-m) and the
# interface depth (m) from the book.
TELFORD_MALAGASH_MODEL = {"rho1_ohm_m": None, "rho2_ohm_m": None, "h_m": None}
TELFORD_A_FT = np.array([40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380], float)
TELFORD_RHO_A = np.array([28.5, 27.1, 25.3, 23.5, 21.7, 19.8, 18.0, 16.3, 14.5, 12.9, 11.3, 9.9, 8.7, 7.8, 7.1, 6.7, 6.5, 6.4])

# Orellana & Mooney (1966) master tables: one tabulated two-layer point (rho2/rho1, a/h -> rho_a/rho1).
ORELLANA_MOONEY_POINT = {"rho2_over_rho1": None, "a_over_h": None, "rho_a_over_rho1": None}

# IEEE Std 81-2012 two-layer interpretation example (annex): readings and resulting model.
IEEE81_EXAMPLE = {"a_m": None, "rho_a_ohm_m": None, "rho1_ohm_m": None, "rho2_ohm_m": None, "h_m": None}


def test_telford_malagash_published_interpretation():
    if any(v is None for v in TELFORD_MALAGASH_MODEL.values()):
        pytest.fail("transcribe Telford's Malagash two-layer interpretation (rho1, rho2, h)")
    snd = Sounding.wenner(ft_to_m(TELFORD_A_FT), TELFORD_RHO_A, rel_error=0.03)
    res = invert.invert_sounding(snd, n_layers=2, multistart=8, seed=0)
    assert res.model.rho[0] == pytest.approx(TELFORD_MALAGASH_MODEL["rho1_ohm_m"], rel=0.10)
    assert res.model.rho[1] == pytest.approx(TELFORD_MALAGASH_MODEL["rho2_ohm_m"], rel=0.10)
    assert res.model.thickness[0] == pytest.approx(TELFORD_MALAGASH_MODEL["h_m"], rel=0.15)


def test_orellana_mooney_master_curve_point():
    if any(v is None for v in ORELLANA_MOONEY_POINT.values()):
        pytest.fail("transcribe one Orellana & Mooney (1966) tabulated two-layer value")
    from emitool.engine.models import SoilModel
    from emitool.engine.soil import forward

    m = SoilModel.two_layer(1.0, ORELLANA_MOONEY_POINT["rho2_over_rho1"], 1.0)
    calc = forward.apparent_resistivity_wenner(m, [ORELLANA_MOONEY_POINT["a_over_h"]])[0]
    assert calc == pytest.approx(ORELLANA_MOONEY_POINT["rho_a_over_rho1"], rel=1e-2)


def test_ieee81_two_layer_example():
    if any(v is None for v in IEEE81_EXAMPLE.values()):
        pytest.fail("transcribe the IEEE Std 81-2012 two-layer worked example")
    snd = Sounding.wenner(IEEE81_EXAMPLE["a_m"], IEEE81_EXAMPLE["rho_a_ohm_m"], rel_error=0.05)
    res = invert.invert_sounding(snd, n_layers=2, multistart=8, seed=0)
    assert res.model.rho[0] == pytest.approx(IEEE81_EXAMPLE["rho1_ohm_m"], rel=0.10)
    assert res.model.rho[1] == pytest.approx(IEEE81_EXAMPLE["rho2_ohm_m"], rel=0.10)
    assert res.model.thickness[0] == pytest.approx(IEEE81_EXAMPLE["h_m"], rel=0.15)
