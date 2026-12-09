"""Literature-anchored grounding asserts awaiting primary documents (non-strict xfail).

Every value marked "transcribe" is still to be read from its primary document (IEEE Std 80
Example B.2, a grid with 20 rods of 7.5 m; one tabulated Grcev impedance point). Each test fails,
and is reported as an expected failure, while a value it reads is missing (the B.2 test does not
read Em and Es; the Grcev test has no assertion yet). The B.2 test evaluates Schwarz's equations,
with k1 and k2 read from the standard's curves for a square grid at the stated burial depth; if
the standard computes the published B.2 resistance with another equation, the test has to use
that equation.
"""

from __future__ import annotations

import pytest

from emitool.engine.grounding import ieee80

# IEEE Std 80 Example B.2: same grid as B.1 plus 20 rods x 7.5 m around the perimeter.
IEEE80_B2 = {
    "n_rods": 20,
    "rod_length_m": 7.5,
    "rod_diameter_m": None,  # transcribe
    "k1": None,  # from the standard's Figure (square grid, h = 0.5 m): transcribe
    "k2": None,
    "rg_ohm": None,  # transcribe
    "em_v": None,  # transcribe
    "es_v": None,  # transcribe
}

# Grcev (1996) or Grcev & Dawalibi (1990): one tabulated frequency-dependent grounding impedance point.
GRCEV_POINT = {"geometry": None, "rho": None, "f_hz": None, "z_ohm": None}


def test_ieee80_b2_grid_with_rods():
    if any(IEEE80_B2[k] is None for k in ("rod_diameter_m", "k1", "k2", "rg_ohm")):
        pytest.fail(
            "transcribe the B.2 rod diameter, the Schwarz k1, k2 curve readings and the published"
            " resistance"
        )
    rg, _, _, _ = ieee80.schwarz_resistance(
        rho=400.0,
        lc=1540.0,
        lr_total=IEEE80_B2["n_rods"] * IEEE80_B2["rod_length_m"],
        n_rods=IEEE80_B2["n_rods"],
        lr_single=IEEE80_B2["rod_length_m"],
        area=4900.0,
        conductor_diameter=0.01,
        depth=0.5,
        rod_diameter=IEEE80_B2["rod_diameter_m"],
        k1=IEEE80_B2["k1"],
        k2=IEEE80_B2["k2"],
    )
    assert rg == pytest.approx(IEEE80_B2["rg_ohm"], rel=2e-2)


def test_grcev_frequency_dependent_impedance_point():
    if any(v is None for v in GRCEV_POINT.values()):
        pytest.fail("transcribe one Grcev frequency-dependent impedance value")
