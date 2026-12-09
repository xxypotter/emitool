"""Opt-in oracle comparison for the soil inversion (design 6.2). Run with ``pytest --run-oracle``.

The user prepares ``tests/data/private/soil_oracle.toml`` (git-ignored) by typing in the
reference result of their own inversion of the SAME sounding, run with another program and kept
privately. No output file of another program is parsed here, and no reference values ship with
the repository.

    [sounding]            # same keys as the case-file [sounding] block (array, spacing_m, rho_a_ohm_m, ...)
    [reference]           # the reference result
    rho_ohm_m = [..]      # reference layer resistivities
    thickness_m = [..]
    rho_a_calc_ohm_m = [..]   # optional: the reference apparent resistivities at the readings
    tolerance_pct = 5.0
"""

from __future__ import annotations

import tomllib

import numpy as np
import pytest

from emitool.engine.models import SoilModel
from emitool.engine.soil import forward, invert
from emitool.io import loader, schema

ORACLE_FILE = "private/soil_oracle.toml"


def _load(data_dir):
    p = data_dir / ORACLE_FILE
    if not p.exists():
        pytest.skip(f"no oracle fixture at {p}")
    with open(p, "rb") as fh:
        return tomllib.load(fh)


def test_soil_inversion_against_reference_model(data_dir):
    raw = _load(data_dir)
    snd_cfg = schema.Sounding.model_validate(raw["sounding"])
    snd = loader.to_sounding(snd_cfg)
    ref = raw["reference"]
    tol = float(ref.get("tolerance_pct", 5.0)) / 100.0
    ref_model = SoilModel(tuple(ref["rho_ohm_m"]), tuple(ref.get("thickness_m", [])))
    # 1) our forward response of the reference model must match the reference's computed curve, if given
    if "rho_a_calc_ohm_m" in ref:
        ours = forward.apparent_resistivity(ref_model, snd)
        assert np.max(np.abs(ours / np.asarray(ref["rho_a_calc_ohm_m"], float) - 1.0)) < tol
    # 2) our inversion with the same layer count must land on an equivalent model
    res = invert.invert_sounding(snd, n_layers=ref_model.n_layers, multistart=12, seed=0)
    assert res.rms_rel_pct <= 100.0 * np.sqrt(np.mean((forward.apparent_resistivity(ref_model, snd) / snd.rho_a_ohm_m - 1.0) ** 2)) * (1.0 + tol)
    assert res.model.rho[0] == pytest.approx(ref_model.rho[0], rel=tol)
    assert res.model.rho[-1] == pytest.approx(ref_model.rho[-1], rel=tol)
