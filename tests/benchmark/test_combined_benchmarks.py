"""Phase 4: combined fault case, inductive LEF plus conductive earth potential (design Section 7
Phase 4).

The faulted structure's ground electrode injects the earth-return portion of the fault current;
the earth potential it produces at the pipe depth is subtracted (as a phasor referenced to the
fault current) from the inductively driven pipe potential to give the coating stress profile.
test_combined_reduces_to_each_part checks the consistency properties of the superposition
(engine.combined), in which the pipe neither collects current nor perturbs the electrode's field;
test_combined_example_end_to_end runs the example with the coupled default
(tests/benchmark/test_coupled_benchmarks.py covers the coupled solve).
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from emitool.cli.main import app
from emitool.engine.combined import combined_fault
from emitool.io import loader

runner = CliRunner()


@pytest.fixture(scope="module")
def eng(examples_dir):
    loaded = loader.load_case(examples_dir / "fault_combined_demo.toml")
    return loader.to_engine(loaded)


def test_combined_reduces_to_each_part(eng):
    res = combined_fault(eng)
    # full solve
    assert res.lef.v_max > 0 and res.grounding.gpr_v > 0
    assert res.coating_stress_v.shape == res.lef.profile_x_m.shape
    # no conductive part: stress equals the inductive pipe potential
    only_ind = combined_fault(eng, earth_current_scale=0.0)
    assert np.allclose(only_ind.coating_stress_v, np.abs(only_ind.lef.profile_v))
    # no inductive part: stress equals the earth potential at the pipe
    only_con = combined_fault(eng, inductive_scale=0.0)
    assert np.allclose(only_con.coating_stress_v, np.abs(only_con.earth_potential_v))
    assert np.max(np.abs(only_con.lef.profile_v)) == 0.0
    # linearity: doubling both currents doubles the stress profile
    twice = combined_fault(eng, inductive_scale=2.0, earth_current_scale=2.0)
    assert np.allclose(twice.coating_stress_v, 2.0 * res.coating_stress_v, rtol=1e-9)
    # the earth potential is largest at the pipe point nearest the faulted electrode
    k = int(np.argmax(np.abs(res.earth_potential_v)))
    assert abs(res.lef.profile_x_m[k] - res.nearest_chainage_m) <= 10.0
    # phasor subtraction: the combined stress is not simply the sum of magnitudes everywhere
    assert np.all(res.coating_stress_v <= np.abs(res.lef.profile_v) + np.abs(res.earth_potential_v) + 1e-9)


def test_combined_example_end_to_end(examples_dir, tmp_path):
    r = runner.invoke(app, ["run", str(examples_dir / "fault_combined_demo.toml"), "--out", str(tmp_path), "--json"])
    assert r.exit_code == 0, r.output
    s = json.loads(r.output)
    assert s["kind"] == "fault_combined"
    assert s["coating_stress_max_v"] >= s["inductive"]["v_max_v"] * 0.5
    assert s["grounding"]["resistance_ohm"] > 0
    names = {c["name"] for c in s["criteria"]}
    assert "fault_coating_stress_v" in names and "fault_touch_v_ieee80" in names
    assert (tmp_path / s["run_id"] / "result.nc").exists()
