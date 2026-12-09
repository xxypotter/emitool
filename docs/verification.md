# Verification record (Phase 10)

This record lists every acceptance anchor of the test suite, module by module, with its source,
the tolerance the test asserts and the measured value where the test's docstring or the module
notes state it. It was built by reading the docstrings and assert statements of the test files
(`tests/unit`, `tests/benchmark`, `tests/needs_confirmation`, `tests/oracle`, `tests/roundtrip`);
the test file is the authority, this page is the index to it. `tests/unit/test_docs.py` checks
that every test file is named here, so a new test file has to be recorded before the suite is
green again.

Kinds of anchor:

| kind | meaning |
| --- | --- |
| closed form | an exact expression the code must reproduce, usually to roundoff (1e-9 to 1e-14) |
| standard | a number published in a consensus standard (IEEE Std 80, IEEE Std 81, IEEE Std 367, AMPP SP0177, SP21424) |
| literature | a number published in a paper or textbook with a transcribed value |
| consistency | an identity between two paths of the code (reciprocity, reduction, KCL, backend agreement), which cannot hold by accident |
| placeholder | a literature anchor whose primary value is not transcribed yet; the test fails deliberately and is a non-strict xfail (`tests/needs_confirmation`) |
| oracle | an opt-in comparison with reference values the user obtained for the same case with another program and typed into a private, git-ignored fixture; no oracle reference values or oracle results ship with the repository |

Tolerances are relative unless marked `abs`. "Measured" is the value recorded in the test or its
docstring when the test was written or last updated; "pass" in that column means the test asserts
its band or identity without recording a separate measured value.

## Test counts per tier

`uv run pytest --collect-only -q -p no:cacheprovider` on 2026-12-08:

| tier | collected | runs by default | notes |
| --- | --- | --- | --- |
| unit | 273 | yes | closed forms and consistency checks, documented tolerances |
| benchmark | 101 | yes | standards and literature golden numbers, documented tolerances; `slow` marks the long reference computations |
| needs_confirmation | 15 | yes, as non-strict xfail | literature placeholders awaiting primary documents |
| roundtrip | 5 | yes | F05 byte identity; the private-sample test skips without decks under `tests/data/private/f05/` |
| oracle | 3 | only with `--run-oracle` | skip without the private fixtures |
| total | 397 | | |

The suite takes about four minutes on a 16-thread machine with the compiled kernels
(`uv sync --extra dev --extra fast`), threads pinned to one by `tests/conftest.py`. In a clone
with the compiled kernels a full run (`uv run pytest -q -p no:cacheprovider`, 2026-12-08) gives
378 passed, 4 skipped (the opt-in oracle tier and `test_user_samples_round_trip`, which skips
without F05 decks under `tests/data/private/f05/`) and 15 xfailed (the literature placeholders).
With F05 decks of your own in that folder the round trip runs on them and the oracle tier is the
only skip. Without the compiled kernels (`uv sync --locked --extra dev`, the CI environment) the
grounding performance tests and the compiled-path comparisons skip too.

## Soil resistivity inversion (`docs/soil.md`)

Files: `unit/test_soil_unit.py`, `benchmark/test_soil_benchmarks.py`,
`needs_confirmation/test_soil_literature.py`, `oracle/test_soil_oracle.py`.

| anchor | kind | source | test | tolerance | measured |
| --- | --- | --- | --- | --- | --- |
| Hankel filter tables carry provenance (libdlf package, source SHA-256, reference, increasing log abscissae) | consistency | libdlf export | `test_filter_table_provenance` | exact | pass |
| Lipschitz pairs for every filter: int e^(-c l) J0(l r) dl = 1/sqrt(c^2 + r^2), int e^(-c l) J1(l r) dl = (1 - c/sqrt(c^2 + r^2))/r | closed form | Lipschitz integral | `test_lipschitz_pairs_for_every_filter` (parametrized over all filters) | per-filter tolerance table in the test | pass |
| HANKEL-1: int l e^(-c l) J0(l r) dl = c/(c^2 + r^2)^(3/2) and the J1 analogue on the default pair | closed form | design 6.1 | `test_hankel_1_oracle_default_pair`, `test_hankel_1_filter_oracle` | 1e-5 | pass |
| Resistivity transform limits: T = rho for a half-space, T(0) = rho_bottom, T(inf) = rho_1, two-layer closed form | closed form | Pekeris / Sunde recursion | `test_resistivity_transform_limits_and_closed_form` | 1e-12 (closed form), 1e-3 / 1e-4 (limits) | pass |
| Uniform earth gives rho_a = rho exactly for Wenner, Schlumberger and general arrays | closed form | definition | `test_uniform_earth_is_exact` | 1e-12 | pass |
| General four-electrode array reduces to Wenner and ideal Schlumberger; finite MN error bounded by 4 (MN/AB)^2 | closed form | geometric factor | `test_general_array_reduces_to_wenner_and_schlumberger` | 1e-9; 4 frac^2 + 1e-6 | pass |
| Schlumberger geometric factor K = pi (s^2 - b^2)/(2 b) follows from the general factor | closed form | design 4.1(a) | `test_schlumberger_geometric_factor_confirmed` | 1e-12 | pass |
| Two-layer image series equals the potential superposition; ideal and finite MN agree | consistency | Sunde image series | `test_two_layer_series_matches_potential_superposition` | 1e-10; 1e-6 | pass |
| Filter forward model equals adaptive quadrature for a three-layer soil (slow) | consistency | direct integration | `test_filter_forward_matches_quadrature_three_layer` | 1e-6 | pass |
| Two-layer asymptotes rho_1 (a to 0) and rho_2 (a to inf), monotone between | closed form | Sunde | `test_two_layer_asymptotes_property` | 2e-2 | pass |
| Parameter packing round trip, curve-type labels H and AK | consistency | Koefoed curve types | `test_pack_unpack_and_seed` | 1e-14 | pass |
| Occam smooth inversion recovers a two-layer trend (rho 100 over 300 ohm m) | consistency | Constable, Parker and Constable Occam | `test_occam_recovers_two_layer_trend` | 10 % on the end resistivities; chi2 within 5 % of target | pass |
| SOIL-2L: Sunde / IEEE Std 81 two-layer point rho_a(a = h) = 121.0 ohm m for rho = [100, 300], h = 2 m (K = 0.5), with the asymptotes | standard | IEEE Std 81, Sunde 1949 | `test_soil_2l_published_point_and_asymptotes` | 0.1 ohm m abs; 1e-2 on the asymptotes | pass |
| Filter forward model equals the two-layer image series for Wenner (five contrasts) and Schlumberger (three, with finite MN) | consistency | Sunde image series | `test_forward_matches_two_layer_series_wenner`, `..._schlumberger` | 5e-3 | pass |
| Clean two-layer inversion returns the generating model | consistency | synthetic data | `test_soil_2l_inversion_clean` | 1e-3 on rho and h; rms_log < 1e-5 | pass |
| Noisy two-layer inversion: model within 5 % (rho) and 10 % (h), chi2/dof in [0.3, 3], published-style confidence factors | consistency | synthetic data with seeded noise | `test_soil_2l_inversion_noisy` | 5 %, 10 % | pass |
| BIC selects two layers for a two-layer dataset among four candidates | consistency | Schwarz BIC | `test_bic_selects_two_layers` | exact | pass |
| SOIL-SUPP: a thin intermediate bed is invisible (curves within 1 %) and the two-layer fit returns the surrounding layers | literature | suppression principle (Koefoed) | `test_soil_supp_thin_intermediate_bed_is_invisible` | 1e-2 on the curves; 2 % on rho | pass |
| H, K, A, Q three-layer types recovered with their Dar Zarrouk parameters | consistency | synthetic data | `test_three_layer_types_recovered` | rms_log < 1e-4; 2 % on the end resistivities; 5 % on S and Tr; 10 % on the basement depth | pass |
| BHEE-22: the published model (2026.6 / 92.91 ohm m, 1.7574 m) reproduces its six readings | literature | Dautbasic and Dujak 2022, DOI 10.2478/bhee-2022-0007, Tables I and II | `test_bhee2022_published_model_reproduces_its_data` | 8 % | pass |
| BHEE-22: our least-squares optimum beats the published RMSE in its own metric, rho_2 within 3 %, h within 5 %, rho_1 within 15 %, published Tr inside our 95 % confidence region, corr(rho_1, h) below -0.9 | literature | same | `test_bhee2022_inversion_matches_published_two_layer_model` | as listed | ours (2297, 94.3, 1.688) with RMSE 1.79 ohm m against the published RMSE 2.94 ohm m; corr(rho_1, h) = -0.96 |
| TELFORD: Malagash Wenner field data fit by a two-layer model, rms under 5 %, parameters in physical brackets | literature (data only) | Telford, Geldart and Sheriff 1990, via Unsworth 2009 | `test_telford_malagash_two_layer_fit` | rms_rel < 5 %; rho_1 in [20, 40], rho_2 in [3, 10] ohm m, h in [5, 80] m | pass |
| Telford's published interpretation of the Malagash sounding (rho_1, rho_2, h) | placeholder | Telford et al. 1990 section 8.6 | `test_telford_malagash_published_interpretation` | 10 % on rho, 15 % on h once transcribed | not transcribed (xfail) |
| One Orellana and Mooney master-curve point | placeholder | Orellana and Mooney 1966 | `test_orellana_mooney_master_curve_point` | 1e-2 once transcribed | not transcribed (xfail) |
| IEEE Std 81 two-layer worked example | placeholder | IEEE Std 81-2012 annex | `test_ieee81_two_layer_example` | 10 % on rho, 15 % on h once transcribed | not transcribed (xfail) |
| Soil inversion oracle (opt-in): our forward response of the reference model matches the reference curve; our inversion with the same layer count matches the reference end resistivities and is at least as good a fit | oracle | reference inversion of the same sounding typed in by the user, `tests/data/private/soil_oracle.toml` (git-ignored) | `test_soil_inversion_against_reference_model` | `tolerance_pct` of the fixture (5 % default) | skips without the private fixture; no results are published |

## Earth-return and internal impedance kernels (`docs/lef.md`)

Files: `unit/test_impedance_unit.py`, `needs_confirmation/test_impedance_literature.py`.

| anchor | kind | source | test | tolerance | measured |
| --- | --- | --- | --- | --- | --- |
| CARSON-R: earth resistance omega mu0 / 8 = 0.05922 ohm/km at 60 Hz, 0.04935 at 50 Hz (0.09530 and 0.07942 ohm/mile) | closed form | Carson 1926 | `test_carson_r_earth_resistance_constant` | 1e-4 (tabulated), 1e-12 (formula) | pass |
| CARSON-DE: equivalent depth 658.37 sqrt(rho/f) = 849.9 m (100 ohm m, 60 Hz), 931.0 m (50 Hz) | closed form | Carson, Clem | `test_carson_de_equivalent_depth` | 1e-4 | pass |
| DERI-P: complex depth magnitude 459.5 m at 100 ohm m and 60 Hz, angle -45 degrees | closed form | Deri et al. 1981 | `test_deri_p_complex_depth` | 1e-3; 1e-12 on the angle | pass |
| Kersting modified Carson: 336.4 kcmil 26/7 ACSR self 0.4013 + j1.4133 ohm/mile, mutual at 2.5 ft 0.0953 + j0.8515; reactance factor 0.12134 ohm/mile | literature | Kersting, Distribution System Modeling and Analysis | `test_kersting_modified_carson_recomputed` | 1e-3; 1e-4 | pass |
| Internal impedance of a solid conductor: DC resistance and internal inductance mu0/(8 pi) at low frequency, the sqrt(f) asymptote at high frequency | closed form | Bessel solution, Schelkunoff | `test_internal_solid_dc_and_hf_limits` | 1e-6; 1e-4; 1e-3 | pass |
| Tubular conductor: DC resistance, thin-skin pipe formula at 60 Hz, reduction to the solid conductor | closed form | Schelkunoff 1934, design 4.3.1 | `test_internal_tubular_limits` | 1e-5; 1e-2; 1e-6 | pass |
| Deri complex-depth mutual and self within a few percent of Carson's integral (overhead) | literature | Deri et al. 1981 | `test_deri_vs_carson_integral_overhead` | 2e-2 | 1.4 % on the mutual (2026-11-06) |
| Carson integral first-order series: P = pi/8 - a cos(theta)/(3 sqrt 2); Carson-Clem reactance within 2 %; low-frequency agreement 2e-3 | closed form | Carson 1926 series | `test_carson_integral_first_order_series_and_carson_clem` | 1e-2; 2e-2; 2e-3 | first-order term lowers the earth resistance 5.5 % at a = 0.092 |
| Pollaczek reduces to Carson when every conductor sits at the interface | consistency | Pollaczek 1926 | `test_pollaczek_reduces_to_carson_at_the_surface` | 1e-6 | pass |
| Pollaczek buried mutual tends to Carson-Clem for \|m d\| << 1 | closed form | Pollaczek low-frequency limit | `test_pollaczek_low_frequency_limit_is_carson_clem` | 1e-2 | pass |
| Deri signed-height form against the exact Pollaczek and mixed integrals | literature | Deri et al. 1981 | `test_deri_vs_pollaczek_buried_and_mixed` | 3e-2 | 2.0 % on the overhead-to-buried mutual (2026-11-06) |
| Dispatchers route to the right kernel; impedance matrices symmetric with diagonals at least 0.9 of the earth resistance | consistency | | `test_dispatchers_and_matrix_symmetry` | 1e-12 | pass |
| Kersting Example 4.1 primitive impedance matrix | placeholder | Kersting | `test_kersting_example_4_1_primitive_matrix` | 1e-3 once transcribed | not transcribed (xfail) |
| One exact Pollaczek point (Theodoulidis 2012) | placeholder | Theodoulidis 2012 | `test_theodoulidis_pollaczek_point` | 1e-3 once transcribed | not transcribed (xfail) |
| Dabkowski and Taflove 1979 field case (34 in pipeline beside a 525 kV line) | placeholder | Dabkowski and Taflove 1979 | `test_dabkowski_taflove_field_case` | to be set | not transcribed (xfail) |
| Carson P, Q series coefficients (Dommel) | placeholder | Carson 1926, Dommel EMTP Theory Book | `test_carson_pq_series_point` | to be set | not transcribed (xfail) |

## Inductive LEF engine (`docs/lef.md`)

File: `benchmark/test_lef_benchmarks.py`.

| anchor | kind | source | test | tolerance | measured |
| --- | --- | --- | --- | --- | --- |
| LEF-HAND: I = 1000 A, d = 30 m, rho = 100 ohm m, 60 Hz gives Z_m = 0.0592 + j0.252 ohm/km (\|Z_m\| = 0.259) and E = 259 V/km, E = -Z_m I | closed form | hand calculation from the published Carson-Clem formulas | `test_lef_hand_driving_field` | 1e-4 abs, 1e-3 abs, 1e-3; 1e-12 | pass |
| LEF-HAND: gamma = 0.235 /_78 deg per km and V_inf = \|E/gamma\| about 1.1 kV for the illustrative pipe | closed form | same | `test_lef_hand_chain_saturation_voltage` | 1e-2; 0.5 deg abs; 3e-2 | pass |
| Pipe per-unit-length parameters Z = Z_int + Z_self_earth, Y = G + j omega C, leakage length 1/Re(gamma) | closed form | design 4.3.1 | `test_pipe_pul_parameters_match_design_formulas` | 1e-12 (1e-9 on omega C) | pass |
| LEF-TP: Z_in = Z0 tanh(gamma l) (short) and Z0 coth(gamma l) (open) | closed form | transmission-line theory | `test_lef_tp_two_port_limits` | 1e-12 | pass |
| Norton injections -E/Z and +E/Z reproduce the source-augmented ABCD relations | closed form | design 4.3.4 | `test_norton_injection_equals_abcd_form` | 1e-12, 1e-10 | pass |
| LEF-SAT: open-ended uniform exposure V(x) = (E/gamma) sinh(gamma (x - L/2)) / cosh(gamma L/2) for 1, 7 and 50 segments; long exposure saturates at \|E/gamma\| with a 1/e decay over 1/Re(gamma) | literature | Dabkowski and Taflove / EPRI EL-904 1978 | `test_lef_sat_open_exposure_closed_form` | 1e-9; 1e-6; 5e-2 on the 1/e point | pass |
| Nodal network equals an independent ABCD chain march with a mid-line ground and an insulating joint; KCL at the ground | consistency | | `test_network_matches_abcd_chain_with_grounds_and_joint` | 1e-10; 1e-12 | pass |
| Shield current split: -I_p for a shield coincident with the phase, 0.1 to 0.9 otherwise, shielding factor 0.3 to 1 | closed form | continuously grounded shield | `test_shield_current_split_limits` | 1e-12; bands | pass |
| ROW sectioning: parallel then diverging exposure sectioned at the separation rule and at forced breakpoints | consistency | design 4.3.3 | `test_row_sectioning_parallel_then_diverging` | 1e-6 | pass |
| ROW fault example end to end: V(L) = (E/gamma) tanh(gamma L/2) with E = -Z_m I from the hand chain; symmetric ends; zero at mid-length; sweep doubles \|V\| with the split factor | closed form | design Section 3.3 | `test_row_fault_demo_end_to_end` | 1e-4; 1e-6; 1e-9 | 410.4 V on the example |
| IEEE80-B.1 tolerable voltages: C_s about 0.74, E_touch70 = 838.2 V, E_step70 = 2686.6 V (rho 400, rho_s 2500 ohm m, h_s 0.102 m, 0.5 s); 50 kg body formula | standard | IEEE Std 80 Annex B.1 (flagged for confirmation against the licensed text) | `test_ieee80_b1_tolerable_touch_and_step` | 1e-2; 1e-12 on the 50 kg formula | pass |
| PIPE-THR: case-loaded limits 15 V steady state, 3000 V coating, 5000 V structural give the right PASS/FAIL and margin | standard | NACE/AMPP SP0177 figures as case data | `test_pipe_thresholds_pass_fail` | 1e-9 on the margin | pass |

## Line constants (`docs/line_constants.md`)

File: `benchmark/test_line_constants_benchmarks.py`.

| anchor | kind | source | test | tolerance | measured |
| --- | --- | --- | --- | --- | --- |
| Equilateral line with Carson-Clem earth: Z1 = Zs - Zm, Z2 = Z1, Z0 = Zs + 2 Zm, X1 = (omega mu0 / 2 pi) ln(D/GMR), R1 = R_ac | closed form | Glover and Sarma, Grainger and Stevenson | `test_equilateral_sequence_impedances_closed_form` | 1e-12 | pass |
| Bundle equivalents: sqrt(GMR d), cbrt(GMR d^2), 1.0905 (GMR d^3)^(1/4), resistance/n; bundling lowers X1 | closed form | textbook bundle factors | `test_bundle_equivalents` | 1e-12; 2e-4 on the 1.0905 factor | pass |
| Capacitance from Maxwell coefficients with the earth image: C1 = 2 pi eps0 / (ln(D/r) - ln(H_m/H_s)); no-earth value within 3 %; sequence capacitances; Y = j omega C | closed form | image method | `test_capacitance_against_image_closed_form` | 1e-2; 3e-2; 1e-12 | pass |
| Kron reduction of a grounded shield equals the full solve with V_shield = 0; shield current factors | consistency | Kron | `test_kron_reduction_equals_grounded_shield_solve` | 1e-12 | pass |
| Summary units: Z1 in ohm/km, C1 in nF/km, method name | consistency | | `test_line_constants_summary_and_units` | 1e-12 | pass |
| Kersting Example 4.1 as a transcribed golden case | placeholder | Kersting | see the impedance section | | not transcribed (xfail) |

## Source model (`docs/source_model.md`)

Files: `unit/test_source_model.py`, `unit/test_source_full_solve.py`,
`benchmark/test_source_benchmarks.py`.

| anchor | kind | source | test | tolerance | measured |
| --- | --- | --- | --- | --- | --- |
| One conductor, source V behind Z_s, line z L, short at the far end: I = V/(Z_s + z L), as a zero load and as a bolted fault at terminal 2; source angle rotates the current | closed form | circuit theory | `test_single_conductor_short_at_far_end_closed_form` | 1e-12 | pass |
| Balanced grounded-wye load on an equilateral Carson-Clem line sees Z1: I = V_phase/(Z_s1 + Z1 L + Z_load), balanced phase matrix to 1e-13, zero sum | closed form | symmetrical components | `test_balanced_load_sees_positive_sequence_impedance` (sequence and per-phase source) | 1e-9; 1e-13 | pass |
| Two-source power transfer; an open terminal gives zero series current (series-only) with a note | closed form | loop equation | `test_two_sources_power_transfer_and_open_terminal` | 1e-9 | pass |
| Shield currents equal the Kron factors times the phase currents | consistency | Kron reduction | `test_shield_currents_follow_the_kron_factors` | 1e-12 | pass |
| Far-terminal one-sided fault, other phases open: I_f = V_phase/(Z_s,kk + Z_kk L + Z_f) | closed form | | `test_far_terminal_fault_one_sided_closed_form` | 1e-12 | pass |
| Mid-line two-sided fault: KCL I_1 + I_2 = I_f, each side's loop closed form in the frozen model (exact) and the full model (to the percent), reduction to the one-ended case, fault at terminal 1 | closed form, consistency | | `test_mid_line_fault_two_sided_kcl_and_reduction` (both models) | 1e-12; model-dependent `tol` | pass |
| Frozen model keeps the pre-fault currents on the unfaulted phases | consistency | definition of the frozen model | `test_fault_with_load_keeps_pre_fault_current_on_unfaulted_phases_in_the_frozen_model` | 1e-12 | pass |
| The fault hand-off rebuilds exactly the solved phasor set through `lef.energized_currents`; a given `total_fault_a` stays the 0 degree reference | consistency | | `test_fault_energization_keeps_the_solved_phasors` | 1e-12 | pass |
| Fortescue: Z_abc = A diag(Z0, Z1, Z1) A^-1 against the hand-built matrix, its sequence components and eigenvectors | closed form | Fortescue, Grainger and Stevenson 11.6 | `test_sequence_to_phase_matches_hand_built_matrix` | 1e-14 | pass |
| Terminal and model validation; schema rules (mutual exclusion with given currents, fault inputs, line-length fallback with note, both angles with two sources, line length and fault position consistent with the `[fault_ladder]` block) | consistency | traceability rule | `test_terminal_and_model_validation`, `test_schema_source_block_rules`, `test_schema_source_angles_and_fault_ladder_consistency` | exact messages | pass |
| Radial unloaded line, far-terminal fault through 0, 3 and 0.5 + 1j ohm: full solve equals 3 E/(Z0 + Z1 + Z2 + 3 Zf) of the Kron-reduced line and the frozen model; residuals below 1e-12 | closed form | sequence networks | `test_radial_far_terminal_fault_matches_the_sequence_formula` | 1e-9; 1e-12 | pass |
| Loaded 30 km line, bolted fault at 10 km: KVL, KCL and fault-branch residuals of the full solve below 1e-12; frozen model 1 to 4 % low on \|I_f\|; unfaulted phases move 3 to 30 degrees and more than 3 % | consistency | | `test_loaded_mid_line_fault_full_solution_residuals_and_frozen_error` | 1e-12; bands | frozen 1.9 % low; 12 and 6 degrees, 5 and 16 % |
| Two-ended fault: KCL to 1e-12, open far end reproduces the one-ended closed form, the second source moves terminal 1's share inside the stated band, swapping terminals mirrors I_1 and I_2 | consistency | | `test_two_ended_fault_kcl_reduction_and_mirror` | 1e-12; bands (1e-6 to 3 % bolted, 5 to 25 % through 5 ohm) | 2.1 % bolted, 17.5 % through 5 ohm |
| Charging: open 60 km line against the nominal-pi closed form Y_in = Y/2 + (Z + (Y/2)^-1)^-1 computed independently; open-terminal current exactly zero with a null share; load case terminal currents | closed form | Grainger and Stevenson chapter 6 | `test_open_far_end_charging_equals_the_nominal_pi_closed_form` | 1e-12 | share 0.5 at the open line's source end |
| Charging off reproduces the series solve; fault-node KCL with both half pis; I_f and the Z_f branch current differ by the lumped charging | consistency | | `test_charging_off_reproduces_the_series_solution` | 1e-12; 1e-9 | charging effect on I_f between 1e-6 and 1e-2 |
| Nominal pi against the exact two-port tanh(gamma L)/Zc on a 30 km transposed line; a 120 km line gets the validity note | closed form | distributed-parameter line | `test_nominal_pi_against_the_exact_distributed_line_at_30_km` | solver equal to the scalar pi to 1e-10; ratio - 1 in (-5e-4, -5e-5) | \|I_pi\|/\|I_exact\| = 1 - 1.23e-4 |
| `fault_solve` and `charging` validation (strict boolean, source block only, fault mode only, frozen needs charging off) | consistency | | `test_model_validation_of_fault_solve_and_charging`, `test_schema_fault_solve_and_charging` | exact | pass |
| Given-current reproduction: the steady-state ROW example through the source model equals the same case with the solved currents entered as given currents | consistency | | `test_given_current_reproduction_of_the_source_solve` | 1e-12 on \|V\| | pass |
| Fault with pre-fault load reaches the engine as solved; the rigidly rotated given-current case gives the same \|V\| profile and shield current magnitude | consistency | | `test_fault_with_pre_fault_load_reaches_the_engine_as_solved` | 1e-9; 1e-6 | pass |
| Source model feeds the `[fault_ladder]` solve: the ladder's fault current equals the source total in the inductive and the standalone ladder runs | consistency | | `test_source_model_feeds_the_fault_ladder` | 1e-12 | pass |
| Combined case takes the solved total times the split factor as the electrode current | consistency | | `test_combined_case_takes_the_source_fault_current` | 1e-9 | pass |
| HTML report carries the source table with the model name and the charging currents; provenance keeps the switches | consistency | | `test_report_carries_the_source_table` | exact | pass |
| Model comparison on the examples: charging share 0.3 to 0.6 % at both terminals of the steady-state example, series current lowered 0.05 to 0.2 %; full and frozen equal to 1e-9 on the unloaded fault example, charging raising I_f by 5e-5 to 5e-4; loaded ROW fault with the frozen model 1 to 3 % low on I_f and 3 to 8 % high on \|V\|max | consistency | | `test_fault_solve_models_and_charging_on_the_examples` | bands | 0.43 % and 0.37 % share, 3.9 A of 908 A; I_f 7693.9 against 7693.1 A (0.010 %); frozen 2.0 % low on I_f (5108 against 5210 A), 5.7 % high on \|V\|max (297 against 281 V) |

## Fault current distribution (`docs/fault_ladder.md`)

File: `benchmark/test_fault_ladder_benchmarks.py`.

| anchor | kind | source | test | tolerance | measured |
| --- | --- | --- | --- | --- | --- |
| Semi-infinite ladder input impedance Z_inf = (Z_s + sqrt(Z_s^2 + 4 Z_s R_t))/2 and its fixed-point form; a 400-span ladder reproduces it | closed form | Endrenyi 1967, Sverak | `test_semi_infinite_ladder_input_impedance_closed_form` | 1e-12; 1e-6 | pass |
| Mid-line fault without coupling: I_footing = I_f (Z_inf/2)/(R_t + Z_inf/2); current conservation; GPR = I_footing R_t; shield current decays away from the fault | closed form | IEEE Std 80 Annex C method | `test_mid_line_fault_without_coupling_closed_form` | 1e-4; 1e-9; 1e-12 | pass |
| Coupling lowers the split factor and the fault-tower GPR; 0 < s_c < s_nc <= 1 | consistency | IEEE Std 80 Annex C coupling factor | `test_coupling_reduces_earth_return_and_split_factor_bounds` | ordering | pass |
| Fault at a terminal and a single-span ladder: conservation, terminal GPR | closed form | | `test_fault_at_terminal_and_single_span_cases` | 1e-9; 1e-12 | pass |
| ROW example with per-span currents: the faulted span carries 6000 A, far from the fault the shield current equals the continuously grounded value -Z_m/Z_s I_p, standalone `fault_distribution` mode and the inductive run agree on the split factor and \|V\|max | consistency | | `test_lef_with_fault_ladder_currents_and_standalone_mode` | 1e-9; 5e-2 on the far-field shield current | split factor 0.097 on the example |
| Ladder built from conductor geometry: uniform spans, realistic span resistance, \|Z_m\| < \|Z_s\| | consistency | Phase 2 kernels | `test_from_conductor_geometry_builds_consistent_ladder` | exact | pass |

## Mitigation elements (`docs/mitigation.md`)

Files: `unit/test_mitigation.py`, `benchmark/test_mitigation_benchmarks.py`.

| anchor | kind | source | test | tolerance | measured |
| --- | --- | --- | --- | --- | --- |
| Distributed ribbon over the whole open line equals the open-line closed form with gamma' = sqrt(Z (Y + g)); g = 0 is the unmitigated case; net current to earth cancels for the antisymmetric profile while the gross current does not | closed form | | `test_distributed_ribbon_full_length_closed_form` (g = 0 and 5e-4 S/m) | 1e-9; 1e-12 | pass |
| Half-length ribbon equals a hand-built ABCD cascade of two uniform segments; KCL at the junction | closed form | | `test_distributed_ribbon_half_length_matches_abcd_cascade` | 1e-10; 1e-12 | pass |
| A decoupler at the pipe end equals a Termination ground of the same resistance (profiles of V and I) | consistency | | `test_decoupler_at_end_equals_termination_ground` | 1e-12 | pass |
| Mid-length decoupler: current jump equals V/R, and \|V\| there drops below 0.2 of the unmitigated value | consistency | | `test_decoupler_mid_length_kcl_and_reduction` | 1e-10; 1e-12 | pass |
| Coupled pi stamp reduces to the scalar stamps when the mutual is zero (4 x 4 against two 2 x 2) | closed form | Wedepohl 1963, Paul chapter 4 | `test_coupled_pi_stamp_reduces_to_scalar_stamps_without_mutual` | 1e-12 (1e-9 on the far end) | pass |
| Coupled solve without mutual equals an independent scalar nodal assembly of pipe, ribbon and bonds | consistency | | `test_coupled_solve_without_mutual_equals_independent_scalar_assembly` | 1e-10 | pass |
| KCL at every bond on both lines with the mutual on; open ribbon ends | consistency | | `test_coupled_kcl_at_bonds_with_mutual` | 1e-10, 1e-12 | pass |
| Zero-resistance bonds every 10 m approach the distributed model | consistency | distributed limit | `test_coupled_zero_resistance_bonds_approach_distributed_model` | 1e-2 on \|V\|; 2e-2 on the current | sag error about 0.3 %, loop current about 0.1 % |
| Engine level: open bonds with the mutual off give the unmitigated pipe; a grounded unbonded ribbon still shields; bonded coupled and distributed models agree within 3 % but differ | consistency | | `test_coupled_ribbon_engine_open_bonds_and_mutual_off_gives_unmitigated` | 1e-9; 3e-2 | 1.1 % at 1 m offset (1.5 % at 2 m) |
| Conductance sources: given, from the element resistance 1/(R L), from Sunde; resistivity at the ribbon depth from the soil model; bond chainages | closed form | Sunde 1949 | `test_ribbon_conductance_sources` | 1e-12 | pass |
| Chainage checks against the pipe length; coupled ribbon inside the pipe steel refused (centre distance 0.424 m against 0.4318 + 0.008 m); zero conductance refused | consistency | | `test_engine_checks_against_pipe_length`, `test_engine_refuses_coupled_ribbon_inside_pipe_wall_and_zero_conductance` | exact | pass |
| Schema and loader messages (one conductance source, ranges, unique names, bonds, offset, stated mu_r, mode) | consistency | | `test_schema_ribbon_conductance_sources_and_messages`, `test_loader_resolves_mitigation_and_checks_pipe_length` | exact | pass |
| SUNDE hand number: horizontal wire rho = 100 ohm m, L = 100 m, a = 0.01 m, h = 1 m gives R = 1.991 ohm | literature | Sunde 1949 (IEEE Std 80 Table 7, Dwight 1936) | `test_sunde_hand_number_and_ribbon_conductance` | 1e-12 on the formula, 2e-3 abs on the number | 1.991 ohm |
| COMMON: two identical coupled open lines in the same field take the common mode V = (E/gamma_c) sinh(gamma_c (x - L/2))/cosh(gamma_c L/2), gamma_c = sqrt((Z + Z_m) Y), no bond current; a single line differs by more than 10 % | closed form | modal theory | `test_two_identical_coupled_lines_common_mode_closed_form` | 1e-9 | pass |
| Mitigation demo end to end: Sunde conductance recorded, \|V\|max and the corrosion density more than halved, criteria turn to PASS, dataset and report carry the elements | consistency | example | `test_mitigation_demo_end_to_end` | 1e-12 on the recorded conductance; factor 0.5 | 21.6 V / 48.7 A/m2 to 9.1 V / 20.6 A/m2 |
| MONOTONE: a ribbon grown symmetrically about the exposure middle of the 500 m steady-state demo lowers \|V\|max and the density monotonically from the unmitigated case with the field unchanged | consistency | | `test_symmetric_ribbon_growth_on_steady_state_demo_is_monotone_from_zero` | strict decrease; total reduction above 0.3 % | about 0.5 % total reduction (gamma L well below 1) |
| One-ended ribbon growth on the 3 km demo: monotone decrease, full ribbon beats the unmitigated pipe, the first step sits above it; sweeps by element name | consistency | | `test_ribbon_extension_lowers_voltage_and_density_monotonically` | ordering | pass |
| The fault mode, also with `shield_model = "fault_ladder"`, and the combined case accept mitigation elements (resistance source, coupled ribbon with the ladder, report figure, decoupler in the combined case) | consistency | | `test_fault_and_combined_modes_accept_mitigation` | 1e-12 on the conductance | pass |

## AC corrosion (`docs/accorrosion.md`)

File: `unit/test_accorrosion.py`.

| anchor | kind | source | test | tolerance | measured |
| --- | --- | --- | --- | --- | --- |
| i_ac = 8 V/(pi rho d) re-derived from the disc spread resistance R = rho/(4 a) = rho/(2 d); 10 V, 25 ohm m, 1 cm2 gives 90.27 A/m2 | closed form | AMPP SP21424 / ISO 18086 / EN 15280 | `test_formula_from_disc_spread_resistance` | 1e-12; 0.01 abs on the worked number | 90.27 A/m2 |
| Scaling: linear in V, inverse in rho, inverse in sqrt(area) | closed form | same | `test_vectorised_scaling_and_errors` | 1e-12 | pass |
| Criteria rows and peak location; rows absent without thresholds | consistency | | `test_assessment_rows_and_peak_location` | 0.05 abs | pass |
| Steady-state example end to end: resistivity source "soil model top layer", holiday diameter 11.28 mm, density from \|V\|max, criteria rows, sweep metric, report | consistency | example | `test_steady_state_example_end_to_end` | 1e-9; 0.01 mm abs | 3.58 V and 8.08 A/m2 on the example |

## Grounding (`docs/grounding.md`)

Files: `benchmark/test_grounding_benchmarks.py`, `unit/test_layered_greens.py`,
`unit/test_layered_accuracy.py`, `unit/test_greens_fast.py`, `unit/test_surface_fast.py`,
`unit/test_grounding_junctions.py`, `benchmark/test_grounding_performance.py`,
`needs_confirmation/test_grounding_literature.py`, `oracle/test_grounding_oracle.py`.

### Closed forms, standards and the MoM solver

| anchor | kind | source | test | tolerance | measured |
| --- | --- | --- | --- | --- | --- |
| HEMI-1: R = rho/(2 pi a) = 31.831 ohm (rho 100, a 0.5 m), V(2 m, 10 A) = 79.577 V | closed form | design 6.1 | `test_hemisphere_and_sphere_closed_forms` | 1e-4; 1e-12 | pass |
| SPHERE-1: isolated sphere 15.915 ohm; with the surface image at 2 m depth 17.905 ohm | closed form | design 6.1 | same | 1e-4 | pass |
| ROD-1..4: Dwight R = rho/(2 pi L) (ln(4L/a) - 1): 59.8 ohm (rho 150, 8 ft, 5/8 in), 12.0 (rho 30), 34.7 (rho 100, 3 m, 12.7 mm), 18.0 (6 m, 20 mm); ROD-4 33.5 ohm by Dwight's formula (rho 100, 3 m, radius 8 mm) | closed form | Dwight 1936, IEEE Std 80 | `test_rod_dwight_values` | 1e-2 (per-case `rel`); 2e-2 on the 6 m rod | pass |
| Two-layer image series at the surface equals the Phase 1 Hankel-filter potential (Lipschitz link) | consistency | Sunde | `test_two_layer_image_series_matches_hankel_filter_at_the_surface` | 1e-6 | pass |
| Two-layer reduces to uniform when rho_2 = rho_1; reciprocity; point-source value rho/(2 pi r) | consistency | | `test_two_layer_reduces_to_uniform_and_is_reciprocal` | 1e-12; 1e-6 | pass |
| Finite line-source closed form against quadrature | closed form | | `test_line_source_potential_closed_form_vs_quadrature` | 1e-6 | pass |
| MoM rod against Dwight (three rods); GPR = R for 1 A; leakage sums to the injection; leakage denser at the tip | closed form | Dwight | `test_mom_rod_vs_dwight` | 3e-2; 1e-12; 1e-10 | within 1 %, slightly below, as non-uniform leakage must |
| MoM rod converges with segmentation | consistency | | `test_mom_rod_converges_with_segmentation` | 1e-2 | pass |
| MoM horizontal wire against Sunde | closed form | Sunde 1949 | `test_mom_horizontal_wire_vs_sunde` | 4e-2 | within 1 % |
| Surface potential far field rho I/(2 pi r); touch below GPR; step decays | closed form | | `test_mom_surface_potential_far_field_and_touch_step` | 2e-2 | pass |
| Two-layer trends: equal layers equal uniform; resistive bottom raises R, conductive lowers it; a rod crossing the interface sits between the uniform brackets | consistency | | `test_mom_two_layer_trends` | 1e-9; ordering | pass |
| IEEE80-B.1 closed forms: n = 11, L_c = 1540 m, C_s = 0.74, E_touch70 = 838.2 V, E_step70 = 2686.6 V, R_g = 2.78 ohm, GPR = 5304 V, K_i = 2.272, K_ii = 0.57, K_h = 1.225, K_m = 0.89, K_s = 0.406, E_m = 1002.1 V (fails), E_s = 609.5 V (passes) | standard | IEEE Std 80 Annex B.1 (flagged for confirmation against the licensed text) | `test_ieee80_b1_closed_forms` | 1e-2 (voltages), 3e-3 (R_g, GPR), 5e-3 abs (K_ii, K_m), 2e-3 abs (K_h, K_s), 1e-9 (n, K_i) | pass |
| Sverak resistance equals Sverak's equation written out in the test (B.1 inputs) | closed form | Sverak | `test_ieee80_sverak_matches_the_written_out_equation` | 1e-12 | pass |
| IEEE80-X: MoM solve of the B.1 grid, R_g in [2.60, 2.85] ohm (EPRI TR-100622 2.67, Sverak 2.78), corner-mesh touch within -20 % / +10 % of EPRI's 984.3 V, surface grid consistent, four-fold symmetry | standard, literature | IEEE Std 80 B.1, EPRI TR-100622 | `test_mom_ieee80_b1_grid_resistance_and_touch` | bands; 5e-2; 1e-9 | 2.65 ohm (Galerkin), 952 V mesh voltage |
| Frequency-domain solve reduces to the LF solve at 1 mHz; an end-fed 300 m wire shows series attenuation and reciprocity | consistency | Grcev / Dawalibi | `test_frequency_domain_reduces_to_lf_and_shows_attenuation` | 1e-3; 1e-8 on reciprocity | pass |
| B.1 example end to end through the CLI in both modes: R_g band, GPR = I R, 770 segments, 1540 m, touch band, touch limit 840.5 V FAIL, step PASS, \|Z\| within 2 % of R | standard | | `test_ieee80_b1_example_end_to_end` | bands; 1e-3 on the limit | pass |
| Grounding assessment uses the case limits (840.6 V touch) | consistency | | `test_grounding_assessment_uses_case_limits` | 1e-3 | pass |
| Galerkin testing is stable under crossing positions where midpoint collocation swings +/-7 % | consistency | | recorded in `docs/grounding.md` | | measured 2026-11-06 |

### N-layer Green's function and its accuracy

| anchor | kind | source | test | tolerance | measured |
| --- | --- | --- | --- | --- | --- |
| Two-layer top-layer points through the layered kernel against the image series (points, lines) | consistency | Sunde image series | `test_two_layer_top_layer_matches_image_series` | 1e-7; 2e-6 on lines; 1e-3 with a finite radius | pass |
| Observation below the interface against the lower-medium image series rho_1 (1 + K)/(4 pi) sum K^n [...] | closed form | Tagg / Telford | `test_two_layer_observation_below_interface_matches_lower_medium_images` | 1e-7 | pass |
| Uniform limit with four equal layers, source and observation in any layer | closed form | | `test_uniform_limit_in_any_layer` | 1e-8 on points; 3e-6 on lines (the near-interface tests below tighten the line case to 1e-8) | pass |
| Reciprocity across three layers; potential and normal current continuity at the interfaces | consistency | | `test_reciprocity_and_interface_continuity_three_layers` | 1e-8; 1e-5; 1e-2 on the current | pass |
| Three layers with merged lower layers equal the two-layer series | consistency | | `test_three_layer_with_merged_lower_layers_equals_two_layer_series` | 1e-7 | pass |
| A rod crossing the interface solves, equals the uniform solve when the layers agree, is bracketed by the uniform rods otherwise | consistency | Dwight brackets | `test_rod_crossing_interface_solves_and_matches_uniform_when_layers_agree` | 2e-6 | pass |
| Small grid in the invented five-layer soil of the pole example runs in both modes, \|Z\| within 5 % of R | consistency | | `test_small_grid_in_five_layer_soil_runs_lf_and_frequency` | 5e-2 | pass |
| Near-interface accuracy (a): three and four equal layers reproduce the uniform closed form 2 rho/(4 pi L) [asinh((L - t)/d) + asinh(t/d)] on every pair of the pole electrode (0.5 and 0.25 m segments, points at the wire radius), the Galerkin matrix, the 12 m grade grid through the direct kernel and the table, and the LF solve | closed form | uniform half-space | `test_equal_layers_reproduce_the_uniform_closed_form`, `test_equal_layers_lf_solve_and_surface_match_the_uniform_solve` | 1e-8 | 3e-16 on every potential-matrix entry and grade value (roundoff) |
| Near-interface accuracy (b): the remainder holds no path with fewer than two reflections: at lambda = 10/h_min every remainder value is below 10 exp(-lambda h_floor) while the unsubtracted kernel is large | consistency | ray expansion | `test_remainder_decays_like_a_two_reflection_image` (three soils) | bound | pass |
| Closed-form terms: count n + 1 - \|o - s\|, weights rho_1 r_0 and rho_1 (1 - r_0^2) r_1, reciprocity of the weights | closed form | | `test_closed_form_terms_are_reciprocal_and_complete` | 1e-13 | pass |
| Near-interface accuracy (c): adaptive source quadrature against 24- and 48-fold subdivided references in the invented five-layer soil of the pole example and 32- and 64-fold references for 1 to 2 m segments in thin-layer soils; far pairs bit-identical to the single rule on the compiled path and within two ulp (5e-16) on the numpy path, whose vectorised sums run over different index sets; the plain rule is off by more than 1e-7 | consistency | | `test_source_quadrature_converged_in_the_five_layer_soil`, `test_source_quadrature_converged_with_long_segments_in_thin_layers` | 1e-8 (references agree to 2e-9); exact or 5e-16 | adaptive 1.8e-9 on the pole electrode (references 6.5e-12 apart) and 2.4e-9 to 9.3e-9 on the long segments; plain rule 5.4e-7 on the pole electrode and 5.4e-5 to 3.1e-3 on the long segments; the 6183 far pairs identical on both paths (2026-12-08) |
| Two-layer line sources through the layered kernel against the image series and the lower-medium series | consistency | | `test_two_layer_line_sources_match_the_image_series_to_1e8` | 1e-8 | pass |
| Lower-medium line series reduces to the uniform half-space and to the point series | closed form | | `test_lower_medium_line_series_reduces_to_the_image_soil_and_the_uniform_half_space` | 1e-14; 1e-10 | pass |
| Pole electrode under the interface of a two-layer soil (250/100 and 100/400 ohm m) against the exact ray series on every pair and the grade grid through both paths; the far filter alone misses | closed form | exact two-layer series | `test_pole_under_the_interface_in_a_two_layer_soil_against_the_exact_series` | 1e-8 | 4.2e-10 on the pairs, 1.4e-9 on the grade grid through either path |
| Zero-radius point sources one above the other meet the exact series through the near filter; the far filter alone misses | consistency | | `test_zero_radius_point_sources_one_above_the_other` (numpy and numba) | 5e-8; 1e-8 off-axis | 1.2e-8 (3.3e-8 with the floor alone); far filter 2.8e-5 |
| Remainder continuous across the filter switch radius; the clamp moves it by no more than a few 1e-8 of the potential | consistency | | `test_remainder_is_continuous_across_the_filter_switch` | 5e-9 at the switch; 5e-8 for the clamp | 2.0e-9 at the switch, 4.7e-9 for the clamp (invented five-layer soil, 2026-12-08) |
| Reciprocity with the closed-form terms | consistency | | `test_reciprocity_with_the_closed_form_terms` | 1e-8 | pass |
| Compiled path equals numpy with the closed-form terms and the adaptive pieces (point, line, grade table) | consistency | | `test_compiled_path_matches_numpy_with_the_closed_form_terms` | 1e-10 | pass |
| Every solver path splits conductors at the interfaces (vertical, sloping, horizontal; three and five layers) | consistency | | `test_every_solver_path_splits_conductors_at_the_interfaces`, `test_rod_pieces_do_not_straddle_the_0p8_m_interface` | exact (60 segments for the 30 m rod) | pass |
| Cut rule in metres equals the kernel check (`INTERFACE_TOL_M` = 1e-9 m): a 2e-8 m end above an interface solves through both entry points to 1e-3 of the exact placement, a 5e-10 m one is neither cut nor refused | consistency | | `test_segmentation_cut_rule_matches_the_kernel_check_in_metres` | 1e-3 | pass |
| Same-layer remainder identities with subnormal divisors fall back to direct exponentials (`EXP_RATIO_FLOOR` = 1e-290) | consistency | | `test_same_layer_remainder_identities_survive_subnormal_divisors` | 1e-9 (1e-10 at the kernel level) | pass (without the floor the identities would cost 1.2e-6 of the potential) |

### Compiled kernels, grade-level table, node detection, performance

| anchor | kind | source | test | tolerance | measured |
| --- | --- | --- | --- | --- | --- |
| Backend selection and fallback (`set_backend`, environment, per call) | consistency | | `test_backend_selection_and_fallback` | 1e-12 | pass |
| Compiled image series (105 orders, \|K\| = 0.6) and five-layer kernel equal numpy for point and line sources in every layer pair; two-layer through the layered kernel | consistency | | `test_image_soil_compiled_equals_numpy`, `test_layered_soil_compiled_equals_numpy_every_layer_pair`, `test_two_layer_layered_kernel_compiled_equals_numpy` | 1e-10 | pass |
| Ring plus rod in the five-layer soil: resistance, leakage and surface potentials identical across backends; `kernel_backend` recorded | consistency | | `test_solver_results_identical_across_backends` | 1e-10 (1e-9 on leakage) | pass |
| Grade table against the direct layered path on the pole example (frequency-domain and LF), potentials, touch and step maxima, line profile | consistency | | `test_pole_example_frequency_domain_matches_direct_to_1e6`, `test_pole_example_lf_matches_direct_to_1e6` | 1e-6 | 1.0e-9 on potentials, 2.3e-9 on the step grid, 7.4e-11 and 3.4e-10 on the touch and step maxima (invented five-layer soil, 2026-12-08) |
| B.1 grid (110 segments) in the five-layer soil: potentials, step grid, maxima, far points | consistency | | `test_b1_grid_five_layer_matches_direct_to_1e6` | 1e-6 | 1.7e-9 on the full 770-segment grid at 200 nodes per decade (4.2e-7 at 50, 2.6e-8 at 100, 1.0e-10 at 400; invented five-layer soil, 2026-12-08) |
| Depth grid follows the smoothness scale (geometric ratio exp(ln 10/200) below the first layer, uniform ln 10/200 h_1 inside it; 297, 77, 4 and 149 nodes in the stated cases) | closed form | design of the table | `test_depth_grid_follows_the_smoothness_scale` | exact | pass |
| Many distinct source depths (sloping wire) use the graded grid; horizontal layers keep their exact depth | consistency | | `test_many_distinct_source_depths_use_the_graded_depth_grid` | 1e-6 | pass |
| 30 m rod in a three-layer soil (60 and 119 segments) and a 0.4 to 15 m slope (two segment lengths) on the graded grids | consistency | | `test_deep_rod_three_layer_soil`, `test_sloping_conductor_three_layer_soil` | 1e-6 | pass (a uniform 128-node depth grid misses 1e-6 by 1.05 to 1.7 times on the potential and 8.9 to 21 times on the step grid, measured 2026-12-08) |
| Table nodes equal the numpy reference to 1e-14 when filled by numpy and to 1e-12 when filled by the compiled kernel | consistency | | `test_table_takes_the_graded_depth_nodes_of_the_pole` | 1e-14; 1e-12 | pass |
| Compiled table evaluation equals numpy | consistency | | `test_compiled_table_evaluation_equals_numpy` | 1e-10 | pass |
| Image-series soils keep their closed-form path bit for bit and report `image`; method switch by argument and environment; summaries record the method | consistency | | `test_image_soils_keep_their_closed_form_path`, `test_method_switch_argument_and_environment`, `test_summary_records_the_surface_method` | exact | pass |
| T junction (rod through a ring) detected equals the explicit connection; a floating rod has one node more and a different leakage | consistency | explicitly drawn connection | `test_t_junction_rod_through_ring_equals_explicit_connection` | 1e-10 | pass |
| Gap within the tolerance closes (resistance to 2e-3 of the exact connection), beyond it stays open; end-point snapping merges nodes; X crossings connected on request only; layer splits kept; idempotent | consistency | | `test_t_junction_within_tolerance_is_closed_and_beyond_is_not`, `test_end_point_snapping_merges_near_coincident_nodes`, `test_x_crossing_connected_on_request_only`, `test_junction_detection_keeps_layer_splits_and_is_idempotent` | 2e-3; 1e-10; exact | pass |
| Performance (compiled, `slow`, skipped without numba): B.1 grid (770 segments) in a \|K\| = 0.6 two-layer soil under 10 s and equal to the numpy coarse solve to 1e-10; in the five-layer soil under 60 s, inside the uniform brackets and at its present resistance (a regression pin, not an acceptance bound); the 71 x 71 surface grid with its stride grids through the table under 10 s and within 1e-6 of the direct path | consistency | | `test_b1_grid_two_layer_under_10_s`, `test_b1_grid_five_layer_under_60_s`, `test_b1_grid_five_layer_surface_grid_under_10_s` | wall-clock bounds; 1e-10; 1e-5 on the pinned 0.752230 ohm; 1e-6 | 2.0 s (numpy 58.9 s); 9.0 to 9.5 s in the invented five-layer soil, R 0.7522298 ohm (numpy 190 s); 0.65 to 0.80 s through the table (direct 77 s); 16-thread machine, 2026-12-08 |
| IEEE Std 80 Example B.2 (the B.1 grid with 20 rods of 7.5 m): R_g by Schwarz's equation against the published value; the rod diameter, the Schwarz k1, k2 curve readings, R_g, E_m and E_s to transcribe | placeholder | IEEE Std 80 Annex B.2 | `test_ieee80_b2_grid_with_rods` | 2e-2 on R_g once transcribed | not transcribed (xfail) |
| One frequency-dependent impedance point (Grcev 1996 or Grcev and Dawalibi 1990) | placeholder | Grcev | `test_grcev_frequency_dependent_impedance_point` | to be set | not transcribed (xfail) |
| Grounding oracle (opt-in): single-conductor single-segment fixtures reproduce the reference earth potentials at the reference observation points with the reference leakage; every fixture's GPR within the band with a fine segmentation, and a single-conductor fixture's also with the reference segment count; off-conductor observation potentials within the band | oracle | reference results of the user's own runs typed in by the user, `tests/data/private/grounding_oracle_*.toml` (git-ignored) | `test_green_function_at_observation_points`, `test_gpr_within_band` | `kernel_tolerance_pct` (0.2 % default), `gpr_tolerance_pct` (5 % default), `observation_tolerance_pct` | skips without the user's private fixtures; no results are published |

## Combined fault case (`docs/combined.md`, `docs/reporting.md`, `docs/grounding.md`)

File: `benchmark/test_combined_benchmarks.py`.

| anchor | kind | source | test | tolerance | measured |
| --- | --- | --- | --- | --- | --- |
| Superposition identities: inductive alone gives \|V_pipe\|, conductive alone gives \|phi_earth\|, doubling the fault doubles the coating stress, the stress never exceeds the sum of the parts, the nearest chainage is reported | consistency | design Section 7 Phase 4 | `test_combined_reduces_to_each_part` | 1e-9 | pass |
| Combined example end to end: coating stress at least half the inductive extreme, electrode resistance positive, coating-stress and IEEE 80 touch rows, dataset written | consistency | example | `test_combined_example_end_to_end` | exact | 6587 V coupled (7653 V superposed) coating stress on the example, which solves the coupled default (Phase 9b, `docs/combined.md`) |

## F05 interoperability (`docs/f05.md`)

Files: `unit/test_f05_grammar.py`, `roundtrip/test_f05_roundtrip.py`,
`unit/test_phase0.py` (guardrail).

| anchor | kind | source | test | tolerance | measured |
| --- | --- | --- | --- | --- | --- |
| Grammar loads and interprets an invented deck (units, measurement kind, method, readings, layers with an empty thickness, line numbers) | consistency | design 5.2; invented deck syntax (module keyword DEMOSOIL; keywords, field layouts and values made up) | `test_grammar_loads_and_interprets` | exact | pass |
| Unknown translations and short records are refused | consistency | | `test_grammar_rejects_unknown_translations_and_missing_fields` | raises | pass |
| Mapping: imperial spacings in feet to metres, apparent resistance V/I to rho_a = 2 pi a V/I, ohm-ft layers to ohm m, case dictionary | closed form | geometric factor, 1 ft = 0.3048 m | `test_mapping_to_sounding_and_soil` | 1e-8 (allclose) | pass |
| Writer replaces the reading lines, the method line and the layer lines (red pencil; the comment and blank lines that follow a replaced line go with it) and leaves the other lines byte-identical; round trip of the sounding and the soil | consistency | | `test_writer_replaces_records_red_pencil` | 1e-9; 1e-12 | pass |
| Skeleton lists every keyword path with field counts and occurrences, meanings TODO; the deck's terminator, or `END` when the deck has none | consistency | | `test_skeleton_lists_paths_without_meanings` | exact | pass |
| Grammar discovery: empty directory, missing directory, one file | consistency | | `test_find_grammar_files_and_skip_when_absent` | exact | pass |
| Guardrail: `.F05` accepted, F21/X21/F11/F09 refused by the reader and the CLI; skeleton written | consistency | interop boundary | `test_f05_guardrail` | exit codes | pass |
| Lossless round trip of an invented deck (17 lines, CRLF and LF, a comment with commas, a blank line holding a space, missing final newline) | consistency | invented deck syntax (module keyword DEMOSOIL) | `test_round_trip_is_byte_identical`, `test_tolerates_lf_only_and_final_newline` | byte identity | pass |
| Tree structure, fields, a quoted string with backslashes, a space and a comma kept as one field, depths | consistency | | `test_tree_structure_and_fields` | exact | pass |
| Red-pencil edit touches one line only; insertion and removal | consistency | | `test_red_pencil_edit_touches_one_line_only` | exact | pass |
| The user's own decks under `tests/data/private/f05/` (git-ignored) round trip byte for byte | consistency (private) | the user's sample decks | `test_user_samples_round_trip` | byte identity | skips without decks; no results are published |

## KMZ import (`docs/kmz.md`)

Files: `unit/test_kmz.py`, `unit/test_kmz_grounding.py`,
`benchmark/test_kmz_grounding_benchmarks.py`.

| anchor | kind | source | test | tolerance | measured |
| --- | --- | --- | --- | --- | --- |
| Placemark reader: names, kinds, folders, descriptions, vertex counts, KMZ and KML, inventory lengths | consistency | | `test_read_kmz_placemarks` | 1e-2 on lengths | pass |
| Geodesy: a degree of longitude 111.32 cos(lat) km, a degree of latitude 110.9 km at 29.76 degrees; UTM and equirectangular round trips; Origin shift | literature | WGS84 degree lengths | `test_local_projection_geodesy` | 1e-2; 3e-3 for the builtin plane; 1e-7 degrees round trip | pass |
| Offset polyline: parallel offsets, mitred corner at (90, 10), chainages | closed form | planar geometry | `test_offset_polyline_geometry` | exact | pass |
| ROW case from a template: validates, pipe at depth, phases at height, five spans from six structures, fault tower, offsets 30 m, runs through the engine | consistency | | `test_build_row_case_from_template` | 1e-2; 1 m on offsets | pass |
| Common drafting conventions: vertex = structure, shared Origin pin, two circuits (offsets 33 and 42 m), error messages | consistency | | `test_build_row_case_vertices_origin_two_circuits` | 1 m on offsets | pass |
| Exact segment-polygon clipping on square, L and U shapes; point in polygon with tolerance; areas | closed form | planar geometry | `test_clip_axis_line_exact_and_concave` | exact | pass |
| Mesh in a square (9 x 9 lines, 1540 m) and an L shape (12 bars, 800 m, every segment inside) | closed form | hand-computed lengths | `test_mesh_in_polygon_square_and_l_shape` | exact | pass |
| IEEE 80 B.1 grid from 22 explicit bar lines reproduces the `geometry_grid` case: 770 segments, length, resistance, GPR, touch maximum, criteria names | consistency | | `test_b1_bars_reproduce_geometry_grid_case` | 1e-6 (1e-9 on the length) | pass |
| The generated 7 m mesh gives the same segment set as the explicit bars (770 segments, 880 with 1 m subdivision) | consistency | | `test_b1_mesh_matches_explicit_bars` | 1e-6 | pass |
| L-shaped mesh case: 12 bars, 520 m bars plus 280 m perimeter, ring closed with 7 vertices, surface grid from the polygon bounds plus margin | closed form | | `test_l_shape_mesh_case` | 1e-5 | pass |
| Rods from points with the template rod data (3.048 m, 7.9 mm), node detection at 0.5 m connects rod tops on bars and corners, a near rod only inside the tolerance; explicit overrides | consistency | | `test_rods_from_points_and_node_detection` | exact | pass |
| Both grounding modes end to end through the CLI with template and generated grids | consistency | | `test_end_to_end_both_modes` | exact | pass |
| Origin frame in UTM and equirectangular; raw coordinates without the pin; ring geometry preserved to 2 mm | consistency | | `test_origin_frame_and_equirectangular` | 1e-6; 2e-3 | pass |
| Error messages name the missing option or placemark kind | consistency | | `test_error_messages`, `test_spacings_without_mesh_refused`, `test_polygon_holes_are_read_and_refused`, `test_template_electrodes_must_agree_on_material_and_gmr` | exact | pass |
| Shipped substation example: 5 x 3 lines, 8 bars, 406 m mesh, 18 m leads, three rods, inline variant identical to 1e-4 m, LF run | consistency | | `test_substation_demo_example`, `test_shipped_grounding_template_validates` | 0.1 m; 1e-4 | pass |
| Zero junction tolerance refused in `freq_grounding` and noted in `lf_grounding`; the Origin pin is never a rod; a reflex corner 4 mm off a grid line is snapped; elements outside the surface grid are noted | consistency | | `test_zero_junction_tolerance_refused_in_freq_grounding_and_noted_in_lf`, `test_origin_pin_is_never_a_rod`, `test_mesh_line_near_collinear_interior_edge_is_snapped`, `test_elements_outside_surface_grid_are_noted` | 1e-9 on lengths | pass |
| KML mesh B.1 grid in the IEEE80-X band: 1540 m, 770 segments, R_g in [2.60, 2.85] ohm, GPR = I R_g, touch within the EPRI band | standard | IEEE Std 80 B.1, EPRI TR-100622 | `test_kml_mesh_ieee80_b1_band` | bands; 1e-12; 5e-2 | pass |

## Schema, CLI, results and documentation

Files: `unit/test_phase0.py`, `unit/test_report.py`, `unit/test_docs.py`, `unit/test_examples.py`.

| anchor | kind | source | test | tolerance | measured |
| --- | --- | --- | --- | --- | --- |
| The ROW fault example (`examples/row_fault_demo.toml`) validates and converts (two-layer soil, three conductors, 500 m pipe, coating, split factor) | consistency | design Section 3.3 | `test_row_fault_example_validates_and_converts` | exact | pass |
| The soil examples (`examples/soil_*.toml`) validate; structured validation errors; canonical JSON and SHA-256 deterministic; JSON Schema export | consistency | | `test_soil_examples_validate`, `test_structured_validation_errors`, `test_canonical_json_is_deterministic`, `test_json_schema_export` | exact | pass |
| CLI validate, schema, version; every mode the schema lists is implemented, a ROW case switched to `em_fields` fails validate, run and sweep (exit 1), as do an unknown sweep key and an engine refusal (with its message, no traceback) | consistency | | `test_cli_validate_schema_version`, `test_cli_every_schema_mode_is_implemented_and_misused_em_fields_is_refused` | exit codes | pass |
| `schema --out`, `f05-import --out` and `f05-export --out` create the folder they write into (the F05 steps on the demo deck and its grammar) | consistency | | `test_cli_output_commands_create_missing_folders` | exit codes | pass |
| Provenance record: tool version, case hash, dependency versions, thread pins, settings | consistency | | `test_provenance_record` | exact | pass |
| Polyline CSV and resampling; soil model derived quantities (reflection coefficients, Dar Zarrouk S and Tr); sounding geometric factors | closed form | | `test_polyline_csv_and_resample`, `test_soil_model_derived_quantities`, `test_sounding_validation` | exact | pass |
| HTML and PDF report from a run directory for the soil, LEF and grounding examples (embedded PNG figures, provenance, headline numbers, the limitation statement in the HTML header and among the PDF cover lines) | consistency | | `test_html_report_from_run_dir` | exact | pass |
| The text summary of `run` closes the criteria table with the note that results require review by a qualified engineer, a sentence the report's limitation statement contains | consistency | | `test_cli_summary_prints_the_review_note_under_the_criteria` | exact | pass |
| Report re-renders source-model runs whose summaries lack terminal currents and charging shares and prints no share for an open terminal | consistency | | `test_source_report_renders_summaries_without_terminal_currents_and_open_terminals` | exact | pass |
| VTK export of grounding (770 line cells, 71 x 71 structured grid) and LEF runs | consistency | | `test_vtk_export_of_grounding_run`, `test_vtk_export_of_lef_run` | exact | pass |
| Guide commands name registered CLI commands and existing example, script and doc files, and use every CLI command; the walkthrough scripts carry them in order, token by token (files, flags, sweep parameters and values, the run-id placeholder excepted), and run nothing the guide lacks; every doc is indexed; this record names every test file | consistency | Phase 10 | `test_guide_commands_name_existing_cli_commands_and_files`, `test_guide_paths_in_prose_exist`, `test_walkthrough_scripts_carry_the_guide_commands_in_order`, `test_every_doc_is_listed_in_the_index`, `test_verification_record_names_every_test_file` | exact | pass |
| Shipped examples: every case file under `examples/` validates (`schema.validation_errors` empty) and converts through `loader.to_engine` without being run, the TOML files that are not case files are exactly the listed cross-section, the guide names every shipped TOML, KML and F05 file, and both walkthrough scripts run every case file except the one listed as named but not run (the 40 s grid sweep) | consistency | release checklist item 3 (`docs/release.md`) | `test_example_inventory`, `test_example_validates_and_converts_without_running` (one per case file), `test_every_shipped_example_is_named_in_the_guide`, `test_walkthrough_scripts_name_every_case_file` (both scripts) | exact | pass |

## Coupled conductive fault case (`docs/combined.md`, Phase 9b)

Tests: `tests/unit/test_coupled.py`, `tests/benchmark/test_coupled_benchmarks.py`. The engine uses
the raw Galerkin potential matrix without symmetrisation; on the example it is symmetric entrywise
to 4.6e-7.

| Anchor | Kind | Source | Test | Tolerance and result |
|---|---|---|---|---|
| Insulated pipe returns the superposition | consistency | limit of the coupled system as the coating conductance vanishes | `test_insulated_pipe_returns_the_superposition` | 1e-9 on the pipe potential and earth potential profiles |
| No sources give zero | consistency | linearity | `test_no_sources_gives_zero` | exact |
| Bare pipe beside a footing equals a two-electrode MoM solve | consistency | equipotential bare electrode (coating 1e-5 ohm m2, gamma l = 0.025) against `mom.solve_grounding` of the same two electrodes | `test_bare_pipe_equals_two_electrode_mom` | 1e-6 on the pipe potential and the footing GPR |
| Reciprocity of the potential-coefficient matrix | consistency | Galerkin symmetry | `test_reciprocity_of_the_potential_matrix` | raw engine matrix entrywise symmetric between 1e-12 and 1e-6 relative to each entry (below 1e-7 outside the footing block, whose plain fill is the grounding module's); the plain source-radius fill is shown to be more than 1e-2 asymmetric; reciprocity footing to pipe and rod to ribbon at 1e-6 |
| KCL: injected current equals the sum of leakage currents | consistency | charge conservation | `test_kcl_injected_equals_leakage` | 1e-12 relative |
| Distributed ribbon collects conductive current; 1 km away it collects nothing | consistency | earth-potential field of the footing | `test_distributed_ribbon_collects_conductive_current`, `test_distributed_ribbon_far_from_the_footing_collects_nothing` | stated bands; far ribbon within 1e-6 of the no-ribbon solve |
| Bare ribbon without footing matches the inductive distributed model | consistency | same element resistance in both models | `test_distributed_ribbon_without_footing_matches_the_distributed_model` | directional 10 % band |
| Appurtenance conventions: an ungrounded appurtenance takes the pipe potential and its touch is the pipe potential minus the grade potential, a bonded large electrode pulls the potential to the earth potential, touch falls with the ground resistance | consistency | limits R to infinity and R to 0 | `test_ungrounded_appurtenance_touch_is_pipe_minus_grade_potential`, `test_bonded_large_electrode_pulls_the_appurtenance_to_the_earth_potential`, `test_appurtenance_touch_falls_with_the_ground_resistance_and_reports_the_electrode_potential` | pass |
| Rod resistance against Dwight | closed form | Dwight (1936) | `test_rod_resistance_against_dwight` | within 3 % |
| Example end to end, superposition switch, well-coated pipe as a short floating electrode, three-layer soil through the layered kernel, pipe piece length converged, solve time | consistency | `fault_coupled_demo.toml`, `fault_combined_demo.toml` | `tests/benchmark/test_coupled_benchmarks.py` | `coupling = "superposition"` reproduces `engine.combined` to 1e-9 on the coating stress and touch maxima; 5 m pieces converged to 3.2e-4 on the coating stress maximum; 388 unknowns, about 0.05 s in all and 0.008 s in the dense solve with one BLAS thread (measured 2026-12-08 on a 16-thread machine) |

## Full-wave frequency-domain solve (`docs/fullwave.md`, Phase 9c)

Tests: `tests/unit/test_fullwave.py`, `tests/benchmark/test_fullwave_benchmarks.py`,
`tests/needs_confirmation/test_fullwave_literature.py`.

| Anchor | Kind | Source | Test | Tolerance and result |
|---|---|---|---|---|
| Complex wavenumber limits | closed form | k^2 = omega^2 mu0 eps - j omega mu0 sigma; good conductor k = (1 - j)/delta; free space k = omega/c | `test_wavenumber_definition_and_limits` | roundoff |
| Modified image theory coefficient and vector-potential image rule | closed form and consistency | Takashima, Nakae and Ishibashi (1980, 1981); Gamma to +1 at low frequency and to (eps_r - 1)/(eps_r + 1) at high frequency; the image rule checked without image code: a rod driven from grade in the half-space equals a 2L rod in the infinite medium fed at its centre with 2I, a buried wire at depth h equals two wires at -h and +h in the infinite medium | `test_mit_coefficient_limits_and_vector_image_sign_rule`, `test_image_rule_rod_at_grade_equals_a_centre_fed_double_rod_in_the_infinite_medium`, `test_image_rule_buried_wire_equals_two_mirrored_wires_in_the_infinite_medium`, `test_shared_fill_matches_the_public_builders` | limits exact; rod 5.8e-8 at 60 Hz and 9.1e-5 at 1 MHz (tolerances 1e-6 and 1e-3); wire 1.7e-7 at 60 Hz and 1.7e-3 at 1 MHz (tolerances 1e-6, 5e-4 at 100 kHz, 5e-3), residual bounded by \|1 - Gamma\| |
| Limitation of the vector-potential image against the quasi-static solve | consistency (known model difference) | +Gamma is the large-scale limit of the half-space TE reflection coefficient (u1 - u0)/(u1 + u0) (Sommerfeld; Wait); expected reactance excess of a horizontal wire small against the skin depth 1 + (ln(l/h) - 1)/(ln(2l/a) - 1) = 1.337 (Grover's straight-filament Neumann integrals; 20 m, 5 mm, 0.5 m deep) | `test_horizontal_wire_reactance_against_the_quasi_static_solve` | measured 1.369 at 60 Hz, 1.365 at 1 kHz, 1.348 at 10 kHz (within 3 % of the formula), 1.232 at 100 kHz where the skin depth is below the wire length; resistances within 1.2e-6, 9.1e-5, 3.4e-3; rod reactance 0.989 at 1 kHz |
| Static parts reproduce the quasi-static closed forms; dynamic kernel is the smooth remainder | consistency | subtraction of the 1/R part | `test_static_parts_reproduce_the_quasi_static_closed_forms`, `test_dynamic_kernel_is_the_smooth_remainder` | pass |
| Low-frequency limit equals the quasi-static solve | consistency | `mom.solve_grounding_frequency` at 60 Hz and 1 Hz (the resistance, potentials and currents; at 60 Hz the reactance is 5e-4 of R and is not tested here, see the row above) | `test_low_frequency_limit_matches_the_quasi_static_solve` | 1e-4 on the static-referenced impedance, 0.1 degree |
| Static reference bound | consistency | the uniform first-order gauge term is the first order of e^{-jkR}/R, uniform while \|k\| R is small; reported while \|k\| D <= 0.3, D the bounding-box diagonal of nodes and images | `test_static_reference_is_masked_above_the_kd_bound` | on the 10 m rod (D = 20 m) the term fits P - P_static within 1.1 % at 60 Hz, 7.3 % at \|k\| D = 0.31 and 12.8 % at 0.56 (asserted below 8 % at the bound, above 10 % at 10 kHz); NaN above the bound, two-node injection never masked |
| Matrices symmetric, solution reciprocal, two-node injection reads the impedance between the nodes | consistency | reciprocity, linearity | `test_matrices_are_symmetric_and_the_solution_reciprocal`, `test_two_node_injection_reads_the_impedance_between_the_nodes` | 1e-10 |
| Segment-length rule, burial rule, schema requirements, CLI end to end, surface grid | consistency | numerical controls | the remaining unit tests | pass |
| Half-wave dipole in free space against the induced-EMF method | literature (closed form of the method) | Balanis, Antenna Theory, section 8.5, eqs. 8-60a and 8-60b: 73.13 + j42.54 ohm with eta = 120 pi | `test_induced_emf_closed_form_reproduces_the_textbook_value`, `test_half_wave_dipole_in_free_space_against_the_induced_emf_method` | \|Z_in\| within 3 % in the thin-wire limit (a = L/1e8); reactance within 5 % at a = L/1e4 |
| Short dipole radiation resistance | literature | Balanis eq. 4-37, 20 pi^2 (L/lambda)^2 = 1.974 ohm at L = 0.1 lambda | `test_short_dipole_radiation_resistance` | within 6 % at a = L/1e4 |
| Buried horizontal wire monotone above the inductive corner; rod \|Z\| at 1 MHz above its DC resistance; examples passive and timed | consistency | trends of the published harmonic-impedance curves | `test_horizontal_wire_impedance_is_monotone_above_the_inductive_corner`, `test_rod_impedance_at_1_mhz_exceeds_its_dc_resistance`, `test_examples_end_to_end_passive_and_timed` | pass; grid example sweep 39 s single-threaded |
| Grcev and Dawalibi 1990 rod, Grcev 1996 60 m grid, Grcev and Heimbach 1997 grids | placeholder | figures named in the test file; values still to be transcribed from the papers | `tests/needs_confirmation/test_fullwave_literature.py` | xfail until transcribed |

## Transients by the frequency-domain method (`docs/transients.md`, Phase 9d)

Tests: `tests/unit/test_transient.py`, `tests/needs_confirmation/test_transient_literature.py`. The
transient solve runs on the full-wave sweep of Phase 9c; the closed forms (Heidler, double
exponential and their derivatives, the double exponential spectrum, the Lorenz-gauge term) are
written in the test file.

| Anchor | Kind | Source | Test | Tolerance and result |
|---|---|---|---|---|
| Time grid definition | closed form | N_fft the smallest power of two with N_fft dt >= T, f_k = k / (N_fft dt), df = 1 / L, f_nyq = 1 / (2 dt) | `test_time_grid_definition` | exact |
| Spectrum convention | closed form | I_k = dt rfft(i) against I0 [1/(alpha + jw) - 1/(beta + jw)]; the alias term of the onset kink dt^2 i'(0+) / 12, (pi / 10)^2 / 12 = 8.2e-3 relative at f_nyq / 10 (Poisson summation) | `test_spectrum_convention_against_the_analytic_double_exponential` | 1e-3 up to f_nyq / 40 (6.5e-4 measured; 1.05e-3 at f_nyq / 30), DC bin 7e-7, alias term within 10 % at two time steps (8.4e-3 measured) |
| Resistive ground: v = R i for every waveform kind, exact and interpolated transfer | consistency | linear system identity | `test_resistive_ground_gives_r_times_the_current` | 1e-9 of the crest; the sampled current exact at its samples, chord error 1.3 % of I0 between them (bound h^2 max\|i''\| / 8; pinned within 25 % as the present state) |
| R-L series with the Heidler current | closed form | v = R i + L di/dt with the analytic derivative | `test_rl_series_with_the_heidler_current_exact_and_interpolated_transfer` | 9.8e-11 of the crest with the exact transfer (asserted 1e-6); 5.1e-5 with the transfer at 6 points per decade interpolated (asserted 1e-4; the measured band pinned within 30 % as the present state of the PCHIP interpolation, to be lowered when a causal interpolation replaces it) |
| R-L series with the double exponential: Gibbs ringing of the onset step | closed form | the exact response steps by L I0 (beta - alpha) at t = 0; band-limited reconstruction rings as 0.25 / n of the crest at sample n, also at the end of the window (the wrap point) | `test_rl_series_with_the_double_exponential_rings_at_the_onset` | the 1 % crossing at sample 25 from either end (1.04 % at 24, 0.9995 % at 25, the 1 % point of the 0.25 / n law; pinned within 5 %); asserted below 1e-2 from sample 30 to 30 samples before the end (0.83 % there); 19.5 % at sample 1, 0.25 % at 100 (measured); 1 / n decay within 10 %, 0.25 / n within 20 % |
| Checks refuse with the quantity and the fix named | consistency | window too short (time of the cutoff crossing), time step too coarse (Nyquist ratio), sweep above df, sweep below f_need, phase step of 90 degrees or more | `test_check_window_too_short_names_the_time_the_current_falls_below_the_cutoff`, `test_check_time_step_too_coarse_names_the_nyquist_ratio`, `test_check_sweep_must_start_at_or_below_df_and_reach_f_need`, `test_check_phase_continuity_refuses_a_step_above_90_degrees` | the crossing time within 1 % of the closed form; the ratios and frequencies in the messages |
| Interpolation band on the 10 m rod | consistency | PCHIP of ln\|Z\| and phase against ln f at the geometric midpoints of the 17-point sweep against `solve_fullwave` there | `test_interpolation_band_on_the_rod_at_the_sweep_midpoints` | 0.77 % in \|Z\| and 0.79 degree measured (asserted 2 % and 2 degrees); 0.31 % and 0.30 degree with the example's 23 points |
| Linearity | consistency | doubling I0 doubles v | `test_linearity_doubling_i0_doubles_the_response` | 1e-12 |
| Causality and wrap-around of a delayed current | consistency and closed form | the interpolated transfer is causal only at the sweep points; the Lorenz-gauge term -K (j omega)^(1/2), K = sqrt(mu0 rho) / (2 pi), has a t^(-3/2) tail K Q t^(-3/2) / (2 sqrt pi) | `test_causality_and_wrap_around_with_a_delayed_heidler_current` | pre-onset 2.9e-3 of the crest within 10 dt, 8.8e-4 at 2 us (17-point sweep; asserted below 5e-3 and 1.5e-3, pinned within 30 % as the present state); floor 3.0e-4 at 16 points per decade (asserted below 6e-4, pinned), 2.2e-5 with the gauge term taken off (relative to the Lorenz-gauge crest, asserted below 5e-5); the term's response at the end of the grid 2.7 times the closed-form direct tail (its periodic images double it); the crest 14 % lower in the Lorenz gauge than with the uniform term taken off over the whole band (a convention sensitivity, not the static reference of docs/fullwave.md, which is defined only below \|k\| D = 0.3) (a 1e-6 band is not reachable by the method, docs/transients.md) |
| Waveform closed forms and timing marks | closed form | double exponential crest time ln(beta / alpha) / (beta - alpha) and half-value root; Heidler eta and crest; marks monotone; delay shifts the marks | `test_waveform_closed_forms_and_timing_marks` | within one dt; Heidler crest 0.15 % below I0 (asserted 2 %) |
| Probes: touch and step identities, DC transfer, the quasi-static tail, impulse quantities | consistency | touch = v_feed - phi_p, step = phi_p - phi_q; probe DC transfer = quasi-static `surface_potential` per ampere; on the slowly varying tail (20 to 200 us) touch and step follow (R_LF - phi_dc) i(t) and (phi_dc,p - phi_dc,q) i(t) while the GPR does not follow R_LF i(t) (the Lorenz-gauge term cancels in the differences); R_LF < Z_imp < max \|Z_k\| | `test_probes_touch_and_step_identities_and_the_dc_transfer` | 1e-12; tail ratios 0.990 to 0.993 (1 m), 0.990 to 0.994 (3 m), 0.993 to 0.995 (step), asserted within 2 %, the GPR off by up to 7.5 %; touch crest at 1 m below the GPR crest; every check ratio in the summary |
| Example end to end through the CLI, R_LF against Dwight, dataset, report, sweep command | closed form and consistency | Dwight (1936) rho / (2 pi l) (ln(4 l / a) - 1) = 11.98 ohm; the impulse coefficient of a 10 m rod with a microsecond front above 1 | `test_cli_end_to_end_on_the_lightning_demo` | R_LF 11.904 ohm (0.6 % below Dwight, asserted 1 %); Z_imp 14.99 ohm, A = 1.259; Z_imp independent of I0 to 1e-9; f_need_product / f_M = 0.18 and the propagation turns (42 degrees for the 4 m partner, 105 for the rod bottom) in the checks below the measured phase steps, the node-step warning present and no f_need warning; the report's probe table states the Lorenz-gauge convention and lists touch and step first |
| Schema and loader refusals of the [transient] section | consistency | messages name the fix | `test_schema_refusals_of_the_transient_section`, `test_loader_builds_the_transient_extras_and_reads_the_samples_sidecar` | pass; any [[observation]] refused (a surface grid or a profile along a conductor), a shared field named once in the kind refusal, the sidecar refusals reaching `emitool run` as a `refused:` line with exit 1 |
| Grcev and Dawalibi 1990 rod transient, Grcev 2009 impulse coefficient, Grcev 1996 60 m grid transient | placeholder | values still to be transcribed from the papers | `tests/needs_confirmation/test_transient_literature.py` | xfail until transcribed |

## Open verification items

The 15 placeholders above (Telford's Malagash interpretation, an Orellana and Mooney point, the
IEEE Std 81 worked example, Kersting Example 4.1, a Theodoulidis Pollaczek point, the Dabkowski
and Taflove field case, Carson's P and Q coefficients, IEEE Std 80 Example B.2, a Grcev
frequency point, the three Grcev harmonic-impedance points
(Grcev and Dawalibi 1990 rod, Grcev 1996 60 m grid, Grcev and Heimbach 1997 grid) and the three
Grcev transient points) wait for the primary documents; each moves to `tests/benchmark` once its
values are transcribed. The IEEE 80 closed-form expressions remain flagged for confirmation
against the licensed text; reproducing Annex B.1 is the check applied. The oracle fixtures are
private, and the comparisons they produce stay with the user; none is published here.
