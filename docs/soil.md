# Soil resistivity inversion (Phase 1)

Everything here is public science: Sunde (1949), Pekeris (1940), Koefoed (1979),
Guptasarma & Singh (1997), IEEE Std 81.

## Pipeline

1. **Geometric reduction** (`engine.models.geometric_factor`): `rho_a = K V/I` with the general
   four-electrode factor; Wenner `2 pi a`, Schlumberger `pi (s^2 - b^2)/(2 b)` (derived from the
   general factor and checked in the tests).
2. **Forward model** (`engine.soil.forward`): Pekeris/Sunde recursion for the resistivity
   transform `T(lambda)`; the half-space part is analytic and only `T - rho1` (which decays like
   `exp(-2 lambda h1)`) goes through the digital linear filter. Wenner uses the J0 difference,
   ideal Schlumberger the J1 form, finite-MN Schlumberger and general arrays the potential
   superposition.
3. **Filters** (`engine.soil.filters`): tables loaded from `data/hankel_filters.json`, exported
   from the open-source `libdlf` package with provenance (source file SHA-256, reference, license).
   Default pair: Guptasarma-Singh 120-pt J0 and 140-pt J1. Convention
   `int K(l) J_nu(l r) dl ~ (1/r) sum W_j K(b_j/r)`, verified against Lipschitz closed forms.
4. **Closed-form reference** (`engine.soil.twolayer`): Sunde image series for two layers, summed
   adaptively.
5. **Inversion** (`engine.soil.invert`): log-parameterised, log-residual least squares (TRF
   with bounds, or LM), deterministic multistart from a curve-derived seed, BIC/AIC layer-count
   selection, Jacobian covariance and correlation, damped resolution matrix, Dar Zarrouk
   parameters with confidence factors, curve-type label (H/K/A/Q). `residual="linear"` fits
   apparent resistivity directly (for like-for-like comparison with papers that do so). Occam
   smooth inversion on fixed layers for the many-layer mode.

## Running

```
uv run emitool validate examples/soil_wenner_demo.toml
uv run emitool run examples/soil_wenner_demo.toml --out runs
uv run emitool run examples/soil_malagash_telford.toml --out runs --json
```

Outputs under `runs/<run_id>/`: `result.nc` (xarray/NetCDF), `result.json` (summary with layer
table, CIs, Dar Zarrouk, correlation matrix), `provenance.json`.

## Reading the result honestly

A conductive layer is resolved through `S = h/rho`, a resistive one through `Tr = h rho`; the
individual `h` and `rho` of such layers trade off along the equivalence valley, which shows up as
a correlation near +/-1 and a wide confidence factor. A thin intermediate-resistivity bed is
suppressed (nearly invisible). Prefer the BIC-selected layer count; more layers always fit better.
