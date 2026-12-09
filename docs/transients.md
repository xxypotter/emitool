# Transients by the frequency-domain method on the full-wave sweep (Phase 9d, item T)

Public sources: L. Grcev and F. Dawalibi, "An electromagnetic model for transients in grounding
systems", IEEE Trans. Power Delivery 5(4), pp. 1773-1781, 1990 (the frequency-domain method and the
harmonic impedance as the scalar potential of the feed per ampere); L. Grcev, "Computer analysis of
transient voltages in large grounding systems", IEEE Trans. Power Delivery 11(2), 1996 (the same
method on grids); L. Grcev, "Impulse efficiency of ground electrodes", IEEE Trans. Power Delivery
24(1), 2009 (impulse impedance, impulse coefficient, transient impedance); F. Heidler, "Analytische
Blitzstromfunktion zur LEMP-Berechnung", 18th ICLP, Munich 1985 (the current function adopted by
IEC 62305-1). Package `engine.transient` (`waveforms`, `response`), case mode
`analysis.mode = "transient"`, on top of the full-wave solve of `docs/fullwave.md`.

## Scope and limits

- The electrode, the earth and the harmonic solve are those of `em_fields`: a homogeneous lossy
  earth of resistivity `rho` and relative permittivity `eps_r` (`soil.model = "uniform"`,
  `soil.eps_r`), thin wires buried or at grade, one injection, the explicit sweep
  `frequency.sweep_hz`, the segment-length and thin-wire rules. The potentials are the
  Lorenz-gauge scalar potentials of `em_fields`, and the harmonic impedance at the feed is the
  scalar potential of the feed per ampere as Grcev and Dawalibi 1990 define it (the uniform
  first-order gauge term is part of it, see the tail paragraph below).
- The system is linear: the response to the waveform is the inverse transform of the product of
  its spectrum with the harmonic transfer functions. Nothing non-linear is modelled.
- Not included: a layered earth (no layered full-wave kernel), soil ionisation around the
  electrode at high current density, the concave CIGRE front, frequency-dependent soil parameters
  (rho and eps_r are constants of the case).
- The one-sided grid: the current and the response are periodic with the grid length L, so the
  current must have decayed within the window (checked) and the response's own tail wraps around
  (measured and stated below).

## Method

With `i(t)` the injected current, `I(f)` its Fourier transform, `H(f)` a harmonic transfer function
per ampere (the feed impedance `Z(f)`, a node potential or the potential at a probe point), the
time-domain quantity is

    v(t) = F^-1 { H(f) I(f) }

(Grcev and Dawalibi 1990). On the uniform grid `t_n = n dt`, `n = 0..N_fft-1`, with `i_n = i(t_n)`,

    I_k = dt sum_n i_n e^{-j 2 pi k n / N}      (numpy rfft scaled by dt)
    f_k = k / (N_fft dt),  k = 0..N_fft/2
    v_n = irfft(H_k I_k, N_fft) / dt

`I_k` approximates the continuous transform at `f_k` (validated against the closed-form transform of
the double exponential, acceptance (e)); Hermitian symmetry (rfft / irfft) makes `v` real, so the
one-sided grid is enough. With `H = R` constant the chain returns `R i_n` to roundoff (acceptance
(a)); with `H = R + j omega L` it returns `R i + L di/dt` to 1e-10 of the crest for a smooth current
(acceptance (b1)).

Definitions reported (Grcev 2009): the impulse impedance `Z_imp = v_max / i_max`, crest of the
transient GPR over crest of the current; the impulse coefficient `A = Z_imp / R_LF` with `R_LF` the
low-frequency resistance (the quasi-static `solve_grounding` in the uniform soil); the transient
impedance `z(t) = v(t) / i(t)` where `|i(t)|` exceeds 1 % of its crest (NaN elsewhere); the crest
values and times of the current and the GPR and their lag; the timing marks of the current (time to
crest, the 10 % and 90 % times on the front, the 50 % time on the tail; threshold crossings
interpolated linearly between samples).

## Waveforms (`engine.transient.waveforms`)

Every waveform is an engineering input of the case (`[transient.source]`); no standard waveform is
typed into the code or the tests.

- Heidler (Heidler 1985, the IEC 62305-1 form), with `x = (t - d) / tau1`:

      i(t) = (I0 / eta) x^n / (1 + x^n) exp(-(t - d) / tau2),   eta = exp(-(tau1 / tau2) (n tau2 / tau1)^(1/n))

  `eta` is the approximate crest correction: for n = 10, tau1 = 1 us, tau2 = 50 us the crest is
  0.15 % below I0 (measured). The onset is smooth (`i` grows as `x^n`), which is why the response
  to it is free of ringing. `x^n / (1 + x^n)` is evaluated as the logistic function of `n ln x`;
  the derivative `(I0 / eta) e^{-t/tau2} [n g (1 - g) / t - g / tau2]` is closed form.
- Double exponential:

      i(t) = I0 (exp(-alpha (t - d)) - exp(-beta (t - d))),   beta > alpha > 0
      crest at t - d = ln(beta / alpha) / (beta - alpha),   I(f) = I0 [1 / (alpha + j omega) - 1 / (beta + j omega)] e^{-j omega d}

  Its derivative jumps from 0 to `I0 (beta - alpha)` at the onset (the module returns that
  right-limit value at t = d), so the inductive part of any response steps there and the
  band-limited reconstruction rings (below).
- Sampled: `time_s,current_a` from a CSV sidecar read relative to the case file (header exactly
  `time_s,current_a`, strictly increasing times, at least two samples); linear interpolation
  between the samples, zero before the first, held at the last value after the last one (the tail
  check then bounds that value). The chord error of a 0.1 us sampling of the Heidler front above is
  1.3 % of I0 (`h^2 max|i''| / 8` with `|i''|` up to 11 I0 / tau1^2), so sample a front finely.

## Time grid and checks (`engine.transient.response`)

Inputs `time_step_s` = dt and `window_s` = T, both required. `N_fft` is the smallest power of two
with `N_fft dt >= T`; the grid is `t_n = n dt`, its length `L = N_fft dt >= T`, the frequencies
`f_k = k / L` with the step `df = 1 / L` and the Nyquist frequency `f_nyq = 1 / (2 dt)`. The waveform
is evaluated on the whole grid. Every refusal is a `ValueError` (exit 1 in the CLI) naming the
quantity and what to change:

1. Tail: `|i(t_last)| <= tail_cutoff x crest` (numerical control, default 1e-3), else
   "window_s too short: the current is still x of its crest at the end of the FFT window L ...; it
   falls below tail_cutoff at t = ... s, so set window_s to at least that". The time is found on a
   geometric extension of the grid up to 1e4 windows and refined by bisection; a sampled current
   held at a value above the cutoff is reported as never falling below it.
2. Nyquist: `|I_{N/2}| <= spectrum_cutoff x max_k |I_k|` (numerical control, default 1e-3), else
   "time_step_s too coarse: the spectrum at the Nyquist frequency ... Hz is x of its maximum; halve
   the time step".
3. Sweep coverage below: the lowest sweep frequency `f_1 <= df`, else "add a sweep frequency at or
   below df". The DC bin `k = 0` takes the quasi-static value and nothing is interpolated below
   `f_1`.
4. Sweep coverage above: `f_need` is the highest FFT frequency at which `|I_k|` still exceeds
   `spectrum_cutoff x max |I_k|`; the highest sweep frequency must satisfy `f_M >= f_need`, else
   "add sweep frequencies up to at least f_need". Above `f_M` the transfer functions are held at
   their `f_M` value. Every bin there is below the cutoff by construction, bin by bin, not the
   band in total: above `f_need` the example's Heidler current still holds 2.5 % of `sum |I_k|`
   (8.9 % for the double exponential of the tests), so a sweep that ends exactly at `f_need`
   passes the check with no margin and still differs from one that reaches 10 MHz. Measured on
   the rod (0.5 m segments, dt 10 ns, window 800 us): holding `Z` at `Z(f_need) = 27.7 ohm`
   instead of letting it rise to 58.4 ohm at 10 MHz lowers the crest by 0.55 % for the Heidler
   current and 1.2 % for the double exponential, and moves the waveform by up to 1.3 % of the
   crest (at 1.05 us) and 17 % of the crest (at t = 0, the onset step) respectively. Keep `f_M`
   several times `f_need`: the example runs at `f_need / f_M = 0.13`, and with that margin a sweep
   extended to 50 MHz (0.15 m segments) changes the double-exponential crest by 4.6e-4. The
   summary also reports `f_need_product`, the highest FFT frequency at which the GPR spectrum
   `|Z_k I_k|` (Z held above `f_M`) still exceeds the cutoff of its own maximum (1.81 MHz on the
   example, 0.18 of `f_M`; it lies above `f_need` because `|Z|` rises with frequency), and warns
   when `f_need / f_M` exceeds 0.5 or `f_need_product` lies above `f_M`.
5. Phase continuity: the unwrapped phase of the feed impedance must change by less than 90
   degrees between neighbouring sweep frequencies, else "add sweep frequencies between f_i and
   f_i+1". The same rule is applied to every probe transfer function (a convention of this
   implementation): a surface point `R` metres from the feed turns its phase by about the
   propagation phase `Re k R` per interval at the top of the sweep, 51 degrees for the 4 m step
   partner of the example at 7 to 10 MHz (`Re k R` predicts 42), 167 degrees for a point 10 m away
   with the 17-point sweep at 5 to 10 MHz (refused). The rule is necessary, not sufficient: a true
   turn beyond 180 degrees per interval appears as a small step, which the unwrapped phase cannot
   see. With the 17-point sweep a point 20 m from the rod turns by about -380 degrees between 5
   and 10 MHz (measured on an 86-point sweep from its point nearest 5 MHz, 4.88 MHz) and the check
   sees -10, a point 30 m away turns by about -560 and the check sees 173 (aliased to the other
   side); both are refused through another interval, 107 degrees at 1 to 2 MHz and that 173,
   incidentally rather than by the rule. The design rule for the sweep is therefore
   `(Re k(f_i+1) - Re k(f_i)) R_max < pi / 2` for the farthest probe point (and node); the
   summary reports that turn (`propagation_turn_max_deg_probes` and `_nodes`: 42 and 105
   degrees on the example, 177 degrees for the rod bottom with the 17-point sweep, 213, 355 and
   532 for points 12, 20 and 30 m away) and warns when the probe value exceeds 180 degrees. The
   node potentials are not held to the 90-degree rule: along an electrically long electrode the
   propagation phase `Re k x` of a node `x` metres from the feed turns by more than 90 degrees per
   interval at the top of the sweep. On the 10 m rod with the 17-point sweep node 19 of 21 (0.5 m
   above the bottom) steps by 180 degrees between 5 and 10 MHz and the bottom node by 175 (its
   phase 96.7 degrees at 5 MHz, -87.8 at 10 MHz) while its `|H|` falls monotonically, 3.76, 2.35,
   1.73 and 1.31 V/A at 3, 5, 7 and 10 MHz against 47 to 58 V/A at the feed, so it is propagation
   delay, not a zero crossing; with the example's 23 points the largest step is 109 degrees at the
   bottom node between 7 and 10 MHz. The largest node step is reported as information with a
   warning at 90 degrees or more, because the winding sits where the current spectrum is already
   far below the cutoff (`|I| / max` 7.6e-7 at 5 MHz, 4.7e-11 at 10 MHz on the example): the node
   crests change by 9e-4 at most between the 17-point and an 86-point sweep on the rod (1.9e-4
   with the 23 points), and by 4e-3 at most (median 4e-4) between a 17-point and a 43-point sweep
   on the 20 m grid of `docs/fullwave.md` (385 nodes, 366 of them with a step of 90 degrees or
   more and several where the coarse unwrap picks a branch a full turn off, `Z_imp` 9.8485 against
   9.8483 ohm). A larger electrode or a faster front moves the winding into the band that matters,
   and the reported step is then an aliased value: re-run with a denser top of the sweep when
   `phase_step_max_deg_nodes` is at or above 90 degrees and the node crests matter.
6. The summary reports every ratio the checks used (`checks`: tail ratio, Nyquist ratio,
   `f_1 / df`, `f_need / f_M`, `f_need_product / f_M`, the largest phase steps of the feed, the
   probes and the nodes, the propagation turns of the farthest probe point and node with their
   distances) and the DC mismatch `|Z(f_1) - R_LF| / R_LF` (2.6e-3 on the rod: the Lorenz-gauge
   term at 50 Hz); `warnings` lists the advisories above (the CLI prints them, the report shows
   them under the checks table).

Checks 1 to 4 run before the harmonic sweep, so a wrong grid is refused at once; check 5 runs on
the sweep.

## Transfer functions and interpolation

The sweep gives, per ampere, at `f_1 < ... < f_M`: the feed impedance `Z`, every node potential and
the potential at every probe point (`FullwaveSolution.surface_potential`). The DC values come from
the quasi-static `mom.solve_grounding` in `SoilModel.uniform(rho)` with the same electrodes and
segmentation controls: `Z(0) = R_LF`, every node `R_LF` (equipotential), probe `surface_potential`
per ampere. Between `f_1` and `f_M` the values are interpolated onto `f_k` by PCHIP
(`scipy.interpolate.PchipInterpolator`) of `ln|H|` and of the unwrapped phase of `H` against
`ln f` through the M sweep points; held above `f_M`; the DC bin as stated. One implementation,
`interpolate_transfer(f_sweep, h_sweep, h_dc, f_grid)`, serves a scalar or an array of transfer
functions (shape `(M,)` or `(M, n)`); a positive grid frequency below `f_1` is refused.

Measured band on the 10 m rod (acceptance (d)): with the 17-point sweep of
`examples/rod_harmonic_impedance.toml` (two to three points per decade), `Z` interpolated at the
geometric midpoints of neighbouring sweep frequencies against `solve_fullwave` at those midpoints
is within 0.77 % in `|Z|` and 0.79 degree in phase, the largest in the inductive rise between
300 kHz and 10 MHz (below 1e-4 and 0.02 degree up to 14 kHz). The lightning example adds six
points in that rise (23 points), which brings the band to 0.31 % and 0.30 degree; 8 points per
decade give 3.6e-4 and 0.20 degree, 16 per decade 4.3e-5 and 0.03 degree. The headline numbers
move little with the density: `Z_imp` is 14.992 ohm with 17 points, 14.991 with 23 and 14.988
with 86 (16 per decade) for the example's rod and current on a 0.655 ms grid. Where a phase step
or the band matters, add sweep points between the frequencies the message names.

The interpolated transfer function is causal only at the sweep points: PCHIP of the magnitude and
of the phase separately does not keep the Kramers-Kronig relation, so a small response appears
before the onset of a delayed current (acceptance (g), numbers below) and shrinks with the sweep
density.

### The DC bin and the Lorenz-gauge tail

The `k = 0` bin sets the mean of `v(t)`: with `R_LF` there the mean of the response is exactly
`R_LF Q / L` with `Q` the charge of the pulse (4618.3 V on the example, reproduced to all digits), so
the DC treatment is right by construction. The Lorenz-gauge `Z` of the first positive bins is lower
by the gauge term (`Re Z(df) = 11.82 ohm` at `df = 763 Hz` against `R_LF = 11.90 ohm` on the
example's 1.31 ms grid), so taking `R_LF` at `k = 0` instead of extrapolating `Z` from `df` shifts
the whole response uniformly by `(R_LF - Re Z(df)) Q / L`: 33.6 V on the example, 2.2e-4 of the
crest (95 V with `Re Z(df) = 11.78 ohm` at `df = 1526 Hz` on a 0.655 ms grid), falling as `1 / L`;
the extrapolation would be the error, not the method. The DC mismatch in the summary,
`|Z(f_1) - R_LF| / R_LF` = 2.55e-3 on the rod, is the gauge term at the first sweep frequency:
`Z(50 Hz) - R_LF = -0.0221 - 0.0209j ohm` against `c(50 Hz) = -0.0224 (1 + j) ohm`.

The uniform first-order term of the Lorenz-gauge potential (`docs/fullwave.md`),
`c(f) = -j k (1 + Gamma) / (4 pi sigma_c)`, is `-K (j omega)^(1/2)` with `K = sqrt(mu0 rho) / (2 pi)`
(1.78e-3 ohm s^(1/2) for 100 ohm m) in the conductive range: a half-derivative operator. Its impulse
response decays as `t^(-3/2)`, so the GPR keeps an algebraic tail `K Q t^(-3/2) / (2 sqrt pi)` after
the current has gone (15 V at 0.655 ms for the example's 0.51 C, 1e-4 of the crest; 16 V at
0.635 ms, the instant the causality test reads 20 us after its onset; 44 V with its periodic
images), and the periodic images of that tail set a floor of 3e-4 of the crest before the onset of
a delayed current on a 0.655 ms grid, 4e-5 on a 2.6 ms grid, 1.2e-5 on a 10.5 ms grid (measured;
2.2e-5 at 0.655 ms once the term is taken off the interpolated `Z`, relative to the Lorenz-gauge
crest). The GPR's value at the end of the grid relative to its crest is reported beside the
current's tail ratio (`gpr.end_ratio`, 1.6e-4 on the example).

The same term sets part of the crest itself. Taking `c(f)` off the interpolated `Z` over the whole
band gives a GPR crest of 174.3 kV instead of 149.7 kV on the example and `Z_imp` 17.46 ohm instead
of 14.99 ohm (ratio 0.858), because the half-derivative of the microsecond front is large and
negative (the term's own response reaches -24.9 kV at 1.1 us). This is a convention sensitivity of
16 %, not a second result: `c` is a uniform shift of the node potentials only while `|k| D <= 0.3`
(about 2.8 kHz on this rod, D = 20 m), which is where `docs/fullwave.md` defines the static reference
and nulls it above, while the transient crest is set by 0.1 to 10 MHz, where `|k| D` is 1.8 to 19 and
`c(10 MHz) = -11.4 - 6.1j ohm` no longer follows the conductive-range form `-K sqrt(j omega) =
-10 - 10j ohm`. The value with the term taken off is therefore neither the static reference of
`docs/fullwave.md` nor what a quasi-static solve would report. The Lorenz-gauge value is what this
tool reports, following the definition of the harmonic impedance in Grcev and Dawalibi 1990; on
this rod and current the Lorenz-gauge crest is 14 % below the value with the term taken off (which
is 16 % above it), and the choice of convention is the user's.

The probe potentials carry the same uniform term: the probe transfer per ampere is a Lorenz-gauge
potential relative to remote earth like the GPR (at 50 Hz the 1 m probe transfer is
`4.6065 - 0.0220j V/A` against the quasi-static `4.6288 V/A`, the difference being `c(50 Hz)`). A
probe potential's crest and the time of its crest therefore depend on the convention: on the
example the 1 m probe crests at 39.0 kV at 4.37 us, 2.6 us after the current crest, because the
term is negative on the front (36.1 kV at the current crest against 46.2 kV for the quasi-static
part `4.63 V/A x i`, the term contributing -11.9 kV there) and turns positive on the tail; with the
term taken off it crests at 58.4 kV at 1.19 us (3 m: 23.7 kV at 5.75 us against 37.1 kV at 1.20 us).
The probe potential crest and its time are reported for completeness only and are not to be used
on their own. Touch and step are differences in which the term cancels (touch 117.41 kV at 1 m with
or without the term, the difference 6e-11 V) and are the engineering quantities; the CLI table and
the report's probe table list them first and state the convention, and the summary notes carry
it.

## Ringing of the double exponential (acceptance (b2))

For a series R-L transfer (R = 10 ohm, L = 10 uH, written on the FFT grid) and the double
exponential with alpha = 1.4e4 1/s, beta = 6e6 1/s and I0 = 10 kA, the exact response
`R i + L di/dt` steps by `L I0 (beta - alpha)` = 598.6 kV at t = 0, which is also its crest. The
band-limited reconstruction reproduces the step with Gibbs ringing of about 0.25 / n of the crest
at sample n: 50.8 % at sample 0 (the band-limited step takes half the jump there), 19.5 % at
sample 1, 2.5 % at 10, 0.83 % at 30, 0.42 % at 60, 0.25 % at 100 and 0.025 % at 1000 (dt = 10 ns).
It falls below 1 % of the crest from sample 25 on (1.04 % at sample 24, 0.9995 % at 25: the 1 %
point of the `0.25 / n` law itself); and since the onset kink is also the wrap point of the periodic
grid, the same ringing sits at the end of the window (19.1 % at the last sample, 1.04 % at the 24th
and 0.998 % at the 25th sample before the end, so below 1 % from 25 samples before the end
backwards). The test asserts below 1 % from sample 30 to 30 samples before the end (0.83 % there, a
17 % margin) and the crossing at sample 25 within 5 % of 1 %. This is the documented reason to
prefer a smooth waveform: the Heidler function with n = 10 responds without any of it (1e-10 of
the crest with the exact transfer).

## Spectrum convention (acceptance (e))

`dt rfft` of the sampled double exponential agrees with its analytic transform within 1e-3 up to
`f_nyq / 40` (6.5e-4; 1.05e-3 at `f_nyq / 30`, 4.5e-4 at `f_nyq / 50`), and the DC bin equals the
charge `I0 (1 / alpha - 1 / beta)` to 7e-7. At `f_nyq / 10` the deviation is 8.4e-3 whatever the time
step: it is the Euler-Maclaurin alias term of the kink at t = 0, `dt^2 i'(0+) / 12` against
`|I(f)| = I0 (beta - alpha) / omega^2` there, `(pi / 10)^2 / 12 = 8.2e-3` relative (Poisson summation
of the `1 / omega^2` tail). The plain DFT of a kinked waveform cannot reach 1e-3 up to
`f_nyq / 10`, and the response is not affected (the inverse transform uses the same
discrete spectrum, acceptance (a)).

## Outputs

`TransientSolution`: the current `i(t)` and its spectrum, the interpolated feed impedance on the
FFT grid, the GPR `v(t)` at the injection node, the crest `|v_n(t)|` of every node (computed in
chunks of nodes sized by `NODE_CHUNK_BYTES` = 40 MB: 9 nodes per chunk at N_fft = 131072, 19 at
65536; the traced peak of the per-node response is about 1.25 times that budget because the PCHIP
evaluations of `ln|H|` and of the phase and the complex product are extra temporaries, 50 MB for
441 nodes at N_fft = 65536 and 48 MB at 131072, measured with tracemalloc on synthetic transfer
functions, 2.4 and 5.5 ms per node), the full node histories only when `store_node_potentials` is
true, the probe potentials (Lorenz-gauge potentials whose crest and time are convention-bound, see
above), `touch = v_feed(t) - phi_p(t)` and `step = phi_p(t) - phi_q(t)` for a probe with a
`step_to_m` partner (NaN without one), which are the engineering quantities, the transient
impedance `z(t)`, `Z_imp`, `A`, the crests and times and lag, the timing marks, the checks' ratios
and warnings, the DC transfer of every probe and the timing of the sweep, the DC solve and the
response.

## Case file, CLI and results

```toml
[analysis]
mode = "transient"            # shares every em_fields requirement (uniform soil, eps_r, sweep_hz, grounding conductors, one injection, no terminations)
max_segment_m = 0.5
segments_per_wavelength = 10

[frequency]
sweep_hz = [ ... ]            # the frequencies of the harmonic solve, f_1 <= df and f_M >= f_need

[energization]
mode = "fault"
[[energization.injections]]
conductor = "rod"
at = "start"
magnitude_a = 1.0             # per ampere: the waveform carries the current (refused otherwise)

[transient]
time_step_s = 1.0e-8          # required
window_s = 8.0e-4             # required
tail_cutoff = 1.0e-3          # numerical control, documented default
spectrum_cutoff = 1.0e-3      # numerical control, documented default
store_node_potentials = false # output control, default false (the crest per node is always stored)

[transient.source]            # kinds double_exponential | heidler | sampled
kind = "heidler"
i0_a = 10000.0
tau1_s = 1.0e-6
tau2_s = 5.0e-5
n = 10
delay_s = 0.0                 # optional, default 0 (parametric waveforms)

[[transient.probes]]          # optional, at grade (z = 0), unique names
name = "touch_1m"
point_m = [1.0, 0.0, 0.0]
step_to_m = [2.0, 0.0, 0.0]   # optional partner for the step voltage
```

Schema refusals (messages name the fix): `[transient]` in another mode; mode transient without
`[transient]`; any `[[observation]]` in transient mode (a surface grid or a profile along a
conductor has no effect there; use `[[transient.probes]]`); `[criteria]` in transient mode (the
IEEE 80 limits are power-frequency criteria); a probe or partner not at grade; duplicate probe
names; an injection other than 1 A at 0 degrees; waveform parameters by kind (double exponential
needs `beta_per_s > alpha_per_s > 0`, Heidler an integer `n >= 2` with `tau1_s` and `tau2_s`,
sampled needs `file`; fields of another kind are refused, each named once; `delay_s` is for the
parametric waveforms); `window_s` not above `time_step_s`; cutoffs outside (0, 1). The em_fields
requirements name the mode in force, and `soil.eps_r`, `frequency.sweep_hz` and
`analysis.segments_per_wavelength` are refused outside the two full-wave modes. The loader builds
`extras["transient"]` (grid controls, the source spec with the CSV samples loaded, the probes); a
sampled sidecar with a wrong header, non-increasing times or a missing file is refused with the
file named, through `emitool run` as a `refused:` line with exit 1 (as `emitool validate` reports
it), not as a traceback.

`emitool run` prints the waveform line, the grid and checks line (with `f_need_product / f_M` and
the propagation turns), `R_LF`, `Z_imp`, `A`, the GPR and current crests and times, the probe crest
table (touch and step first, the Lorenz-gauge potential crest last, the convention stated above
the table), the warnings and the harmonic sweep table; `emitool sweep` reports
`impulse_impedance_ohm`, `impulse_coefficient`, `gpr_crest_v`, `r_lf_ohm` and `touch_crest_max_v`
when probes exist (`transient.source.i0_a 5000,10000` shows `Z_imp` independent of the amplitude
and the crest doubling). The summary (`result.json`, kind `transient`) carries `waveform`, `grid`,
`checks`, `warnings`, `r_lf_ohm`, `impulse_impedance_ohm`, `impulse_coefficient`, the sweep's `|Z|`
maximum, `current` (crest, polarity, time, 10 % and 90 % times, front, half-value time, charge, end
ratio), `gpr` (crest, time, lag, minimum, end ratio), `transient_impedance` (range, value at the
current crest), the node crest range, `probes` (one row each: point, partner, distance, potential,
touch and step crests with their times, the DC transfer), `touch_crest_max_v`, `step_crest_max_v`,
timing, notes and the em_fields sweep summary under `harmonic`. The dataset is the em_fields
dataset plus the coordinates `time` and `fft_frequency` and the variables
`transient_current_a(time)`, `transient_gpr_v(time)`, `transient_impedance_ohm(time)`,
`node_crest_v(node)`, `transient_node_potential_v(time, node)` on request, `probe_potential_v`,
`probe_touch_v`, `probe_step_v` as `(time, probe)` with the probe names and coordinates,
`current_spectrum_a_s` and its angle, `impedance_interpolated_magnitude_ohm` and `_angle_deg` on
`fft_frequency`, and the headline numbers as attributes. The report shows the headline table
(`R_LF`, impulse impedance, impulse coefficient, crests and times, lag, the sweep's `|Z|` maximum,
touch and step crest maxima, node crest range), the waveform table, the grid and checks table with
the warnings under it, the probe table (touch and step first, the convention in its note), the
harmonic sweep tables of the em_fields section, and the figures: `i(t)` and `v(t)` with the crests
marked, `|Z(f)|` with the sweep points and the interpolated curve beside the normalised current
spectrum with `f_need` and `f_M`, `z(t)` with `Z_imp` and `R_LF`, the probe touch and step
waveforms, the conductor layout. The time-domain figures have two columns, the window to the 1 %
current instant and a front panel of five current crest times (8.8 us on the example), where the
crests, the lead of the GPR and the early excursion of `z(t)` are readable; the layout figure
draws the elevation (x, z) when the conductors have no plan extent (the example's vertical rod
projects to a point in plan).

## Acceptance (tests/unit/test_transient.py, tests/needs_confirmation/test_transient_literature.py)

Closed forms written independently in the test file: Heidler and double exponential with their
derivatives and the double exponential spectrum; the gauge term of the Lorenz-gauge potential.

- Time grid: N_fft the smallest power of two covering the window (65536 for 10 ns and 400 us,
  131072 one sample more), `f_k`, `df`, `f_nyq` as defined.
- (e) Spectrum convention: as stated above; asserted 1e-3 up to `f_nyq / 40`, 5e-4 up to
  `f_nyq / 50`, the alias term within 10 % of `(pi / 10)^2 / 12` at two time steps, the delay as a
  phase factor.
- (a) Resistive ground: `v = R i` to 1e-9 of the crest for the three waveform kinds with `H = R` on
  the FFT grid and with `R` at 20 log-spaced sweep points plus `R` at DC through
  `interpolate_transfer`; the sampled current (a CSV written from Heidler samples and read through
  the loader) exact at its sample instants, 1.3 % of I0 between them (pinned as the present state).
- (b1) R-L with the Heidler current: 9.8e-11 of the crest with the exact transfer (asserted 1e-6);
  5.1e-5 with the transfer sampled at 6 points per decade and interpolated (asserted 1e-4, the
  interpolated transfer within 8.6e-4 of `R + j omega L`, asserted 2e-3). The measured bands are
  also pinned within 30 % as the present state of the PCHIP interpolation, labelled so beside the
  acceptance bounds, to be lowered when a Kramers-Kronig-consistent interpolation replaces it (the
  same holds for the leaks of (g)); the lower bounds are never the acceptance.
- (b2) R-L with the double exponential: the ringing numbers above; asserted below 1e-2 from sample
  30 to 30 samples before the end with the 1 % crossing pinned at sample 25 (within 5 %), the
  `1 / n` decay within 10 % and the `0.25 / n` law within 20 %.
- (c) Checks: window too short (the message's time within 1 % of the closed-form crossing),
  time step too coarse (the Nyquist ratio in the message), sweep starting above `df` (df in the
  message), sweep ending below `f_need` (f_need in the message, computed independently), a phase
  step of 105 degrees refused with the two frequencies named while a wrap of the principal value
  is not.
- (d) Interpolation band on the rod: 0.77 % and 0.79 degree at the midpoints (asserted 2 % and
  2 degrees); the sweep points reproduced exactly, the DC bin at the DC value, held above `f_M`,
  refused below `f_1`, the `(M, n)` form column by column.
- (f) Linearity: doubling I0 doubles `v` at every sample (1e-12).
- (g) Causality and wrap-around: the numbers above; asserted below 5e-3 within 10 dt of the onset
  and below 1.5e-3 at 2 us with the 17-point sweep (pinned at 2.9e-3 and 8.8e-4 within 30 %), the
  floor below 6e-4 at 16 points per decade (pinned at 3.0e-4) and below 5e-5 with the gauge term
  taken off (2.2e-5 measured), the gauge term's response at the end of the grid between 1.5 and 4
  times the closed-form tail, the end of the grid below the tail cutoff, the crest ratio of the two
  conventions between 0.80 and 0.92.
- (h) Waveform closed forms: the double exponential's crest time within one dt of
  `ln(beta / alpha) / (beta - alpha)` and its half-value time within one dt of the root of the
  closed form; the Heidler crest 0.15 % below I0 (asserted within 2 %); the marks monotone; a delay
  shifts every mark; the spec builder and the parameter refusals.
- (i) Probes and identities: touch and step as differences at every sample (1e-12); the probe
  transfer at DC equals the quasi-static `surface_potential` per ampere (1e-12); on the tail, where
  the current varies slowly (20 to 200 us, `i` from 70 % to 1.9 % of its crest), touch and step
  follow the quasi-static transfers `(R_LF - phi_dc) i(t)` and `(phi_dc,p - phi_dc,q) i(t)` within
  1 % (0.990 to 0.993 at 1 m, 0.990 to 0.994 at 3 m, 0.993 to 0.995 for the step over 1 to 2 m;
  asserted 2 %) while the GPR departs from `R_LF i(t)` by up to 7.5 % there (the Lorenz-gauge term
  and its DC-bin consequence, which cancel in the differences), an independent check of the probe
  transfer chain; the touch crest 1 m from the rod below the GPR crest; the feed node's crest
  equals the GPR crest; `z(t)` NaN below the 1 % floor; `R_LF < Z_imp < max |Z_k|`; every check
  ratio in the summary.
- (j) End to end through the CLI on `examples/rod_lightning_demo.toml`: kind `transient`, `R_LF`
  within 1 % of Dwight's `rho / (2 pi l) (ln(4 l / a) - 1)` (11.904 against 11.98 ohm, 0.6 %),
  `R_LF <= Z_imp <= max |Z_k|`, `A > 1`, the dataset dimensions and variables, the example's probes
  in the table, every check ratio in the summary (`f_need_product` above `f_need` and below half
  of `f_M`, the propagation turns below the measured phase steps, the node-step warning present and
  no `f_need` warning), the report naming the impulse impedance and the Lorenz-gauge convention of
  the probe potentials with touch and step listed first, the sweep command's metrics with `Z_imp`
  independent of I0.
- (k) Schema and loader refusals of the section above, each matched on its message (an
  `[[observation]]` along a conductor as well as a surface grid; the kind refusal naming a shared
  field once); the sidecar refusals through `emitool run` as a `refused:` line with exit 1.
- Placeholders (`tests/needs_confirmation/test_transient_literature.py`, xfail until the values
  are transcribed from the papers): the transient GPR crest of a vertical rod for the
  double-exponential current of Grcev and Dawalibi 1990, an impulse coefficient of Grcev 2009, the
  transient GPR crest of the 60 m grid of Grcev 1996.

## Example and performance

`examples/rod_lightning_demo.toml`: the 10 m rod of the harmonic example, an illustrative Heidler
current (10 kA, tau1 = 1 us, tau2 = 50 us, n = 10; crest 9985 A at 1.76 us, 10 to 90 % front
0.43 us, half value 36.6 us, charge 0.51 C), dt = 10 ns, window 800 us (N_fft = 131072, L = 1.31 ms,
df = 763 Hz, f_nyq = 50 MHz), the 23-point sweep, probes 1 m and 3 m from the rod with step
partners 1 m further out. Checks: tail 4.3e-12, Nyquist 4.4e-16 (the rfft roundoff floor; the
spectrum is 4.7e-11 of its maximum at the 10 MHz top of the sweep), `f_1 / df` = 0.066,
`f_need` = 1.30 MHz (`f_need / f_M` = 0.13, `f_need_product / f_M` = 0.18), phase steps 8.0 degrees
at the feed, 51 degrees at the probes, 109 degrees at the nodes (information, with the warning),
propagation turns 42 degrees for the 4 m partner and 105 degrees for the rod bottom, DC mismatch
2.6e-3. Results: `R_LF` 11.904 ohm, GPR crest 149.66 kV at 1.14 us (the GPR leads the current crest
by 0.62 us), `Z_imp` 14.99 ohm, `A` = 1.259, the sweep's `|Z|` maximum 58.4 ohm at 10 MHz, `z(t)`
between 11.0 and 34.1 ohm and 11.12 ohm at the current crest, node crests 109.9 to 149.7 kV, touch
117.4 kV at 1 m and 138.1 kV at 3 m (1.1 us), step 14.2 kV over 1 to 2 m and 4.5 kV over 3 to 4 m
(the engineering quantities), the Lorenz-gauge probe potentials 39.0 kV at 1 m (4.37 us) and
23.7 kV at 3 m (5.75 us), convention-bound values listed for completeness (58.4 and 37.1 kV at
1.2 us with the uniform term taken off), the GPR 1.6e-4 of its crest at the end of the grid.

Wall time on a 16-thread machine with one BLAS thread: the sweep 0.03 s, the DC solve 0.17 s,
the response (interpolation, FFTs, node chunks, probes) 0.17 s, 0.38 s in the engine; `emitool run
--json` 4.4 s end to end (interpreter start-up and imports about 3.5 s, the 12.9 MB dataset), 7.1 s
with `--report` (the figures), the two-value `emitool sweep` 4.6 s. The grid example of
`docs/fullwave.md` (385 nodes) would add its 40 s sweep and about 2.1 s for the node crests at
N_fft = 131072 (5.5 ms per node, measured on synthetic transfer functions; 2.4 ms per node at
65536).
