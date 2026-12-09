"""Soil sounding inversion (design 4.1(c)).

Blocky few-layer inversion minimises the log-residual objective over a log-parameterised model
(positivity by construction, uniform weighting across decades)::

    minimise sum_i ( (ln rho_a,obs,i - ln rho_a,calc,i(m)) / sigma_i )^2
    m = [ln rho_1 .. ln rho_N, ln h_1 .. ln h_{N-1}]

with ``scipy.optimize.least_squares`` (bounded trust-region ``trf`` by default, or ``lm``),
deterministic multistart from a curve-derived seed, and reporting of what the data actually
resolve: Dar Zarrouk parameters, Jacobian-based uncertainties and correlations, a damped
resolution matrix, AIC/BIC for layer-count selection. A smooth Occam-style many-layer inversion
(Constable, Parker and Constable 1987) is provided for the overparameterised mode.

Non-uniqueness (equivalence, suppression) is intrinsic to the problem; the result objects carry
the diagnostics rather than over-claiming individual layer values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import least_squares

from emitool.engine.models import SoilModel, Sounding
from emitool.engine.soil.filters import FilterPair
from emitool.engine.soil.forward import apparent_resistivity

Method = Literal["trf", "lm"]
Residual = Literal["log", "linear"]


# --------------------------------------------------------------------------------------
# Parameterisation helpers
# --------------------------------------------------------------------------------------
def pack(model: SoilModel) -> np.ndarray:
    return np.concatenate([np.log(model.rho), np.log(model.thickness)])


def unpack(x: np.ndarray, n_layers: int) -> SoilModel:
    x = np.asarray(x, dtype=float)
    return SoilModel(tuple(np.exp(x[:n_layers])), tuple(np.exp(x[n_layers:])))


def parameter_names(n_layers: int) -> tuple[str, ...]:
    return tuple(f"ln_rho{i + 1}" for i in range(n_layers)) + tuple(f"ln_h{i + 1}" for i in range(n_layers - 1))


def classify_curve(model: SoilModel) -> str:
    """Geoelectric curve type from the layer sequence: H, K, A, Q (and concatenations)."""
    rho = model.rho
    if model.n_layers == 1:
        return "uniform"
    if model.n_layers == 2:
        return "ascending" if rho[1] > rho[0] else "descending"
    letters = []
    for i in range(model.n_layers - 2):
        a, b, c = rho[i], rho[i + 1], rho[i + 2]
        if b < a and b < c:
            letters.append("H")
        elif b > a and b > c:
            letters.append("K")
        elif a < b < c:
            letters.append("A")
        else:
            letters.append("Q")
    return "".join(letters)


def seed_model(sounding: Sounding, n_layers: int) -> SoilModel:
    """Curve-derived starting model: end resistivities from the curve ends, interfaces log-spaced
    across the sounded depth range, intermediate resistivities read off the curve."""
    x = np.asarray(sounding.abscissa_m, float)
    y = np.asarray(sounding.rho_a_ohm_m, float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    lx, ly = np.log(x), np.log(y)
    if n_layers == 1:
        return SoilModel.uniform(float(np.exp(ly.mean())))
    depth_factor = 0.5 if sounding.array == "wenner" else 0.4  # nominal depth of investigation
    if n_layers == 2:
        # interface where the curve has covered half its log-range between the two ends
        mid = 0.5 * (ly[0] + ly[-1])
        j = int(np.argmin(np.abs(ly - mid)))
        j = min(max(j, 1), x.size - 2)
        depths = np.array([depth_factor * x[j]])
    else:
        depths = np.exp(np.linspace(np.log(depth_factor * x[0] * 1.5), np.log(depth_factor * x[-1] / 1.5), n_layers - 1))
    bounds_z = np.concatenate([[depth_factor * x[0] / 2.0], depths])
    rho = np.empty(n_layers)
    rho[0] = y[0]
    rho[-1] = y[-1]
    for i in range(1, n_layers - 1):
        z_mid = np.sqrt(bounds_z[i] * bounds_z[i + 1])
        rho[i] = np.exp(np.interp(np.log(z_mid / depth_factor), lx, ly))
    thickness = np.diff(np.concatenate([[0.0], depths]))
    return SoilModel(tuple(rho), tuple(thickness))


# --------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class InversionResult:
    model: SoilModel
    sounding: Sounding
    rho_a_calc: np.ndarray
    method: str
    residual: str
    converged: bool
    message: str
    n_fev: int
    n_starts: int
    cost: float
    rms_log: float
    rms_rel_pct: float
    rmse_ohm_m: float
    chi2: float
    dof: int
    aic: float
    bic: float
    parameter_names: tuple[str, ...]
    params_log: np.ndarray
    jacobian: np.ndarray
    covariance_log: np.ndarray
    std_log: np.ndarray
    correlation: np.ndarray
    resolution: np.ndarray
    rho_ci95_factor: np.ndarray
    thickness_ci95_factor: np.ndarray
    dar_zarrouk_ci95_factor: dict[str, np.ndarray]
    curve_type: str
    start_models: tuple[SoilModel, ...]

    @property
    def n_params(self) -> int:
        return int(self.params_log.size)

    @property
    def reduced_chi2(self) -> float:
        return self.chi2 / self.dof if self.dof > 0 else float("nan")


@dataclass(frozen=True, eq=False)
class OccamResult:
    model: SoilModel
    sounding: Sounding
    rho_a_calc: np.ndarray
    method: str
    residual: str
    converged: bool
    message: str
    iterations: int
    mu: float
    roughness: float
    chi2: float
    chi2_target: float
    dof: int
    rms_log: float
    rms_rel_pct: float
    rmse_ohm_m: float
    curve_type: str = "smooth"


# --------------------------------------------------------------------------------------
# Objective
# --------------------------------------------------------------------------------------
def _sigma(sounding: Sounding, data_error: float) -> np.ndarray:
    if sounding.rel_error is not None:
        return np.asarray(sounding.rel_error, float)
    return np.full(sounding.n, float(data_error))


def _make_residual(sounding: Sounding, n_layers: int, residual: Residual, sigma: np.ndarray, filters: FilterPair):
    obs = sounding.rho_a_ohm_m
    log_obs = np.log(obs)
    lin_scale = sigma * np.sqrt(np.mean(obs * obs))  # constant absolute scale per point

    def fun(x: np.ndarray) -> np.ndarray:
        model = unpack(x, n_layers)
        calc = apparent_resistivity(model, sounding, filters)
        if residual == "log":
            return (log_obs - np.log(calc)) / sigma
        return (obs - calc) / lin_scale

    return fun


def _fit_stats(sounding: Sounding, calc: np.ndarray, sigma: np.ndarray, residual: Residual, n_params: int):
    obs = sounding.rho_a_ohm_m
    log_res = np.log(obs) - np.log(calc)
    rms_log = float(np.sqrt(np.mean(log_res**2)))
    rms_rel_pct = float(100.0 * np.sqrt(np.mean((calc / obs - 1.0) ** 2)))
    rmse = float(np.sqrt(np.mean((obs - calc) ** 2)))
    if residual == "log":
        chi2 = float(np.sum((log_res / sigma) ** 2))
    else:
        lin_scale = sigma * np.sqrt(np.mean(obs * obs))
        chi2 = float(np.sum(((obs - calc) / lin_scale) ** 2))
    n = obs.size
    dof = max(n - n_params, 0)
    aic = chi2 + 2.0 * n_params
    bic = chi2 + n_params * np.log(n)
    return rms_log, rms_rel_pct, rmse, chi2, dof, aic, bic


#: 95 % confidence factors are capped here; anything larger means "not resolved by the data".
CI_FACTOR_CAP = 1.0e6


def _ci_factor(std_log) -> np.ndarray:
    """exp(1.96 sigma) with sigma in ln-space, capped at CI_FACTOR_CAP (unresolved parameters)."""
    s = np.minimum(np.asarray(std_log, dtype=float), np.log(CI_FACTOR_CAP) / 1.96)
    return np.exp(1.96 * s)


def _uncertainties(jac: np.ndarray, n_layers: int, rcond: float = 1e-10):
    """Covariance in ln-parameter space from the weighted Jacobian (pseudo-inverse of JᵀJ)."""
    u, s, vt = np.linalg.svd(jac, full_matrices=False)
    s_max = s.max() if s.size else 0.0
    inv_s2 = np.where(s > rcond * s_max, 1.0 / np.maximum(s, 1e-300) ** 2, np.inf)
    cov = (vt.T * inv_s2) @ vt
    std = np.sqrt(np.clip(np.diag(cov), 0.0, np.inf))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / np.outer(std, std)
    corr = np.where(np.isfinite(corr), corr, 0.0)
    np.fill_diagonal(corr, 1.0)
    # damped resolution matrix R = (JᵀJ + mu I)^-1 JᵀJ with mu = (1 % of the largest singular value)^2
    mu = (1e-2 * s_max) ** 2 if s_max > 0 else 1.0
    jtj = jac.T @ jac
    resolution = np.linalg.solve(jtj + mu * np.eye(jtj.shape[0]), jtj)
    ci = _ci_factor(std)
    rho_ci = ci[:n_layers]
    th_ci = ci[n_layers:]
    # Dar Zarrouk: ln S_i = ln h_i - ln rho_i ; ln Tr_i = ln h_i + ln rho_i
    s_ci, t_ci = [], []
    for i in range(n_layers - 1):
        ir, ih = i, n_layers + i
        var_s = cov[ih, ih] + cov[ir, ir] - 2.0 * cov[ih, ir]
        var_t = cov[ih, ih] + cov[ir, ir] + 2.0 * cov[ih, ir]
        s_ci.append(float(_ci_factor(np.sqrt(max(var_s, 0.0)))))
        t_ci.append(float(_ci_factor(np.sqrt(max(var_t, 0.0)))))
    dz_ci = {"S_ci95_factor": np.asarray(s_ci), "Tr_ci95_factor": np.asarray(t_ci)}
    return cov, std, corr, resolution, rho_ci, th_ci, dz_ci


# --------------------------------------------------------------------------------------
# Blocky inversion
# --------------------------------------------------------------------------------------
def invert_sounding(
    sounding: Sounding,
    n_layers: int,
    method: Method = "trf",
    residual: Residual = "log",
    multistart: int = 8,
    seed: int = 0,
    data_error: float = 0.05,
    rho_bounds: tuple[float, float] = (0.1, 1.0e6),
    thickness_bounds: tuple[float, float] = (0.01, 1.0e4),
    filters: FilterPair | None = None,
    x0: SoilModel | None = None,
    perturb_sigma: float = 0.6,
    max_nfev: int = 3000,
) -> InversionResult:
    """Fit an ``n_layers`` blocky model to ``sounding``; deterministic multistart, best fit kept."""
    if n_layers < 1:
        raise ValueError("n_layers must be >= 1")
    if method not in ("trf", "lm"):
        raise ValueError("method must be 'trf' or 'lm'")
    if residual not in ("log", "linear"):
        raise ValueError("residual must be 'log' or 'linear'")
    filters = filters if filters is not None else FilterPair.default()
    sigma = _sigma(sounding, data_error)
    n_params = 2 * n_layers - 1
    if sounding.n < n_params:
        raise ValueError(f"{sounding.n} readings cannot constrain {n_params} parameters")

    lo = np.concatenate([np.full(n_layers, np.log(rho_bounds[0])), np.full(n_layers - 1, np.log(thickness_bounds[0]))])
    hi = np.concatenate([np.full(n_layers, np.log(rho_bounds[1])), np.full(n_layers - 1, np.log(thickness_bounds[1]))])
    margin = 1e-6

    def clip(x: np.ndarray) -> np.ndarray:
        return np.clip(x, lo + margin, hi - margin)

    rng = np.random.default_rng(seed)
    starts = [clip(pack(x0 if x0 is not None else seed_model(sounding, n_layers)))]
    base = starts[0].copy()
    for _ in range(max(multistart - 1, 0)):
        starts.append(clip(base + perturb_sigma * rng.standard_normal(base.size)))

    fun = _make_residual(sounding, n_layers, residual, sigma, filters)
    best = None
    n_fev_total = 0
    for x_start in starts:
        kwargs = dict(jac="3-point", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=max_nfev)
        if method == "trf":
            res = least_squares(fun, x_start, method="trf", bounds=(lo, hi), x_scale=1.0, **kwargs)
        else:
            res = least_squares(fun, x_start, method="lm", **kwargs)
        n_fev_total += int(res.nfev)
        if best is None or res.cost < best.cost:
            best = res
    assert best is not None

    model = unpack(best.x, n_layers)
    calc = apparent_resistivity(model, sounding, filters)
    rms_log, rms_rel_pct, rmse, chi2, dof, aic, bic = _fit_stats(sounding, calc, sigma, residual, n_params)
    # Uncertainties always in the log/relative metric so that CIs are multiplicative factors.
    jac = best.jac if residual == "log" else _numeric_log_jacobian(sounding, model, sigma, filters)
    cov, std, corr, resolution, rho_ci, th_ci, dz_ci = _uncertainties(np.asarray(jac), n_layers)
    return InversionResult(
        model=model,
        sounding=sounding,
        rho_a_calc=calc,
        method=method,
        residual=residual,
        converged=bool(best.status > 0),
        message=str(best.message),
        n_fev=n_fev_total,
        n_starts=len(starts),
        cost=float(best.cost),
        rms_log=rms_log,
        rms_rel_pct=rms_rel_pct,
        rmse_ohm_m=rmse,
        chi2=chi2,
        dof=dof,
        aic=float(aic),
        bic=float(bic),
        parameter_names=parameter_names(n_layers),
        params_log=np.asarray(best.x, float),
        jacobian=np.asarray(jac, float),
        covariance_log=cov,
        std_log=std,
        correlation=corr,
        resolution=resolution,
        rho_ci95_factor=rho_ci,
        thickness_ci95_factor=th_ci,
        dar_zarrouk_ci95_factor=dz_ci,
        curve_type=classify_curve(model),
        start_models=tuple(unpack(x, n_layers) for x in starts),
    )


def _numeric_log_jacobian(sounding: Sounding, model: SoilModel, sigma: np.ndarray, filters: FilterPair, step: float = 1e-6) -> np.ndarray:
    """d[(ln obs - ln calc)/sigma] / d(ln params) by central differences."""
    x = pack(model)
    n_layers = model.n_layers
    cols = []
    for j in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp[j] += step
        xm[j] -= step
        cp = np.log(apparent_resistivity(unpack(xp, n_layers), sounding, filters))
        cm = np.log(apparent_resistivity(unpack(xm, n_layers), sounding, filters))
        cols.append(-(cp - cm) / (2.0 * step) / sigma)
    return np.column_stack(cols)


def select_layer_count(
    sounding: Sounding,
    max_layers: int = 4,
    criterion: Literal["bic", "aic"] = "bic",
    min_layers: int = 1,
    **kwargs,
) -> tuple[InversionResult, list[InversionResult]]:
    """Fit 1..max_layers models and return (best by criterion, all candidates)."""
    candidates: list[InversionResult] = []
    for n in range(min_layers, max_layers + 1):
        if sounding.n < 2 * n - 1:
            break
        candidates.append(invert_sounding(sounding, n_layers=n, **kwargs))
    if not candidates:
        raise ValueError("too few readings for any model")
    key = (lambda r: r.bic) if criterion == "bic" else (lambda r: r.aic)
    best = min(candidates, key=key)
    return best, candidates


# --------------------------------------------------------------------------------------
# Occam smooth inversion (Constable, Parker & Constable 1987)
# --------------------------------------------------------------------------------------
def occam_layering(sounding: Sounding, n_layers: int) -> np.ndarray:
    """Fixed thicknesses: interfaces log-spaced from a quarter of the smallest spacing to the largest."""
    x = np.asarray(sounding.abscissa_m, float)
    depths = np.exp(np.linspace(np.log(0.25 * x.min()), np.log(x.max()), n_layers - 1))
    return np.diff(np.concatenate([[0.0], depths]))


def occam_invert(
    sounding: Sounding,
    n_layers: int = 20,
    data_error: float = 0.05,
    filters: FilterPair | None = None,
    thickness: np.ndarray | None = None,
    chi2_target: float | None = None,
    max_iter: int = 40,
    mu_grid: np.ndarray | None = None,
    tol: float = 1e-3,
) -> OccamResult:
    """Smoothest ln(rho) profile on fixed layers that fits the data to chi2_target (default n)."""
    filters = filters if filters is not None else FilterPair.default()
    sigma = _sigma(sounding, data_error)
    th = occam_layering(sounding, n_layers) if thickness is None else np.asarray(thickness, float)
    n_layers = th.size + 1
    target = float(sounding.n) if chi2_target is None else float(chi2_target)
    d = np.log(sounding.rho_a_ohm_m) / sigma
    rough = np.diff(np.eye(n_layers), axis=0)  # first-difference operator
    rtr = rough.T @ rough
    mu_grid = np.logspace(-6, 6, 61) if mu_grid is None else np.asarray(mu_grid, float)

    def fwd(m: np.ndarray) -> np.ndarray:
        return np.log(apparent_resistivity(SoilModel(tuple(np.exp(m)), tuple(th)), sounding, filters)) / sigma

    def jac(m: np.ndarray, step: float = 1e-6) -> np.ndarray:
        cols = []
        for j in range(m.size):
            mp, mm = m.copy(), m.copy()
            mp[j] += step
            mm[j] -= step
            cols.append((fwd(mp) - fwd(mm)) / (2.0 * step))
        return np.column_stack(cols)

    m = np.full(n_layers, np.mean(np.log(sounding.rho_a_ohm_m)))
    f = fwd(m)
    mu_best = float(mu_grid[-1])
    converged = False
    iterations = 0
    for _ in range(max_iter):
        iterations += 1
        j = jac(m)
        jtj = j.T @ j
        rhs_base = j.T @ (d - f + j @ m)
        trial = []
        for mu in mu_grid:
            try:
                m_new = np.linalg.solve(jtj + mu * rtr, rhs_base)
            except np.linalg.LinAlgError:
                continue
            m_new = np.clip(m_new, np.log(1e-2), np.log(1e7))
            f_new = fwd(m_new)
            trial.append((float(mu), m_new, f_new, float(np.sum((d - f_new) ** 2))))
        if not trial:
            break
        fitting = [t for t in trial if t[3] <= target]
        if fitting:
            mu_best, m_new, f_new, chi2_new = max(fitting, key=lambda t: t[0])  # smoothest that fits
        else:
            mu_best, m_new, f_new, chi2_new = min(trial, key=lambda t: t[3])  # best misfit so far
        change = float(np.max(np.abs(m_new - m)))
        m, f = m_new, f_new
        if fitting and change < tol:
            converged = True
            break
    model = SoilModel(tuple(np.exp(m)), tuple(th))
    calc = apparent_resistivity(model, sounding, filters)
    rms_log, rms_rel_pct, rmse, chi2_f, dof, _, _ = _fit_stats(sounding, calc, sigma, "log", 0)
    return OccamResult(
        model=model,
        sounding=sounding,
        rho_a_calc=calc,
        method="occam",
        residual="log",
        converged=converged,
        message="chi2 target reached" if converged else "stopped before reaching the chi2 target",
        iterations=iterations,
        mu=mu_best,
        roughness=float(np.sum((rough @ m) ** 2)),
        chi2=chi2_f,
        chi2_target=target,
        dof=sounding.n,
        rms_log=rms_log,
        rms_rel_pct=rms_rel_pct,
        rmse_ohm_m=rmse,
    )
