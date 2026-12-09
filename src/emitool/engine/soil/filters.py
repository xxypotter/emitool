"""Digital linear filters for Hankel transforms (design 4.1(b)).

The filter tables are LOADED from ``data/hankel_filters.json``. That file is generated from the
open-source ``libdlf`` package (https://github.com/emsig/libdlf; code BSD-3-Clause, filter values
CC BY 4.0, copyright of their authors as stated in libdlf: Guptasarma & Singh 1997, Anderson 1982,
Key 2012; see THIRD_PARTY_NOTICES.md). No coefficient is typed in from memory. Regenerate with::

    uv run python -m emitool.engine.soil.filters --export

Convention (verified against Lipschitz closed forms in ``tests/unit/test_soil_unit.py``)::

    ∫₀^∞ K(λ) J_ν(λ r) dλ  ≈  (1/r) Σ_j W_j K(b_j / r)

with log-spaced abscissae ``b_j`` (the ``base``) and weights ``W_j``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np

DATA_RESOURCE = "hankel_filters.json"
DEFAULT_J0 = "gupt_120_1997"
DEFAULT_J1 = "gupt_140_1997"
FAST_J0 = "gupt_61_1997"
FAST_J1 = "gupt_47_1997"

#: Filters exported from libdlf: name -> Bessel orders available.
EXPORTED = {
    "gupt_61_1997": ("j0",),
    "gupt_120_1997": ("j0",),
    "gupt_47_1997": ("j1",),
    "gupt_140_1997": ("j1",),
    "anderson_801_1982": ("j0", "j1"),
    "key_201_2012": ("j0", "j1"),
    # wer_201_2018 is deliberately not exported: tuned for EM kernels, it misses the Lipschitz
    # pair by ~2 % at small r, which is unacceptable for the DC resistivity transform.
}

Kernel = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True, eq=False)
class HankelFilter:
    name: str
    base: np.ndarray
    weights: dict[str, np.ndarray]
    reference: str = ""

    @property
    def n(self) -> int:
        return int(self.base.size)

    @property
    def orders(self) -> tuple[int, ...]:
        return tuple(int(k[1]) for k in self.weights)

    def transform(self, kernel: Kernel, r, order: int) -> np.ndarray:
        """Evaluate ∫₀^∞ K(λ) J_order(λ r) dλ for every r.

        ``kernel`` receives the (len(r), n) matrix of abscissae λ_j = b_j / r_i and must return
        an array of the same shape.
        """
        key = f"j{order}"
        if key not in self.weights:
            raise ValueError(f"filter {self.name} has no J{order} weights")
        r = np.atleast_1d(np.asarray(r, dtype=float))
        if np.any(r <= 0.0):
            raise ValueError("Hankel transform radii must be > 0")
        lam = self.base[None, :] / r[:, None]
        return (kernel(lam) @ self.weights[key]) / r


@dataclass(frozen=True)
class FilterPair:
    """The J0 and J1 filters a forward model uses together."""

    j0: HankelFilter
    j1: HankelFilter

    @classmethod
    def load(cls, j0: str = DEFAULT_J0, j1: str = DEFAULT_J1) -> FilterPair:
        f0, f1 = load_filter(j0), load_filter(j1)
        if "j0" not in f0.weights:
            raise ValueError(f"{j0} has no J0 weights")
        if "j1" not in f1.weights:
            raise ValueError(f"{j1} has no J1 weights")
        return cls(f0, f1)

    @classmethod
    def default(cls) -> FilterPair:
        return cls.load(DEFAULT_J0, DEFAULT_J1)

    @classmethod
    def fast(cls) -> FilterPair:
        return cls.load(FAST_J0, FAST_J1)

    def hankel0(self, kernel: Kernel, r) -> np.ndarray:
        return self.j0.transform(kernel, r, 0)

    def hankel1(self, kernel: Kernel, r) -> np.ndarray:
        return self.j1.transform(kernel, r, 1)


def _data_path() -> Path:
    return Path(str(files("emitool.engine.soil").joinpath("data").joinpath(DATA_RESOURCE)))


@lru_cache(maxsize=1)
def _table() -> dict:
    p = _data_path()
    if not p.exists():
        raise FileNotFoundError(
            f"{p} is missing. Generate it with 'python -m emitool.engine.soil.filters --export' "
            "(requires the dev extra: libdlf)."
        )
    return json.loads(p.read_text(encoding="utf-8"))


def available() -> list[str]:
    return sorted(_table()["filters"].keys())


def table_provenance() -> dict:
    t = _table()
    return {k: v for k, v in t.items() if k != "filters"} | {
        "filters": {
            name: {k: v for k, v in entry.items() if k not in ("base", "j0", "j1")}
            for name, entry in t["filters"].items()
        }
    }


@cache
def load_filter(name: str) -> HankelFilter:
    entry = _table()["filters"].get(name)
    if entry is None:
        raise KeyError(f"unknown Hankel filter {name!r}; available: {available()}")
    base = np.asarray(entry["base"], dtype=float)
    weights = {k: np.asarray(entry[k], dtype=float) for k in ("j0", "j1") if k in entry}
    for w in weights.values():
        w.setflags(write=False)
    base.setflags(write=False)
    return HankelFilter(name=name, base=base, weights=weights, reference=entry.get("reference", ""))


# --------------------------------------------------------------------------------------
# Export from libdlf (dev-time only)
# --------------------------------------------------------------------------------------
def export_from_libdlf(out_path: str | Path | None = None) -> Path:
    """Write ``hankel_filters.json`` from the installed ``libdlf`` tables, with provenance."""
    import hashlib
    from datetime import date
    from importlib.metadata import version as pkg_version

    from libdlf import hankel as lh

    lib_dir = Path(lh._LIBPATH) / "lib" / "Hankel"
    filters: dict[str, dict] = {}
    for name, orders in EXPORTED.items():
        fn = getattr(lh, name)
        arrs = np.asarray(fn())
        base = arrs[0]
        values = list(getattr(fn, "values", orders))
        entry: dict = {
            "orders": values,
            "n": int(base.size),
            "reference": _reference_from_doc(fn.__doc__ or ""),
            "base": [float(x) for x in base],
        }
        for k, order in enumerate(values, start=1):
            entry[order] = [float(x) for x in arrs[k]]
        matches = sorted(lib_dir.glob(f"hankel_{name}_*.npz"))
        if matches:
            entry["source_file"] = matches[0].name
            entry["source_sha256"] = hashlib.sha256(matches[0].read_bytes()).hexdigest()
        filters[name] = entry

    table = {
        "generated_by": "emitool.engine.soil.filters.export_from_libdlf",
        "generated_on": date.today().isoformat(),
        "source_package": {
            "name": "libdlf",
            "version": pkg_version("libdlf"),
            "url": "https://github.com/emsig/libdlf",
            "code_license": "BSD-3-Clause",
            "values_license": (
                "CC BY 4.0, copyright of the filter authors as stated in libdlf "
                "(see each 'reference' and THIRD_PARTY_NOTICES.md)"
            ),
        },
        "convention": "int_0^inf K(lambda) J_nu(lambda r) dlambda ~= (1/r) * sum_j W_j * K(b_j / r)",
        "filters": filters,
    }
    out = Path(out_path) if out_path is not None else _data_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=0) + "\n", encoding="utf-8")
    _table.cache_clear()
    load_filter.cache_clear()
    return out


def _reference_from_doc(doc: str) -> str:
    lines = [ln.strip()[1:].strip() for ln in doc.splitlines() if ln.strip().startswith(">")]
    return " ".join(lines)


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="Export Hankel filter tables from libdlf")
    ap.add_argument("--export", action="store_true", help="write data/hankel_filters.json")
    ap.add_argument("--out", default=None)
    ns = ap.parse_args()
    if ns.export:
        print(export_from_libdlf(ns.out))
    else:
        print(json.dumps(table_provenance(), indent=2))
