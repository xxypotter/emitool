"""EMI Tool: AC interference and grounding suite, an independent implementation of published methods.

Layered architecture (design Section 2; Layer 1 is ``engine/``, Layer 2 ``io/`` and ``cli/``,
Layer 3 ``results/``):

* ``engine/``  pure numerical library: numpy in, numpy out, no I/O, deterministic.
* ``io/``      case-file schema, TOML loader, F05 interoperability (user-supplied grammar).
* ``results/`` xarray result store with provenance, plots, reports.
* ``cli/``     Typer command-line shell (agent-operable).

Everything is implemented from public literature and consensus standards. No proprietary binary,
database or output file of another program is ever read, written or reverse-engineered.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

try:
    __version__ = _dist_version("emitool")
except PackageNotFoundError:  # pragma: no cover - source checkout without install
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
