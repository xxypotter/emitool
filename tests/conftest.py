"""pytest configuration: pinned threads, tier markers, opt-in oracle tests, shared fixtures."""

import os

# Pin BLAS/OpenMP threads before numpy is imported anywhere, for last-digit reproducibility.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"
DATA_DIR = Path(__file__).resolve().parent / "data"

_TIER_MARKERS = ("unit", "benchmark", "needs_confirmation", "roundtrip", "oracle")


def pytest_addoption(parser):
    parser.addoption(
        "--run-oracle",
        action="store_true",
        default=False,
        help="run the opt-in oracle tests (comparisons with reference values kept in tests/data/private)",
    )


def pytest_collection_modifyitems(config, items):
    run_oracle = config.getoption("--run-oracle")
    skip_oracle = pytest.mark.skip(reason="oracle tests are opt-in: pass --run-oracle")
    for item in items:
        # Apply the tier marker from the directory the test lives in.
        rel = Path(str(item.fspath)).resolve().relative_to(Path(__file__).resolve().parent)
        tier = rel.parts[0] if rel.parts else ""
        if tier in _TIER_MARKERS:
            item.add_marker(getattr(pytest.mark, tier))
        if tier == "needs_confirmation":
            item.add_marker(
                pytest.mark.xfail(
                    strict=False, reason="literature-anchored assert awaiting primary document"
                )
            )
        if "oracle" in item.keywords and not run_oracle:
            item.add_marker(skip_oracle)


@pytest.fixture(scope="session")
def examples_dir() -> Path:
    return EXAMPLES_DIR


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return DATA_DIR


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(20261106)
