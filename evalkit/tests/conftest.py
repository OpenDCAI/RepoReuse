"""Shared fixtures and skip conditions for the evalkit test suite.

Most of the suite is hermetic: parsers, scorers and the runner's state machine
run against synthetic fixtures built in `tmp_path`. A handful of tests instead
sweep the real task package, because the properties they check (every round's
Note parses, every L3 render is byte-identical across harnesses) are claims
about the delivered data, not about the code. Those tests skip when no package
is on disk, so a fresh clone still gets a green suite.
"""
import pytest

from evalkit import BENCH_ROOT, bench


def _benchmark_or_none():
    try:
        return bench.load_benchmark()
    except (FileNotFoundError, ValueError, OSError):
        return None


requires_bench = pytest.mark.skipif(
    _benchmark_or_none() is None,
    reason=f"no task package at {BENCH_ROOT}; "
           f"python -m evalkit.hub download --repo-id risemds03/RepoReuse",
)


@pytest.fixture(scope="session")
def benchmark():
    loaded = _benchmark_or_none()
    if loaded is None:
        pytest.skip(f"no task package at {BENCH_ROOT}")
    return loaded
