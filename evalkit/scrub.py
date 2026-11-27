"""Leak prevention and change tracking for a checkout, backend-independent.

The docker backend bakes this into the image (evalkit/images/scrub.sh); the
conda backend applies it to the host checkout before snapshotting. Same rules,
because the question is the same: what may an agent see?

Two things get removed:

  * git history -- an agent that can `git log` reads the later fix directly
  * every test file -- seed tests are where the pipeline found its evidence and
    often spell out the exact convention a round is built on

Removing only the configured `tests_path` is not enough, and this is measured,
not theoretical: seaborn's tests_path is `tests/_core`, which leaves 19 entries
under `tests/` including `test_core.py` and `_marks/`, all importing the
`seaborn/_core` the tasks are drawn from; astropy leaves 42 sibling `tests/`
dirs. On a real run 306 of 1517 exploration events (20%) landed on that
leftover material. `.pytest_cache` matters for the same reason: the build's
`verify_cmd` leaves `v/cache/nodeids`, a listing of the very files just deleted.

What is removed is test *content*, file by file -- not every directory named
`tests`. Deleting the directories breaks libraries that import their own test
package at runtime: `astropy/__init__.py` does `from .tests.runner import
TestRunner`, so removing `astropy/tests/` makes `import astropy` fail outright.
A test runner and a test helper are not answers; `test_*.py` is. Whatever
survives is checked by `verify_import` afterwards, because a scrub that breaks
the package is worse than one that leaves a file behind.

The predicate mirrors deptree.is_test_path, which answers the same question when
the dependency graph is built.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil

TEST_DIR_NAMES = {"tests", "testing", "test"}
CACHE_DIR_NAMES = {".pytest_cache", "__pycache__", ".mypy_cache", ".ruff_cache",
                   ".tox", ".hypothesis"}
SKIP_FOR_MANIFEST = CACHE_DIR_NAMES | {".git"}


def is_test_file(name: str) -> bool:
    return (name.startswith(("test_", "unittest_")) and name.endswith(".py")) \
        or name.endswith("_test.py") or name == "conftest.py"


def scrub_checkout(root: str | os.PathLike) -> dict:
    """Remove git history, every test file and build caches. Returns a summary."""
    root = pathlib.Path(root)
    removed = {"git": 0, "test_dirs": 0, "test_files": 0, "caches": 0}

    if (root / ".git").exists():
        shutil.rmtree(root / ".git", ignore_errors=True)
        removed["git"] = 1

    # topdown so pruning a directory skips walking into it
    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        for d in list(dirnames):
            if d in CACHE_DIR_NAMES:
                shutil.rmtree(pathlib.Path(dirpath) / d, ignore_errors=True)
                dirnames.remove(d)
                removed["caches"] += 1
        for f in filenames:
            if is_test_file(f):
                (pathlib.Path(dirpath) / f).unlink(missing_ok=True)
                removed["test_files"] += 1
    for extra in (".coverage",):
        (root / extra).unlink(missing_ok=True)

    leftover = verify_scrubbed(root)
    if leftover:
        raise RuntimeError(f"scrub incomplete, still present: {leftover[:5]}")
    return removed


def verify_scrubbed(root: str | os.PathLike) -> list[str]:
    """Paths that should not survive a scrub. Empty list means clean."""
    root = pathlib.Path(root)
    bad = []
    if (root / ".git").exists():
        bad.append(".git")
    for dirpath, dirnames, filenames in os.walk(root):
        for d in dirnames:
            if d == ".pytest_cache":
                bad.append(str((pathlib.Path(dirpath) / d).relative_to(root)))
        for f in filenames:
            if is_test_file(f):
                bad.append(str((pathlib.Path(dirpath) / f).relative_to(root)))
    return bad


def verify_import(root: str | os.PathLike, import_name: str, python: str) -> str:
    """The package must still import from `root` after the scrub.

    The safety net for the rule above: astropy imports its own `tests` package
    at module level, so an over-eager scrub silently produced an environment in
    which every task fails to collect. Caught here rather than round 1.
    """
    import subprocess
    p = subprocess.run([str(python), "-c",
                        f"import {import_name} as m; print(m.__file__)"],
                       capture_output=True, text=True, timeout=300)
    if p.returncode != 0 or str(root) not in p.stdout:
        raise RuntimeError(
            f"after scrub, `import {import_name}` no longer resolves inside {root}:\n"
            f"{(p.stderr or p.stdout).strip()[-500:]}")
    return p.stdout.strip()


def build_manifest(root: str | os.PathLike) -> dict[str, str]:
    """sha256 of every file, so the runner can report what an agent changed.

    Stands in for `git status` once the history is gone -- which is exactly why
    the scrub cannot leave the runner relying on git.
    """
    root = pathlib.Path(root)
    manifest: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        dirnames[:] = [d for d in dirnames
                       if d not in SKIP_FOR_MANIFEST and not d.endswith(".egg-info")]
        for fn in filenames:
            if fn.endswith((".pyc", ".pyo")):
                continue
            p = pathlib.Path(dirpath) / fn
            try:
                manifest[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
            except OSError:
                pass
    return manifest


def diff_against_manifest(root: str | os.PathLike, manifest: dict[str, str]) -> str:
    """`git status --porcelain` style report of changes since the manifest."""
    now = build_manifest(root)
    lines = []
    for k in sorted(set(manifest) | set(now)):
        if k not in manifest:
            lines.append(f"?? {k}")
        elif k not in now:
            lines.append(f" D {k}")
        elif manifest[k] != now[k]:
            lines.append(f" M {k}")
    return "\n".join(lines)


def load_manifest(path: str | os.PathLike) -> dict[str, str]:
    return json.loads(pathlib.Path(path).read_text())
