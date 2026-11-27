#!/usr/bin/env bash
# Leak prevention + change-tracking manifest, applied after the env is verified.
#
#   scrub.sh <tests_path> <scrub 0|1> <commit>
#
# strict (scrub=1):
#   1. no git history at all -- the working tree was COPYed in without .git, so
#      nothing an agent can `git log`/`git show` will reveal a later fix
#   2. the repository's own test directory is removed: seed tests are where the
#      pipeline found its evidence and often spell out the convention a round is
#      built on, so reading them is copying the answer, not exploring
# always:
#   3. /evalkit/manifest.json = sha256 of every file under /testbed, so the
#      runner can report what the agent added/modified/deleted without git
#   4. the editable install must still import from /testbed after all this
set -euo pipefail
tests_path="${1:?tests_path}"; scrub="${2:-1}"; commit="${3:-unknown}"
cd /testbed

if [[ "$scrub" == "1" ]]; then
    rm -rf .git

    # Every test file, not just `tests_path`. Removing only the configured path
    # leaves siblings that test the very package a task is built on, and a
    # measured run walked straight into them: 306 of 1517 exploration events
    # (20%) landed on leftover repo tests -- `tests/test_core.py` searched 29
    # times on a seaborn task drawn from `seaborn/_core`. Counts of what
    # `rm -rf $tests_path` alone left behind: seaborn 19 entries under tests/
    # (incl. test_core.py, _marks/, _stats/), astropy 42 sibling tests/ dirs.
    #
    # The predicate mirrors deptree.is_test_path, which answers the same
    # question when the dependency graph is built.
    # Test FILES, not every directory named tests: astropy/__init__.py does
    # `from .tests.runner import TestRunner`, so deleting astropy/tests/ makes
    # `import astropy` fail and every task collect zero items. A runner and a
    # helper are not answers; test_*.py is. The import check below is the net.
    find . -type f \( -name 'test_*.py' -o -name '*_test.py' -o -name 'unittest_*.py' \
                      -o -name conftest.py \) -delete 2>/dev/null || true

    # Build-time caches. `verify_cmd` runs the repo's own suite before this
    # script, and .pytest_cache/v/cache/nodeids records those test node ids --
    # a listing of exactly the files we just removed. An agent found and read it.
    find . -type d \( -name .pytest_cache -o -name __pycache__ -o -name .mypy_cache \
                      -o -name .ruff_cache -o -name .tox \) -prune -exec rm -rf {} + 2>/dev/null || true
    rm -rf .coverage .hypothesis

    leftover=$(find . -type f \( -name 'test_*.py' -o -name '*_test.py' \) 2>/dev/null | head -5)
    [[ -z "$leftover" ]] || { echo "scrub: test material still present:"; echo "$leftover"; exit 1; }
    [[ ! -e .git ]] || { echo "scrub: .git still present"; exit 1; }
    [[ ! -e .pytest_cache ]] || { echo "scrub: .pytest_cache still present"; exit 1; }
fi

python - "$commit" "$scrub" <<'PY'
import hashlib, importlib, json, os, pathlib, sys
root = pathlib.Path("/testbed")
skip_dirs = {".git", "__pycache__", ".pytest_cache", "build", ".eggs"}
manifest = {}
for dirpath, dirnames, filenames in os.walk(root):
    dirnames[:] = [d for d in dirnames if d not in skip_dirs and not d.endswith(".egg-info")]
    for fn in filenames:
        if fn.endswith((".pyc", ".pyo")):
            continue
        p = pathlib.Path(dirpath) / fn
        try:
            manifest[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            pass
meta = json.loads(pathlib.Path("/evalkit/repo.json").read_text())
meta.update({"commit": sys.argv[1], "scrub": sys.argv[2] == "1", "n_files": len(manifest)})
pathlib.Path("/evalkit/repo.json").write_text(json.dumps(meta, indent=1))
pathlib.Path("/evalkit/manifest.json").write_text(json.dumps(manifest))
mod = importlib.import_module(meta["import_name"])
assert mod.__file__.startswith("/testbed/"), mod.__file__
print(f"scrub: OK  scrub={meta['scrub']}  files={len(manifest)}  import {meta['import_name']} -> {mod.__file__}")
PY
