# SETUP

Everything needed to get from a fresh machine to a scored run, with most of the
detail where it actually matters: the **15 repositories** the benchmark
evaluates against, and how each one's environment is built.

```bash
./server-setup.sh                                        # venv + deps + unit tests
python -m evalkit.hub download --repo-id risemds03/RepoReuse  # the task package
cp .env.example .env.local && $EDITOR .env.local         # credentials
./run_eval.sh --smoke                                    # 3 chains, end to end
```

`run_eval.sh` builds the per-repository environments on first use, so you do not
normally invoke the setup module yourself. The rest of this document is for when
you want to know what it did, or why it stopped.

## Contents

- [1. Prerequisites](#1-prerequisites)
- [2. The task package](#2-the-task-package)
- [3. The 15 repositories](#3-the-15-repositories)
- [4. What a repository setup does](#4-what-a-repository-setup-does)
- [5. Three environment shapes](#5-three-environment-shapes)
- [6. Two commits, not one](#6-two-commits-not-one)
- [7. Per-repository notes](#7-per-repository-notes)
- [8. Verifying an environment](#8-verifying-an-environment)
- [9. The Docker backend](#9-the-docker-backend)
- [10. Where state lives](#10-where-state-lives)
- [11. Troubleshooting](#11-troubleshooting)

## 1. Prerequisites

The default and recommended route is **conda environments on the host**, one per
repository, against a local checkout. Docker is *not* required — see §9.

| | Requirement | Notes |
|---|---|---|
| Python | ≥ 3.9 for the harness, ≥ 3.10 for `mini-swe` | `server-setup.sh` picks the newest on `PATH` and warns if it must skip `mini-swe-agent` |
| `conda` | strongly recommended | used as `conda create -p <prefix>`, so your global environment list stays clean. Without it the backend falls back to `venv`, which cannot build 3 of the 15 repositories (§5) |
| `git`, `curl` | any recent version | cloning each repository at its pinned commit |
| C/C++ toolchain | `gcc`, `make`, `pkg-config` | astropy, matplotlib, scikit-learn and sqlglot build native extensions |
| Disk | ~25–30 GiB for all 15 | checkouts + environments + pristine snapshots. Per repository it ranges from ~300 MiB (sqlglot) to ~2.5 GiB (matplotlib, scikit-learn) |
| Network | github.com + PyPI (+ conda-forge) | behind a proxy, `export http_proxy=... https_proxy=...` first; `pip` also honours `PIP_INDEX_URL` |

You do not have to build all 15. Environments are built per repository on
demand, so `--repos seaborn,pytest` only pays for what it uses.

## 2. The task package

The package carries every requirement, every `gold/` reference solution, every
hidden `test.py`, and `setup/repos.json` — the per-repository recipe that **both
backends read**. It is the source of truth; nothing in this repository
duplicates it.

```bash
python -m evalkit.hub download --repo-id risemds03/RepoReuse
python -m evalkit.hub download --repo-id risemds03/RepoReuse --revision v1.0   # pin it
python -m evalkit.hub status                                              # what is on disk
```

It is validated on arrival: every gold checksum, every declared function
contract against its `functions.json`, canonical paths, no symlinks, and a
package-wide content digest that becomes the benchmark's identity and is
recorded in every run manifest.

Two things to know:

- **It is not in git, on purpose.** `gold/` and `test.py` are the oracle.
  Committing them to a public repository puts the answers into the next
  generation of training data.
- **The directory name is part of the identity.** `hub download` keeps it
  stable for that reason. Put the package elsewhere with `--dest` and point
  `EVALKIT_BENCH` at it, rather than renaming it in place.

The package also ships `setup/lock/<repo>.{conda,pip}.txt` — a full
`conda list` / `pip freeze` of the environment as the authors actually built it.
Nothing reads these; they are there so you can diff your environment against
the reference one when a repository behaves oddly.

## 3. The 15 repositories

Each repository is pinned to one commit and contributes one coherent
subpackage. The subpackage choice is not arbitrary: the benchmark asserts on
returned *values*, so packages that return `Figure`, `Axes`, `Config` or
docutils node objects — whose `repr` shifts with version and terminal width —
would have had nearly every assertion dropped at construction time.

| Repository | Version | Python | Subpackage under test | `tests_path` | Chains | Turns | Env shape |
|---|---|---|---|---|---:|---:|---|
| [astropy](https://github.com/astropy/astropy) | 5.2 | 3.9 | `astropy/units` | `astropy/units/tests` | 15 | 75 | pip only |
| [dask](https://github.com/dask/dask) | 2023.9.2 | 3.9 | `dask` | `dask` | 15 | 75 | pip only |
| [django](https://github.com/django/django) | 3.2 | **3.6** | `django/utils` | `tests/utils_tests` | 15 | 75 | requirements.txt |
| [matplotlib](https://github.com/matplotlib/matplotlib) | 3.7 | **3.11** | `lib/matplotlib` | `lib/matplotlib/tests` | 15 | 75 | conda list |
| [networkx](https://github.com/networkx/networkx) | 3.1 | 3.9 | `networkx` | `networkx` | 15 | 75 | pip only |
| [pint](https://github.com/hgrecco/pint) | 0.22 | 3.9 | `pint` | `pint/testsuite` | 15 | 75 | pip only |
| [pvlib](https://github.com/pvlib/pvlib-python) | 0.10.2 | 3.9 | `pvlib` | `pvlib/tests` | 15 | 75 | pip only |
| [pydicom](https://github.com/pydicom/pydicom) | 2.4.3 | 3.9 | `pydicom` | `pydicom/tests` | 12 | 60 | pip only |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | 1.3 | 3.9 | `sklearn/utils` | `sklearn/utils/tests` | 15 | 75 | conda list |
| [seaborn](https://github.com/mwaskom/seaborn) | 0.12 | 3.9 | `seaborn/_core` | `tests/_core` | 15 | 75 | pip only |
| [sphinx](https://github.com/sphinx-doc/sphinx) | 4.1 | 3.9 | `sphinx/util` | `tests` | 15 | 75 | pip only |
| [sqlfluff](https://github.com/sqlfluff/sqlfluff) | 2.3.2 | 3.9 | `src/sqlfluff` | `test` | 11 | 55 | pip only |
| [sqlglot](https://github.com/tobymao/sqlglot) | 18.0.0 | 3.9 | `sqlglot` | `tests` | 15 | 75 | pip only |
| [sympy](https://github.com/sympy/sympy) | 1.12 | 3.9 | `sympy/polys` | `sympy/polys/tests` | 15 | 75 | conda list |
| [xarray](https://github.com/pydata/xarray) | 2022.09 | 3.10 | `xarray/core` | `xarray/tests` | 15 | 75 | pip only |
| | | | | **total** | **218** | **1090** | |

Exact commits, pin tables and verify commands live in the package's
`setup/repos.json` — this table is orientation, not the source of truth.

`tests_path` **cannot be inferred** and is declared per repository: sphinx keeps
its tests in a root `tests/`, sqlfluff in `test/` (singular), and xarray's
`xarray/tests` is a *sibling* of the package under test rather than a child.

The repositories are **not redistributed here**. Each is cloned from its own
upstream at its pinned commit, under its own license.

## 4. What a repository setup does

```bash
python -m evalkit.local.setup all                        # every repository
python -m evalkit.local.setup seaborn sphinx             # just these
python -m evalkit.local.setup seaborn --force            # rebuild from scratch
python -m evalkit.local.setup sqlglot --env-manager venv # no conda available
```

The order is load-bearing:

```
fetch     clone at the pinned commit into local/repos/<repo>/
env       conda prefix (or venv) at local/envs/<repo>/, at the repo's python version
install   the repo's declared packages, then `pip install -e .`, then a .pth shim
verify    run the repository's OWN test suite and require the expected result
scrub     delete the repository's tests, caches and .git
snapshot  tar the result to local/pristine/<repo>.tar + a sha256 manifest
```

- **`verify` runs before `scrub`,** because it runs the repository's own test
  suite — exactly what the scrub then deletes. A failure here is an environment
  problem and must surface now, not later disguised as a task failure.
- **`snapshot` runs after `install`,** because an editable install leaves
  `.egg-info`/`.dist-info` inside the checkout; snapshotting earlier would
  restore a tree the environment no longer matches.
- **`snapshot` runs after `scrub`,** because every chain starts from an
  already-scrubbed tree rather than re-scrubbing 218 times.
- **The scrub is re-verified by importing the package.** astropy imports its own
  `tests` subpackage at module level, and an over-eager scrub once made every
  task fail collection instead of failing here.

The scrub removes the repository's own tests so the agent cannot read them for
behavioural hints, and removes `.git` so it cannot read the project's future.
Because `.git` is gone, `git clean` is unavailable — the pristine tarball is
what restores a clean tree between chains.

⚠️ **Build repositories one at a time.** Two concurrent `conda create` calls can
fail *silently*: no environment, no error in the log. The setup module is serial
by design; do not parallelise it yourself.

Per-repository logs land in `local/logs/setup_<repo>.log`.

## 5. Three environment shapes

`setup/repos.json` declares an `env.packages` field per repository, and the
installer branches on it exactly as SWE-bench does. Getting a branch wrong does
not raise — it produces an environment that resolves but disagrees with the pin
table, and then tasks fail and look like bad tasks. So an unhandled shape stops
the build instead of guessing.

| `env.packages` | Repositories | What happens |
|---|---|---|
| *(empty)* | the other 11 | `conda create -p <prefix> python=<ver>`, then `pip install` the pinned `pip_packages` |
| a literal conda package list | **matplotlib**, **scikit-learn**, **sympy** | those packages are solved by `conda create` *at creation time*, then `pip_packages` on top |
| `"requirements.txt"` | **django** | `conda create`, then the repo's own requirements file read at `env_setup_commit`, with `-r` includes expanded and `-e .` / comment / `.[test` lines dropped, then `pip install -r` |
| `"environment.yml"` | none currently | refused loudly rather than guessed |

Why the conda list matters rather than being translated to pip: matplotlib needs
`freetype`, `qhull` and `pkg-config` **present before its build**, and
scikit-learn pins `numpy`/`scipy`/`cython` as conda packages so its extension
modules compile against those exact ABI versions. There is no faithful pip
translation.

> **This is why `--env-manager venv` cannot build matplotlib, scikit-learn or
> sympy.** The backend refuses them with a clear message rather than building
> something subtly different. The other 12 are fine on a plain venv.

After the branch, every repository gets the same tail: `pre_install` (which may
patch `pyproject.toml`), the repo's own `install` command in editable mode, a
`.pth` putting the repository root on `sys.path`, and finally `pytest` —
because the benchmark's tests are plain pytest regardless of what runner the
repository itself uses.

## 6. Two commits, not one

`repos.json` carries both `commit` and `env_setup_commit`, and for five
repositories **they differ**:

| Repository | `commit` (code state) | `env_setup_commit` (dependency manifest) |
|---|---|---|
| astropy | `362f6df12abf` | `80c3854a5f4f` |
| matplotlib | `3dd06a46750d` | `0849036fd992` |
| scikit-learn | `586f4318ffcd` | `1e8a5b833d1b` |
| sympy | `c6cb7c5602fa` | `39de9a2698ad` |
| xarray | `087ebbb78668` | `3aa75c8d00a4` |
| the other ten | — | identical |

`commit` is what gets checked out; `env_setup_commit` is where the dependency
manifest is read from. The distinction comes from SWE-bench: it lets a family of
tasks share one environment instead of building one per commit. **Reading the
manifest at `commit` yields a different set of pins.** The harness handles this;
it is documented here so you do not conflate them when building your own flow.

⚠️ **The checkouts sit at a detached HEAD, deliberately.** Every line number in
the benchmark — evidence ranges, `read_targets` positions — is valid *only at
that commit*. Let a checkout drift to a branch tip and every one of them becomes
silently wrong: nothing errors, you just get ground truth that quietly does not
line up. Never run `git checkout main` or `git pull` in `local/repos/<repo>`.

```bash
git -C local/repos/sphinx status -sb      # expect "## HEAD (no branch)"
git -C local/repos/sphinx rev-parse HEAD  # expect the commit from repos.json
```

The runner also reconciles each task's recorded commit against the checkout
before running, and refuses outright on a mismatch.

## 7. Per-repository notes

Each of these cost a debugging session once. They are encoded in the package's
pin table or in `evalkit/images/gen_install.py`, so you should not have to act
on them — they are here so a surprising log line is recognisable.

**seaborn — `numpy<2`, `pandas<2.3`.** NumPy 2 reprs scalars as `np.int64(0)`.
The tasks were authored under NumPy 1.x, and gold fails two assertions per turn
otherwise.

**sphinx — pinned `sphinxcontrib-*`.** Sphinx 4.1 declares those dependencies
without upper bounds, and every post-2022 release of them calls
`require_sphinx('5.0')`, raising `VersionRequirementError`. The pins are what a
2021-07 resolver would have chosen, so rebuilds stop drifting with PyPI.

**astropy — relaxed `CFLAGS`, patched `pyproject.toml`, slow.** GCC 14 promotes
`incompatible-pointer-types` and friends to errors; astropy 5.2's wcslib
wrappers predate that, so the same relaxation distributions apply is applied
here. Its `pre_install` sed also needs its `\[` escape restored, which the
builder does automatically. Expect **8–10 minutes** — it compiles cfitsio and
wcslib. A NumPy ABI warning (`ndarray size changed`) is **expected and
harmless**; if you change the numpy pin you must re-verify.

**matplotlib — Python 3.11, conda build deps, a custom `mplsetup.cfg`.** Its
install command sets `MPLSETUPCFG` and uses `--no-build-isolation`, so the conda
packages must already be in the prefix. If you have an old conda whose classic
solver gets OOM-killed on a large constraint graph, switch to a conda with the
libmamba solver rather than working around it.

**scikit-learn — `--no-use-pep517 --no-build-isolation`.** Builds Cython
extensions against the conda-pinned `numpy==1.19.2` / `scipy==1.5.2`. Do not
substitute pip wheels for those; the ABI is the whole point of the pin.

**django — Python 3.6.** The oldest interpreter in the set, and the only
repository installing from a `requirements.txt`. Conda can still provide 3.6;
a host `venv` almost certainly cannot. Note that the *harness* runs on your
modern interpreter — only the repository's code runs under 3.6.

**pint, sqlglot — `SETUPTOOLS_SCM_PRETEND_VERSION`.** The scrub removes `.git`,
so `setuptools_scm` cannot infer a version. The recipe pins it explicitly.

**pytest-style src layouts (sqlfluff, scikit-learn) — `editable_mode=compat`.**
The default finder-based editable install fails for `src`-layout repositories
when importing from outside the tree, and every turn's tests run from a
temporary working directory. The `.pth` shim putting the repository root on
`sys.path` is part of the same fix.

**sphinx, sqlfluff — these repositories' own functions write to disk.** Some
functions under test create directories or copy files. The harness grades in a
throwaway working directory precisely so this does not contaminate the checkout
between turns; if you build your own runner, grade from a temp cwd and restore
the pristine snapshot between chains, or the second run of a chain sees a
different filesystem than the first and fails for reasons unrelated to the code
being evaluated.

**xarray — heavy optional dependencies may be absent.** If the conda solver
degrades, tests needing `netcdf4`, `dask-distributed` or `cftime` will skip or
fail while everything the pin table names is still present. That is expected;
compare against `setup/lock/xarray.conda.txt`.

## 8. Verifying an environment

A directory is not an environment. `setup` runs each repository's own smoke test
before the scrub, and refuses to continue if it fails:

| Repository | Verify command |
|---|---|
| astropy | `pytest astropy/units/tests/test_units.py -q` |
| dask | `pytest dask/tests/test_utils.py -q` |
| django | `pytest tests/utils_tests/test_text.py -q` |
| matplotlib | `pytest lib/matplotlib/tests/test_colors.py -q` |
| networkx | `pytest networkx/algorithms/tests/test_cycles.py -q` |
| pint | `pytest pint/testsuite/test_unit.py -q` |
| pvlib | `pytest pvlib/tests/test_solarposition.py -q` |
| pydicom | `pytest pydicom/tests/test_valuerep.py -q` |
| scikit-learn | `pytest sklearn/utils/tests/test_validation.py -q` |
| seaborn | `pytest tests/_core/test_groupby.py -q` |
| sphinx | `pytest tests/test_util_nodes.py -q` |
| sqlfluff | `pytest test/core/string_helpers_test.py -q` |
| sqlglot | `pytest tests/test_transpile.py -q` |
| sympy | `pytest sympy/polys/tests/test_densebasic.py -q` |
| xarray | `pytest xarray/tests/test_variable.py -q` |

Counts drift slightly with dependency patch versions, but an order-of-magnitude
difference means the environment is wrong. To check isolation by hand — the
import must resolve into the checkout, not to a copy in `site-packages`:

```bash
local/envs/sphinx/bin/python -c "import sphinx; print(sphinx.__file__)"
# must print .../local/repos/sphinx/sphinx/__init__.py
```

The real end-to-end check is the harness's own, which `run_eval.sh` runs before
every measured run and which costs no API calls:

```bash
./run_eval.sh --repos sphinx --limit 1
# gold must pass, null must fail, and the oracle must score recall_read = 1.0
```

The third probe is the one that catches a trajectory parser silently dropping
read events — the oracle reads every ground-truth location by construction, so
anything below 1.0 is the parser, not the agent. It needs `mini-swe-agent`
installed (it drives the real agent loop with a scripted model); without it the
probe is skipped with a warning rather than silently passing.

## 9. The Docker backend

**The local backend above is the primary route** — it is what the benchmark was
built and validated on, because Docker was unavailable on the authors' machines.
If Docker works for you it is a reasonable alternative, and it removes two
problems for free: each chain gets a fresh container, so the filesystem
contamination described in §7 cannot happen, and isolation is real rather than
by convention.

```bash
./evalkit/images/build.sh seaborn       # one image per repository
./run_eval.sh --backend docker --repos seaborn
```

Treat `evalkit/images/` as a **reference implementation and an extension
point**, not a maintained second path. It is a direct translation of the same
`repos.json` recipe into image layers (`Dockerfile`, `build.sh`, `fetch_repo.sh`,
`scrub.sh`), sharing `gen_install.py` with the local backend so the two cannot
drift. Known limits, stated plainly:

- **matplotlib, scikit-learn and sympy cannot be built this way.** Their conda
  packages are system libraries or ABI-pinned builds with no faithful pip
  translation; `build.sh` refuses them and points you at the local backend
  rather than producing an image that silently disagrees with the pin table.
- It has had far less mileage than the local backend. Run the gold/null
  self-check on a repository before trusting a freshly built image.

## 10. Where state lives

All at the repository root by default, all gitignored, all relocatable:

| Path | Variable | Holds |
|---|---|---|
| `data/RepoReuse/` | `EVALKIT_BENCH` | the task package |
| `runs/` | `EVALKIT_RUNS` | per-run solutions, trajectories, read events, metrics |
| `cache/` | `EVALKIT_CACHE` | dependency trees, extracted checkouts |
| `local/` | `EVALKIT_LOCAL` | checkouts, environments, pristine snapshots, locks |
| `logs/` | — | build and run logs |

On a server, point `EVALKIT_RUNS` and `EVALKIT_LOCAL` at stable storage: a run
can take hours, and `runs/` is the only record of it.

One checkout per repository means chains on the same repository **serialise** —
`--workers 8` across a single repository will not give you eight-way
parallelism. Spread work across repositories to actually use the workers.

### What bounds a turn

Four limits apply per turn, and on most setups only three of them are real:

| Limit | Default | Notes |
|---|---:|---|
| `--step-limit` | 120 | commands the agent may issue |
| `--cmd-timeout` | 120 s | one shell command |
| `--wall-time` | 2400 s | the real runaway guard |
| `--cost-limit` | 5.0 | **inert unless litellm can price your model** |

litellm prices a call from its own model table. A gateway model is not in that
table, so `cost_usd` reads `0.0` on every turn, `cost_limit` never trips, and
the manifest still records the 5.0 it was handed. The runner says so once per
run (`note: this model reports cost 0.0 …`). Budget with `--step-limit` and
`--wall-time`; if you need a spend ceiling, enforce it at the gateway.

## 11. Troubleshooting

| Symptom | Cause |
|---|---|
| `gold` self-check fails | The environment, not the agent. Read `local/logs/setup_<repo>.log`, then `python -m evalkit.local.setup <repo> --force` |
| `null` self-check *passes* | Worse than it sounds — the tests assert nothing. Check `test.py` is reaching the environment and that `submit_to`'s module path is what the tests import |
| `conda create` hangs, then nothing exists | Two ran concurrently. Rebuild serially |
| `<pkg> does not import from <checkout> after install` | The editable install pointed elsewhere, usually a stale environment from an interrupted build. `--force` |
| Environment directory exists but `import` says ModuleNotFound | An empty shell: `conda create` succeeded, a later step failed. `--force` |
| `needs conda packages … build it with --env-manager conda` | matplotlib / scikit-learn / sympy on the venv backend (§5) |
| conda solver `Killed` | OOM on a large constraint graph. Use a conda with the libmamba solver |
| astropy errors about incompatible pointer types | The `CFLAGS` relaxation did not apply — check you are not overriding `CFLAGS` in your shell |
| `venv creation failed` | Debian/Ubuntu: `apt install python3-venv`. Without sudo, `server-setup.sh` retries with `venv --without-pip` and bootstraps pip itself; that fallback needs either `ensurepip` or reachable `bootstrap.pypa.io` |
| `no benchmark package at …` | Download it, or `EVALKIT_BENCH` points somewhere wrong. `python -m evalkit.hub status` prints the resolved path |
| `benchmark <id>@<digest> is unavailable or has changed` | The package on disk is not byte-identical to the one the run was produced against. Restore that revision, or point `EVALKIT_BENCH` at the original. This check is why metrics are comparable across machines — do not edit the manifest to get around it |
| The same chain gives different results twice | Filesystem contamination (§7). The harness restores a pristine snapshot per chain; if you built your own runner, do the same |
| A run died halfway | It resumes. See *Resuming a run* in [README.md](README.md#resuming-a-run) |
| Scoring refuses the run | Every declared task, mode and turn must be present; partial runs are never scored. Finish or continue it first |
