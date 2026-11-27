#!/usr/bin/env python3
"""The per-repo install recipe, shared by both evaluation backends.

  python3 gen_install.py <repo> <out_dir>      # docker: writes install.sh + meta

`install_commands()` and `repo_meta()` are the reusable core: the docker build
renders them into `install.sh`, and the conda backend (evalkit/local/setup.py)
runs the same list against a conda prefix. One recipe, not two -- each fix below
was paid for once and must not drift between backends:

  * seaborn's numpy pin (numpy 2 reprs scalars as `np.int64(0)`; gold fails)
  * pytest's editable_mode=compat (src layout, tests run from a temp cwd)
  * astropy's `\\[` sed escape and the GCC 14 CFLAGS relaxation
  * SETUPTOOLS_SCM_PRETEND_VERSION (the scrub removes .git, so scm cannot infer)

Mirrors SWE-bench's branching on the `packages` field, which the task package
declares per repository:

  a literal conda package list   passed to `conda create` (matplotlib's
                                 freetype/qhull/pkg-config, scikit-learn's
                                 pinned numpy/scipy/cython, sympy's mpmath)
  "requirements.txt"             read from the repo at env_setup_commit,
                                 `-r` expanded, then `pip install -r` (django)
  "environment.yml"              refused loudly -- no repository in the current
                                 package uses it, and guessing the conda solver
                                 path would produce an env that silently does
                                 not match the pin table

Getting a branch wrong does not raise; it produces an environment that resolves
but disagrees with the pin table, and then the tasks fail and look like bad
tasks. So an unhandled shape stops the build instead.
"""
import json
import pathlib
import re
import shlex
import subprocess
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))                 # project root, so `evalkit` imports
from evalkit import BENCH_ROOT                           # noqa: E402
REPOS_JSON = BENCH_ROOT / "setup" / "repos.json"
IMPORT_NAME = {"pytest": "_pytest", "scikit-learn": "sklearn"}
RAW = "https://raw.githubusercontent.com/"
# SWE-bench: types-pkg_resources was yanked from PyPI.
REPLACE_REQ_PACKAGES = [("types-pkg_resources", "types-setuptools")]
MANIFEST_KINDS = ("requirements.txt", "environment.yml")

# Pin policy lives in the delivered package's setup/repos.json, which is the one
# source of truth both backends read. Earlier revisions of the harness carried a
# local EXTRA_PINS table here (seaborn's numpy<2, because numpy 2 reprs scalars
# as `np.int64(0)` and gold then fails assertions; sphinx's sphinxcontrib-* caps,
# because every post-2022 release of those calls require_sphinx('5.0')). Those
# are now declared in the package itself, so the table is gone rather than
# duplicated -- two copies of a pin drift, and the drift is invisible until gold
# fails.


def repo_config(repo: str) -> dict:
    """The bench's entry for one repo, refusing anything this builder cannot honour."""
    cfg = json.loads(REPOS_JSON.read_text())
    if repo not in cfg or repo.startswith("_"):
        sys.exit(f"unknown repo {repo!r}; have: {[k for k in cfg if not k.startswith('_')]}")
    c = cfg[repo]
    if not c.get("supported", True):
        sys.exit(f"{repo} is marked unsupported: {c.get('unsupported_reason')}")
    if c["env"].get("packages") == "environment.yml":
        sys.exit(f"{repo}: env.packages='environment.yml' is not handled by this builder "
                 f"(port the environment.yml branch of setup/02_setup_envs.py first)")
    return c


def conda_packages(repo: str) -> str:
    """Conda packages for `conda create`, when the repo declares a literal list.

    Empty for the manifest-driven shapes, which are installed with pip after the
    environment exists rather than solved by conda at creation time.
    """
    packages = repo_config(repo)["env"].get("packages") or ""
    return "" if packages in MANIFEST_KINDS else packages


def uses_requirements_file(repo: str) -> bool:
    return repo_config(repo)["env"].get("packages") == "requirements.txt"


def _read_manifest(checkout, commit: str, path: str, repo_slug: str) -> str | None:
    """A dependency manifest at `commit`, from the checkout if we have it.

    SWE-bench fetches these over HTTP. We already have the repository cloned and
    pinned, so `git show` is both faster and immune to proxy flakiness -- a
    transient timeout used to kill a whole environment build for a file that was
    sitting on disk. HTTP stays as the fallback for a recursive `-r` reaching a
    path that is somehow absent locally.
    """
    checkout = pathlib.Path(checkout) if checkout else None
    if checkout is not None and (checkout / ".git").exists():
        done = subprocess.run(["git", "-C", str(checkout), "show", f"{commit}:{path}"],
                              capture_output=True, text=True)
        if done.returncode == 0:
            return done.stdout
    try:
        with urllib.request.urlopen(f"{RAW}{repo_slug}/{commit}/{path}", timeout=60) as response:
            return response.read().decode("utf-8", "replace")
    except Exception:                                   # noqa: BLE001 - absent is a value here
        return None


def requirements_text(repo: str, checkout=None) -> str:
    """The repo's pinned requirements at env_setup_commit, `-r` expanded.

    Port of SWE-bench's get_requirements: recursive `-r` includes are inlined,
    and `-e .` / comment / `.[test` lines are dropped (the repo itself is
    installed separately, afterwards, in editable mode).
    """
    cfg = repo_config(repo)
    env = cfg["env"]
    commit = cfg.get("env_setup_commit", cfg["commit"])
    slug = cfg["url"].replace("https://github.com/", "").removesuffix(".git")
    paths = env.get("reqs_path") or []

    for req_path in paths:
        text = _read_manifest(checkout, commit, req_path, slug)
        if text is not None:
            break
    else:
        sys.exit(f"{repo}: no requirements file at {paths} in {slug}@{commit[:12]}")

    req_dir = "/".join(req_path.split("/")[:-1])

    def excluded(line: str) -> bool:
        return any(line.strip().startswith(x) for x in ("-e .", "#", ".[test"))

    original, additional = [], []
    for line in text.split("\n"):
        if line.strip().startswith("-r"):
            name = line[len("-r"):].strip()
            sub_path = f"{req_dir}/{name}" if req_dir else name
            included = _read_manifest(checkout, commit, sub_path, slug)
            if included:
                additional += [l for l in included.split("\n") if not excluded(l)]
        elif not excluded(line):
            original.append(line)
    additional.append("\n".join(original))
    out = "\n".join(additional)
    for pkg, replacement in REPLACE_REQ_PACKAGES:
        out = re.sub(rf"^{re.escape(pkg)}([<>=!~]=?.*|$)", replacement, out, flags=re.MULTILINE)
    return out


def repo_meta(repo: str) -> dict:
    """What the scrub and the runner need about a repo, backend-independent."""
    c = repo_config(repo)
    return {"repo": repo, "commit": c["commit"], "pkg": c["pkg"],
            "tests_path": c["tests_path"], "putback_dir": c["putback_dir"],
            "module_prefix": c["module_prefix"],
            "import_name": IMPORT_NAME.get(repo, repo), "python": c["env"]["python"],
            "verify_cmd": c["verify_cmd"], "url": c["url"], "version": c["version"]}


def install_commands(repo: str, workdir: str, *,
                     host_platform: str = sys.platform,
                     requirements_path: str | None = None) -> list[str]:
    """Shell commands turning a fresh checkout at `workdir` into a working env.

    `workdir` is /testbed for the docker backend and the host checkout path for
    the conda backend. `host_platform` matters only for BSD-vs-GNU tool
    differences: the recipes come from SWE-bench and assume GNU userland, which
    the images have but a macOS host does not.

    `requirements_path` is required for repositories whose `packages` is
    "requirements.txt": the caller materialises the expanded file (see
    `requirements_text`) and passes its path, because this function only renders
    shell and must not reach the network itself.
    """
    c = repo_config(repo)
    env = c["env"]
    ver = c["version"] if c["version"].count(".") >= 2 else c["version"] + ".0"
    lines = [f"cd {shlex.quote(workdir)}",
             f"export SETUPTOOLS_SCM_PRETEND_VERSION={ver}",
             # GCC 14 (Debian trixie) makes these warnings errors; astropy 5.2's
             # wcslib wrappers predate that. Same relaxation distros apply.
             'export CFLAGS="${CFLAGS:-} -Wno-error=incompatible-pointer-types '
             '-Wno-error=implicit-function-declaration -Wno-error=int-conversion"']
    for cmd in env.get("pre_install", []):
        # repos.json dropped the `\\[` escapes of SWE-bench's astropy sed (the
        # setup README shows them): an unescaped `[` opens a bracket expression
        # and sed dies with "unterminated `s' command".
        if cmd.startswith("sed ") and '["' in cmd and '\\["' not in cmd:
            cmd = cmd.replace('["', '\\["')
        # BSD sed (macOS) requires an explicit backup suffix after -i; GNU sed
        # must not have one. The images are GNU, a conda host may be either.
        if (host_platform == "darwin" and cmd.startswith("sed -i ")
                and not cmd.startswith("sed -i ''")):
            cmd = cmd.replace("sed -i ", "sed -i '' ", 1)
        lines.append(cmd)
    if uses_requirements_file(repo):
        if not requirements_path:
            sys.exit(f"{repo} installs from requirements.txt; pass requirements_path")
        lines.append("python -m pip install -r " + shlex.quote(str(requirements_path)))
    pkgs = list(env.get("pip_packages", []))
    if pkgs:
        lines.append("python -m pip install " + " ".join(shlex.quote(p) for p in pkgs))
    # editable_mode=compat: path-entry based editable install (what the older
    # conda builds got). The default finder-based mode fails for src-layout repos
    # when importing from outside the tree ("No module named 'src'" on pytest) --
    # and every round's tests run from a temp cwd.
    install = env.get("install", "python -m pip install -e .")
    if "pip install -e" in install and "editable_mode" not in install:
        install = install.replace("pip install -e",
                                  "pip install --config-settings editable_mode=compat -e", 1)
    lines.append(install)
    # Put the repo ROOT on sys.path, not just the installed package. The bench
    # was constructed with tests running from the repo root, so `src/` is an
    # implicit namespace package there and every pytest gold does
    # `from src._pytest... import`. Without this the module imports but the tests
    # do not: all 55 pytest rounds collected zero items on the conda backend
    # while the other three repos passed 165/165.
    lines.append(f"python -c \"import site, pathlib; "
                 f"pathlib.Path(site.getsitepackages()[0], 'evalkit_repo_root.pth')"
                 f".write_text({workdir!r})\"")
    # Generated tests are plain pytest regardless of the repo's own runner.
    lines.append("python -m pip install pytest")
    name = IMPORT_NAME.get(repo, repo)
    lines.append(f'python -c "import {name}; print({name}.__file__)"')
    return lines


def main(repo, out_dir):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    repo_config(repo)               # refuse an unsupported repo before writing anything

    # Always written, empty when unused: the Dockerfile's COPY cannot be made
    # conditional, and a missing file would fail the build for every other repo.
    reqs_path = None
    if uses_requirements_file(repo):
        (out / "requirements.txt").write_text(requirements_text(repo))
        reqs_path = "/tmp/requirements.txt"      # where the Dockerfile copies it
    else:
        (out / "requirements.txt").write_text("")
    (out / "install.sh").write_text(
        "#!/usr/bin/env bash\nset -euxo pipefail\n"
        + "\n".join(install_commands(repo, "/testbed", requirements_path=reqs_path)) + "\n")

    meta = repo_meta(repo)
    (out / "evalkit_repo.json").write_text(json.dumps(
        {k: meta[k] for k in ("repo", "commit", "pkg", "tests_path", "putback_dir",
                              "module_prefix", "import_name", "python")}, indent=1))

    for k, v in {
        "PY": meta["python"],
        "REPO_URL": meta["url"],
        "COMMIT": meta["commit"],
        "TESTS_PATH": meta["tests_path"],
        "VERIFY_CMD": meta["verify_cmd"],
        # The full python image rather than -slim for every repository: several
        # of them build C or Cython extensions (astropy's cfitsio/wcslib,
        # matplotlib, scikit-learn, sqlglot) and more may be added by a future
        # package. Guessing per repository trades a smaller image for a build
        # that fails only on the repositories nobody tested.
        "BASE_SUFFIX": "",
        "NEEDS_REQUIREMENTS": "1" if uses_requirements_file(repo) else "",
        "CONDA_PACKAGES": conda_packages(repo),
    }.items():
        print(f"{k}={v}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
