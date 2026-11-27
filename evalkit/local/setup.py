#!/usr/bin/env python3
"""Build the local backend's workspace for one repo.

    python -m evalkit.local.setup seaborn
    python -m evalkit.local.setup all --force
    python -m evalkit.local.setup seaborn --env-manager venv

Produces, under local/ (kept apart from the docker backend's cache/):

    repos/<repo>/          the working checkout; the env's editable install points here
    envs/<repo>/           the env prefix -- a conda prefix (`conda create -p`, so
                           the global env list stays clean) or a plain venv; both
                           are just a directory with bin/python, which is all the
                           rest of the backend ever touches
    pristine/<repo>.tar    scrubbed snapshot, restored before every task
    <repo>.manifest.json   sha256 of every file in that snapshot

Order matters: fetch -> create env -> install -> verify -> scrub -> snapshot.
The snapshot has to come after the install because an editable install leaves
`.egg-info`/`.dist-info` inside the checkout; snapshotting earlier would restore
a tree the env no longer matches. It has to come after the scrub because the
whole point is that every task starts from an already-scrubbed tree.

`verify_cmd` runs before the scrub, since it runs the repo's own test suite --
the thing the scrub then deletes. A failure there is an environment problem, and
it must surface now rather than as a mysterious task failure later.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import tarfile
import time

from .. import scrub
from ..images import gen_install
from . import LOCAL_ROOT, checkout_dir, env_prefix, manifest_path, pristine_tar

def known_repos() -> tuple[str, ...]:
    """Repository names the task package declares.

    Read from the package rather than hard-coded: the set of repositories grows
    with the benchmark, and a stale literal here would reject a repository the
    package actually ships -- or accept one it dropped and fail much later, in
    the middle of a clone.
    """
    from ..bench import load_repos
    return tuple(sorted(load_repos()))

CONDA = os.environ.get("CONDA_EXE") or shutil.which("conda") or "conda"


def _run(cmd: str, *, cwd=None, env=None, timeout=3600, log: pathlib.Path | None = None) -> int:
    """Run one shell command, streaming into `log`. Returns the exit code."""
    full = dict(os.environ)
    full.update(env or {})
    if log is not None:
        with log.open("a") as fh:
            fh.write(f"\n{'=' * 70}\n$ {cmd}\n{'=' * 70}\n")
            fh.flush()
            p = subprocess.run(cmd, shell=True, cwd=cwd, env=full, stdout=fh,
                               stderr=subprocess.STDOUT, timeout=timeout,
                               executable="/bin/bash")
        return p.returncode
    p = subprocess.run(cmd, shell=True, cwd=cwd, env=full, timeout=timeout,
                       executable="/bin/bash")
    return p.returncode


LOG_TAIL_LINES = 20


def _die(repo: str, what: str, log: pathlib.Path) -> "SystemExit":
    """Stop with the end of the log inline.

    A build failure is nearly always explained by the last few lines the tool
    printed -- a conda channel that refuses its terms of service, a compiler
    that is not installed, a package the resolver could not place. Pointing at
    a path instead costs whoever is reproducing this an extra round trip for
    information we already have in hand, so quote it.
    """
    tail = ""
    try:
        lines = log.read_text(errors="replace").splitlines()
        kept = [ln for ln in lines if ln.strip()][-LOG_TAIL_LINES:]
        if kept:
            tail = "\n".join(f"  | {ln}" for ln in kept)
    except OSError:
        pass
    message = f"{repo}: {what} (full log: {log})"
    return SystemExit(f"{message}\n{tail}" if tail else message)


def env_bin(repo: str) -> pathlib.Path:
    return env_prefix(repo) / "bin"


def env_ready(repo: str) -> bool:
    """True when the prefix holds a python that imports the repo FROM our checkout.

    A directory is not an environment: a build that died after `conda create`
    leaves a prefix with python and nothing else, and a bare existence check
    would then report "already built" forever.
    """
    py = env_bin(repo) / "python"
    if not py.exists():
        return False
    meta = gen_install.repo_meta(repo)
    p = subprocess.run([str(py), "-c", f"import {meta['import_name']} as m; print(m.__file__)"],
                       capture_output=True, text=True, timeout=180)
    return p.returncode == 0 and str(checkout_dir(repo)) in p.stdout


def fetch(repo: str, log: pathlib.Path) -> None:
    """Reuse the docker backend's fetcher, pointed at the conda checkout dir."""
    here = pathlib.Path(__file__).resolve().parents[1] / "images" / "fetch_repo.sh"
    rc = _run(f"EVALKIT_FETCH_DST={shlex.quote(str(checkout_dir(repo)))} "
              f"bash {shlex.quote(str(here))} {repo}", log=log)
    if rc != 0:
        raise _die(repo, "fetch failed", log)


def find_python(version: str) -> str:
    """An interpreter matching the repo's pinned `python` (e.g. '3.9').

    pythonX.Y first, then a bare python3/python whose version happens to match,
    so a machine with exactly one interpreter of the right version still works.
    """
    for cand in (f"python{version}", "python3", "python"):
        p = shutil.which(cand)
        if not p:
            continue
        out = subprocess.run([p, "-c", "import sys; "
                              f"print(f'{{sys.version_info.major}}.{{sys.version_info.minor}}')"],
                             capture_output=True, text=True)
        if out.stdout.strip() == version:
            return p
    raise SystemExit(f"no python {version} on PATH: the venv backend needs it "
                     f"(brew install python@{version}, or use --env-manager conda)")


def create_env(repo: str, force: bool, log: pathlib.Path, env_manager: str = "conda") -> None:
    prefix, meta = env_prefix(repo), gen_install.repo_meta(repo)
    if env_manager == "venv":
        if prefix.exists() and force:
            shutil.rmtree(prefix, ignore_errors=True)
        if not prefix.exists():
            packages = gen_install.conda_packages(repo)
            if packages:
                raise SystemExit(
                    f"{repo} needs conda packages ({packages}) that a venv cannot "
                    f"provide; build it with --env-manager conda"
                )
            py = find_python(meta["python"])
            print(f"  env: venv from {py} (python {meta['python']})")
            rc = _run(f"{shlex.quote(py)} -m venv {shlex.quote(str(prefix))}", log=log)
            if rc != 0:
                raise _die(repo, "venv creation failed", log)
            # A venv from an old interpreter (macOS CLT 3.9) bundles a pip too old
            # for --config-settings, which the install recipe relies on; conda
            # prefixes already ship a modern one, so only venvs upgrade here.
            # setuptools stays <81: newer versions drop pkg_resources, which
            # old repos import at runtime (sphinx 4.1's registry.py does).
            rc = _run(f"{shlex.quote(str(env_bin(repo) / 'python'))} "
                      f"-m pip install -q -U pip 'setuptools<81' wheel", log=log)
            if rc != 0:
                raise _die(repo, "pip upgrade failed", log)
        return
    if prefix.exists() and force:
        _run(f"{CONDA} env remove -p {prefix} -y", log=log)
    if not prefix.exists():
        prefix.parent.mkdir(parents=True, exist_ok=True)
        # Conda packages are solved at creation time, not pip-installed after:
        # matplotlib needs freetype/qhull/pkg-config present before its build,
        # and scikit-learn pins numpy/scipy/cython as conda packages so that the
        # extension modules are compiled against those exact versions.
        packages = gen_install.conda_packages(repo)
        rc = _run(f"{CONDA} create -p {prefix} python={meta['python']} {packages} -y -q", log=log)
        if rc != 0:
            raise _die(repo, "conda create failed", log)


def install(repo: str, log: pathlib.Path) -> None:
    """Run the shared recipe (evalkit/images/gen_install.py) against the prefix.

    Written to a file rather than passed to `bash -c`: the recipe is multi-line
    and quoting it through a shell argument mangles the newlines.
    """
    reqs_path = None
    if gen_install.uses_requirements_file(repo):
        # Expanded from the checkout at env_setup_commit, which is NOT the
        # checked-out commit for every repo -- see SETUP.md "two commits".
        reqs_path = LOCAL_ROOT / "logs" / f"requirements_{repo}.txt"
        reqs_path.write_text(gen_install.requirements_text(repo, checkout_dir(repo)))
    cmds = gen_install.install_commands(repo, str(checkout_dir(repo)),
                                        requirements_path=str(reqs_path) if reqs_path else None)
    script = LOCAL_ROOT / "logs" / f"install_{repo}.sh"
    script.write_text("#!/usr/bin/env bash\nset -euxo pipefail\n" + "\n".join(cmds) + "\n")
    env = {"PATH": f"{env_bin(repo)}{os.pathsep}{os.environ.get('PATH', '')}"}
    rc = _run(f"bash {shlex.quote(str(script))}", env=env, log=log)
    if rc != 0:
        raise _die(repo, "install failed", log)


def verify(repo: str, log: pathlib.Path) -> None:
    """The repo's own smoke test, before the scrub removes the tests it needs."""
    meta = gen_install.repo_meta(repo)
    env = {"PATH": f"{env_bin(repo)}{os.pathsep}{os.environ.get('PATH', '')}"}
    out = subprocess.run(meta["verify_cmd"], shell=True, cwd=checkout_dir(repo),
                         env={**os.environ, **env}, capture_output=True, text=True,
                         timeout=1800, executable="/bin/bash")
    log.write_text(log.read_text() + f"\n$ {meta['verify_cmd']}\n{out.stdout}{out.stderr}")
    tail = (out.stdout + out.stderr).strip().splitlines()[-3:]
    if "passed" not in (out.stdout + out.stderr):
        raise SystemExit(f"{repo}: verify_cmd did not pass -- environment problem, "
                         f"not a task problem:\n  " + "\n  ".join(tail))
    print(f"  verify: {tail[-1].strip() if tail else 'passed'}")


def snapshot(repo: str) -> dict:
    """Tar the scrubbed checkout and record its manifest."""
    src = checkout_dir(repo)
    tar_p, man_p = pristine_tar(repo), manifest_path(repo)
    tar_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_p.with_suffix(".tar.tmp")
    with tarfile.open(tmp, "w") as tf:
        tf.add(src, arcname=".")
    tmp.replace(tar_p)                       # atomic: a killed run leaves no half tar
    man = scrub.build_manifest(src)
    man_p.write_text(json.dumps(man))
    return {"files": len(man), "tar_mb": tar_p.stat().st_size / 1e6}


def restore(repo: str) -> None:
    """Reset the checkout to the pristine snapshot. Called before every task."""
    src, tar_p = checkout_dir(repo), pristine_tar(repo)
    if not tar_p.exists():
        raise SystemExit(f"{repo}: no pristine snapshot at {tar_p}; run "
                         f"`python -m evalkit.local.setup {repo}` first")
    # The env's editable install points at this exact path, so replace the
    # contents in place rather than swapping the directory.
    if src.exists():
        shutil.rmtree(src)
    src.mkdir(parents=True)
    with tarfile.open(tar_p) as tf:
        tf.extractall(src)


def setup_repo(repo: str, force: bool = False, env_manager: str = "conda") -> None:
    log = LOCAL_ROOT / "logs" / f"setup_{repo}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("")
    t0 = time.time()
    print(f"### {repo}: log {log}")

    if pristine_tar(repo).exists() and env_ready(repo) and not force:
        print(f"  already set up ({pristine_tar(repo)}); use --force to rebuild")
        return

    fetch(repo, log)
    create_env(repo, force, log, env_manager)
    install(repo, log)
    if not env_ready(repo):
        raise _die(repo, f"{gen_install.repo_meta(repo)['import_name']} does not import "
                         f"from {checkout_dir(repo)} after install", log)
    verify(repo, log)

    removed = scrub.scrub_checkout(checkout_dir(repo))
    print(f"  scrub: -{removed['test_files']} test files, -{removed['caches']} caches, "
          f"git={'gone' if removed['git'] else 'absent'}")
    # The scrub must not have broken the package: astropy imports its own tests
    # package at module level, and an over-eager scrub made every task fail to
    # collect rather than failing here.
    where = scrub.verify_import(checkout_dir(repo), gen_install.repo_meta(repo)["import_name"],
                                env_bin(repo) / "python")
    print(f"  import after scrub: {where}")
    snap = snapshot(repo)
    print(f"  snapshot: {snap['files']} files, {snap['tar_mb']:.1f} MB -> {pristine_tar(repo)}")
    print(f"### {repo}: ready in {time.time() - t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repos", nargs="+", help="repo names, or 'all'")
    ap.add_argument("--force", action="store_true", help="rebuild even if already set up")
    ap.add_argument("--env-manager", default="auto", choices=("auto", "conda", "venv"),
                    help="how to create envs/<repo>: a conda prefix or a plain venv. "
                         "'auto' uses conda when a conda executable exists, else venv "
                         "(for machines without conda or without its channel reachable)")
    args = ap.parse_args()
    known = known_repos()
    repos = list(known) if args.repos == ["all"] else args.repos
    for r in repos:
        if r not in known:
            sys.exit(f"unknown repo {r!r}; the task package declares {known}")
    env_manager = args.env_manager
    if env_manager == "auto":
        env_manager = "conda" if (os.environ.get("CONDA_EXE") or shutil.which("conda")) else "venv"
    print(f"### env manager: {env_manager}")
    for r in repos:
        setup_repo(r, force=args.force, env_manager=env_manager)


if __name__ == "__main__":
    main()
