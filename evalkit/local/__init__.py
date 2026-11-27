"""Conda backend: evaluate without a container runtime.

Docker is unavailable on all three target machines, so this backend runs the
agent and the tests directly on the host against a conda env per repository.
It is stored apart from the docker backend's `cache/` so the two can coexist.

What is preserved from the docker backend, and how:

  reproducible env   one conda env per repo, built from the same recipe
                     (evalkit/images/gen_install.py) the images use
  clean start        a scrubbed pristine snapshot restored before every task --
                     `git clean` is not available to us, because the scrub
                     deletes .git on purpose
  leak prevention    the scrub is applied once to the snapshot, so every restore
                     is already clean
  change tracking    sha256 manifest diff, the same stand-in for `git status`
                     the images use

What is NOT preserved: isolation. The agent's shell runs as the calling user on
the host, with full filesystem and network access. Run this on a machine you are
willing to hand to an LLM.
"""
import os
import pathlib

from .. import PROJECT_ROOT

LOCAL_ROOT = pathlib.Path(os.environ.get("EVALKIT_LOCAL") or PROJECT_ROOT / "local")


def checkout_dir(repo: str) -> pathlib.Path:
    """The working checkout. The env's editable install points at this exact path,
    so a restore must replace its contents rather than swap the directory."""
    return LOCAL_ROOT / "repos" / repo


def env_prefix(repo: str) -> pathlib.Path:
    return LOCAL_ROOT / "envs" / repo


def pristine_tar(repo: str) -> pathlib.Path:
    return LOCAL_ROOT / "pristine" / f"{repo}.tar"


def manifest_path(repo: str) -> pathlib.Path:
    return LOCAL_ROOT / "pristine" / f"{repo}.manifest.json"


def lock_path(repo: str) -> pathlib.Path:
    """One checkout per repo means tasks on the same repo must serialise."""
    return LOCAL_ROOT / "locks" / f"{repo}.lock"
