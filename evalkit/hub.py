#!/usr/bin/env python3
"""Fetch (or publish) a RepoReuse task package from the HuggingFace Hub.

The task package is the benchmark's oracle: every round ships a `gold/` solution
and a hidden `test.py`. It is distributed separately from this harness so that
it can be gated, versioned and revised without touching the code.

  # download into <project>/data/RepoReuse and validate it
  python -m evalkit.hub download --repo-id <owner>/<name>

  # pin a revision, or put it on a scratch disk
  python -m evalkit.hub download --repo-id <owner>/<name> --revision v1.0 \
      --dest /mnt/scratch/RepoReuse

  # what is currently on disk, and its content digest
  python -m evalkit.hub status

There is deliberately no default repo ID: pass `--repo-id`, or export
`REPOREUSE_HF_DATASET`. A private dataset needs `huggingface-cli login` or
`HF_TOKEN` in the environment.

The directory *name* of the package becomes the benchmark's identity `id`, which
run manifests record and resume checks compare. Renaming a downloaded package
therefore invalidates resumption against runs made before the rename, which is
why `download` keeps the destination's basename stable rather than deriving it
from the Hub repo name.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import sys
import tarfile
import zipfile

from . import BENCH_ROOT, bench

ENV_VAR = "REPOREUSE_HF_DATASET"
ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")


def _resolve_repo_id(explicit: str | None) -> str:
    repo_id = explicit or os.environ.get(ENV_VAR) or ""
    if not repo_id.strip():
        raise SystemExit(
            "no dataset specified: pass --repo-id <owner>/<name> or export "
            f"{ENV_VAR}. RepoReuse ships no default, so a personal or an "
            "organisation account works the same way."
        )
    return repo_id.strip()


def _snapshot(repo_id: str, revision: str | None) -> pathlib.Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:                                  # pragma: no cover
        raise SystemExit(
            "huggingface_hub is not installed: pip install 'huggingface_hub>=0.23'"
        ) from exc
    print(f"fetching {repo_id}" + (f"@{revision}" if revision else ""))
    return pathlib.Path(snapshot_download(
        repo_id=repo_id, repo_type="dataset", revision=revision,
    ))


def _safe_members(names, archive: pathlib.Path):
    """Reject absolute paths and `..` traversal before extracting anything.

    The archive comes off the network. An entry named `../../etc/whatever` would
    otherwise be written outside the destination.
    """
    for name in names:
        candidate = pathlib.PurePosixPath(name.replace("\\", "/"))
        if candidate.is_absolute() or ".." in candidate.parts:
            raise SystemExit(f"{archive.name}: refusing unsafe archive member {name!r}")
    return True


def _extract(archive: pathlib.Path, dest: pathlib.Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            _safe_members(zf.namelist(), archive)
            zf.extractall(dest)
        return
    with tarfile.open(archive) as tf:
        _safe_members((m.name for m in tf.getmembers()), archive)
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise SystemExit(f"{archive.name}: refusing link member {member.name!r}")
        try:
            tf.extractall(dest, filter="data")
        except TypeError:                   # `filter` predates 3.12 only partially
            tf.extractall(dest)


def _package_root(tree: pathlib.Path) -> pathlib.Path:
    """The directory holding `setup/repos.json`, at the top level or one down.

    Hub repos commonly wrap the payload in a single directory, so both shapes
    are accepted rather than requiring the uploader to have flattened it.
    """
    if (tree / "setup" / "repos.json").is_file():
        return tree
    candidates = [d for d in sorted(tree.iterdir())
                  if d.is_dir() and (d / "setup" / "repos.json").is_file()]
    if len(candidates) == 1:
        return candidates[0]
    return tree


def _materialise(snapshot: pathlib.Path, dest: pathlib.Path, force: bool) -> None:
    if dest.exists():
        if not force:
            raise SystemExit(
                f"{dest} already exists; pass --force to replace it, or --dest "
                "to unpack elsewhere"
            )
        shutil.rmtree(dest)

    root = _package_root(snapshot)
    if (root / "setup" / "repos.json").is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        # copy, not symlink: the Hub cache is content-addressed and may be
        # garbage-collected underneath a run that takes hours.
        shutil.copytree(root, dest, symlinks=False, ignore=shutil.ignore_patterns(".git*"))
        return

    archives = [p for p in sorted(snapshot.rglob("*"))
                if p.is_file() and p.name.endswith(ARCHIVE_SUFFIXES)]
    if len(archives) != 1:
        listing = ", ".join(p.name for p in sorted(snapshot.iterdir())[:10]) or "(empty)"
        raise SystemExit(
            f"cannot find a task package in {snapshot}: expected either "
            f"setup/repos.json or exactly one archive, found {len(archives)} "
            f"archive(s). Top level: {listing}"
        )
    staging = dest.parent / f".{dest.name}.unpack"
    if staging.exists():
        shutil.rmtree(staging)
    try:
        _extract(archives[0], staging)
        shutil.move(str(_package_root(staging)), str(dest))
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _describe(root: pathlib.Path) -> None:
    benchmark = bench.load_benchmark(root)
    rounds = sum(task.n_rounds for task in benchmark.tasks)
    repos = sorted({task.repo for task in benchmark.tasks})
    print(f"  path     {root}")
    print(f"  id       {benchmark.identity['id']}")
    print(f"  sha256   {benchmark.identity['sha256']}")
    print(f"  tasks    {len(benchmark.tasks)} chains / {rounds} rounds")
    print(f"  repos    {', '.join(repos)}")


def download(args) -> int:
    repo_id = _resolve_repo_id(args.repo_id)
    dest = pathlib.Path(args.dest or BENCH_ROOT).resolve()
    _materialise(_snapshot(repo_id, args.revision), dest, args.force)
    print("validating package")
    _describe(dest)
    if dest != pathlib.Path(BENCH_ROOT).resolve():
        print(f"\nexport EVALKIT_BENCH={dest}   # add to .env.local")
    return 0


def status(args) -> int:
    root = pathlib.Path(args.dest or BENCH_ROOT)
    if not root.is_dir():
        print(f"no task package at {root}\n"
              f"  python -m evalkit.hub download --repo-id <owner>/<name>")
        return 1
    _describe(root)
    return 0


def push(args) -> int:
    """Publish a local task package. Validates before uploading, never after."""
    repo_id = _resolve_repo_id(args.repo_id)
    root = pathlib.Path(args.dest or BENCH_ROOT).resolve()
    if not root.is_dir():
        raise SystemExit(f"no task package at {root}")
    print(f"validating {root}")
    _describe(root)
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:                                  # pragma: no cover
        raise SystemExit(
            "huggingface_hub is not installed: pip install 'huggingface_hub>=0.23'"
        ) from exc
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset",
                    private=args.private, exist_ok=True)
    print(f"uploading to {repo_id} (private={args.private})")
    api.upload_folder(
        repo_id=repo_id, repo_type="dataset", folder_path=str(root),
        commit_message=args.message, ignore_patterns=["**/__pycache__/**", ".git*"],
    )
    print(f"https://huggingface.co/datasets/{repo_id}")
    return 0


def main(argv=None) -> int:
    # --repo-id and --dest are attached to BOTH the top-level parser and every
    # subcommand, so they work on either side of the verb. argparse otherwise
    # accepts them only before it, and `hub push --repo-id x` -- the obvious
    # spelling -- fails with an unhelpful "unrecognized arguments".
    # default=SUPPRESS so an unsupplied copy leaves the namespace alone: a
    # subparser sharing the option would otherwise write its own None over a
    # value given before the verb.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--repo-id", default=argparse.SUPPRESS,
                        help=f"HuggingFace dataset, e.g. owner/name (or set {ENV_VAR})")
    common.add_argument("--dest", default=argparse.SUPPRESS,
                        help=f"package directory (default {BENCH_ROOT})")

    parser = argparse.ArgumentParser(
        prog="python -m evalkit.hub",
        description="Fetch or publish a RepoReuse task package.",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command", required=True)

    get = sub.add_parser("download", help="fetch a package and validate it", parents=[common])
    get.add_argument("--revision", help="branch, tag or commit on the Hub")
    get.add_argument("--force", action="store_true", help="replace an existing package")
    get.set_defaults(func=download)

    sub.add_parser("status", help="show the package on disk and its digest",
                   parents=[common]).set_defaults(func=status)

    put = sub.add_parser("push", help="publish the local package to the Hub", parents=[common])
    put.add_argument("--private", action="store_true", help="create the dataset private")
    put.add_argument("--message", default="Add RepoReuse task package",
                     help="commit message")
    put.set_defaults(func=push)

    args = parser.parse_args(argv)
    for name in ("repo_id", "dest"):
        if not hasattr(args, name):
            setattr(args, name, None)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
