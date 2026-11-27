"""Per-repo dependency tree for resolving symbol names to line ranges.

`bench.json` gives `read_targets` with positions already, but
`evidence_referenced` (the hardest exploration denominator: symbols the
reference solution verifiably uses) is qualified names only. `deptree` is pure
AST and resolves them against the repository at the pinned commit, so we build
it once per repo and cache it.

Source of the checkout: whichever backend is in use -- the local backend has one
on disk already, the docker backend yields one via `docker create` + `docker cp`,
so no extra clone is needed. The strict image has the repo's tests removed; that
only affects `test_calls`/`witness` fields, not definitions or line ranges.

  python -m evalkit.tree_cache seaborn          # build + cache
  tree_cache.resolve("seaborn", ["GroupBy.agg", "categorical_order"])
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

from . import CACHE_ROOT, bench, deptree
from .sandbox import image_exists, image_for

_TREES: dict[str, dict] = {}


def checkout_dir(repo: str) -> pathlib.Path:
    """Where a readable checkout lives, for building the dependency tree.

    The conda backend already has one on disk; prefer it over extracting a copy
    out of a docker image, which is both slower and needs a runtime we may not
    have.
    """
    from .local import checkout_dir as local_checkout
    local = local_checkout(repo)
    if (local / "setup.py").exists() or (local / "pyproject.toml").exists():
        return local
    return CACHE_ROOT / "checkouts" / repo


def tree_path(repo: str) -> pathlib.Path:
    return CACHE_ROOT / f"{repo}.tree.json"


def extract_checkout(repo: str, force: bool = False) -> pathlib.Path:
    """Copy /testbed out of reporeuse:<repo> (strict image) into the cache."""
    dst = checkout_dir(repo)
    if dst.is_dir() and not force:
        return dst
    image = image_for(repo, scrub=True)
    if not image_exists(image):
        raise SystemExit(f"image {image} not built; run evalkit/images/build.sh {repo}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cid = subprocess.run(["docker", "create", image], capture_output=True, text=True, check=True).stdout.strip()
    try:
        if dst.exists():
            subprocess.run(["rm", "-rf", str(dst)], check=True)
        subprocess.run(["docker", "cp", f"{cid}:/testbed", str(dst)], check=True, capture_output=True)
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
    return dst


def build(repo: str, force: bool = False) -> dict:
    """Build (or load) the tree for one repo. Returns {"nodes": {...}, ...}."""
    if repo in _TREES and not force:
        return _TREES[repo]
    p = tree_path(repo)
    if p.exists() and not force:
        _TREES[repo] = json.loads(p.read_text())
        return _TREES[repo]
    cfg = bench.load_repos()[repo]
    root = extract_checkout(repo, force)
    roots = [root / cfg["pkg"]]
    nodes = deptree.collect(root, roots, cfg.get("phantom_methods"), cfg.get("exclude_dirs", ()))
    tree = {"repo_name": repo, "pkg": cfg["pkg"], "commit": cfg["commit"],
            "n_nodes": len(nodes), "nodes": nodes}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(tree, indent=1))
    _TREES[repo] = tree
    return tree


def resolve(repo: str, symbols) -> list[dict]:
    """[{symbol, path, start, end}] for symbols found in the tree; misses omitted."""
    nodes = build(repo)["nodes"]
    out = []
    for s in symbols:
        n = nodes.get(s)
        if n:
            out.append({"symbol": s, "path": n["path"], "start": n["start"], "end": n["end"]})
    return out


def file_line_count(repo: str, rel_path: str) -> int | None:
    f = checkout_dir(repo) / rel_path
    if not f.is_file():
        return None
    return len(f.read_text(encoding="utf-8", errors="replace").splitlines())


if __name__ == "__main__":
    for r in sys.argv[1:] or ["seaborn"]:
        t = build(r, force="--force" in sys.argv)
        print(f"{r}: {t['n_nodes']} nodes -> {tree_path(r)}")
        miss = 0
        for task in bench.iter_tasks(repos=[r]):
            for rnd in task.rounds:
                # self-authored names are not repo symbols; only check repo ones
                selfnames = {x["symbol"] for x in rnd.self_read_targets()}
                for s in rnd.evidence_referenced:
                    if s not in selfnames and s not in t["nodes"]:
                        miss += 1
        print(f"  evidence_referenced symbols not in tree (excluding self): {miss}")
