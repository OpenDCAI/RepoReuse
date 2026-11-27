#!/usr/bin/env python3
"""The AST dependency graph: a symbol's qualified name -> its exact line range.

`bench.json` ships `read_targets` with positions already resolved, but
`evidence_referenced` -- the symbols the reference solution verifiably uses, and
the strictest exploration denominator we have -- carries qualified names only.
Resolving those to line ranges is what lets a scorer ask "did the agent actually
read this function?" rather than "did it open the file?".

Line ranges are recomputed against the checkout rather than cached from
construction time: a round that writes new code shifts every number below it,
and every downstream artefact is anchored on these positions.

This module is pure AST -- no repository is imported, no code is executed -- so
it works on a checkout the agent has already modified.
"""
from __future__ import annotations

import ast
import builtins
import collections
import pathlib

# Names that collide with ubiquitous call syntax. Calls are resolved by bare
# name, so without this a `results.append(...)` anywhere in the package creates
# a phantom edge into some class's `append` method. Measured on the benchmark
# repositories, these collisions produced the entire top-in-degree list
# (len/tuple/map/append/strip), which is why raw in-degree cannot be trusted as
# an importance signal. Repo-specific protocol methods are declared per
# repository in the benchmark's `setup/repos.json:phantom_methods`.
BUILTIN_NAMES = frozenset(dir(builtins))
COMMON_METHODS = frozenset({
    "get", "append", "update", "copy", "keys", "values", "items", "read", "write",
    "close", "add", "remove", "pop", "insert", "index", "count", "sort", "join",
    "split", "strip", "format", "encode", "decode", "extend", "clear", "seek",
    "tell", "flush", "reduce", "new", "name",
})

# Beyond this many owners a bare method name is protocol-like, not a real target.
MAX_OWNERS = 6


# --------------------------------------------------------------------------
# AST helpers
# --------------------------------------------------------------------------

def parse_file(path) -> ast.Module | None:
    """Parse a file, returning None instead of raising on unparseable sources."""
    try:
        return ast.parse(pathlib.Path(path).read_text(encoding="utf-8", errors="replace"))
    except (SyntaxError, ValueError, OSError):
        return None


def call_names(node) -> set[str]:
    """Callee names inside a subtree: `foo(...)` and `obj.method(...)` alike.

    Method calls keep only the attribute name; resolution to a node happens
    later by intersecting with the known symbol set.
    """
    out = set()
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        func = sub.func
        if isinstance(func, ast.Name):
            out.add(func.id)
        elif isinstance(func, ast.Attribute):
            out.add(func.attr)
    return out


def defined_functions(src_or_tree) -> set[str]:
    """Names of every function/async function defined anywhere in the source."""
    tree = src_or_tree if isinstance(src_or_tree, ast.AST) else ast.parse(src_or_tree)
    return {n.name for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def signature(fn) -> str:
    """Render a compact `def f(a, b=..., *args, **kw)` signature."""
    args = fn.args
    parts = [arg.arg for arg in args.posonlyargs + args.args]
    ndef = len(args.defaults)
    if ndef:
        for i in range(len(parts) - ndef, len(parts)):
            parts[i] += "=..."
    if args.vararg:
        parts.append("*" + args.vararg.arg)
    if args.kwonlyargs:
        if not args.vararg:
            parts.append("*")
        parts.extend(k.arg + "=..." for k in args.kwonlyargs)
    if args.kwarg:
        parts.append("**" + args.kwarg.arg)
    return f"def {fn.name}({', '.join(parts)})"


def is_test_path(rel: str) -> bool:
    """Is this repo-relative path a test file?

    Covers every benchmark repository: `<pkg>/tests/`, `xarray/tests/`, a root
    `tests/`, plus pylint's `unittest_*.py` convention.
    """
    path = f"/{rel}".replace("\\", "/")
    name = pathlib.PurePosixPath(path).name
    return ("/tests/" in path or "/test/" in path or "/test_" in path
            or name.startswith(("test_", "unittest_"))
            or name.endswith("_test.py"))


def iter_py(root):
    """(path, tree) for every parseable .py file under `root`, in sorted order."""
    for path in sorted(pathlib.Path(root).rglob("*.py")):
        tree = parse_file(path)
        if tree is not None:
            yield path, tree


# --------------------------------------------------------------------------
# internality: how likely is this symbol to be a memorised public API?
# --------------------------------------------------------------------------

def public_surface(pkg_roots) -> set[str]:
    """Names the package itself advertises as public.

    Read off the repository's own declarations -- `__all__` in any module, plus
    whatever `__init__.py` re-exports -- rather than a per-repo keyword list.
    This is what makes internality portable: sympy names its internals `dup_*`
    and files `densebasic.py`, xarray and astropy do neither, but all three
    declare a public surface the same way Python always does.
    """
    exported: set[str] = set()
    for root in pkg_roots:
        root = pathlib.Path(root)
        if not root.is_dir():
            continue
        for path in root.rglob("*.py"):
            tree = parse_file(path)
            if tree is None:
                continue
            is_init = path.name == "__init__.py"
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if (isinstance(target, ast.Name) and target.id == "__all__"
                                and isinstance(node.value, (ast.List, ast.Tuple))):
                            exported |= {e.value for e in node.value.elts
                                         if isinstance(e, ast.Constant)
                                         and isinstance(e.value, str)}
                if is_init and isinstance(node, (ast.Import, ast.ImportFrom)):
                    for alias in node.names:
                        exported.add(alias.asname or alias.name.split(".")[-1])
    return exported


def make_internality(exported, phantom_extra):
    """Higher = more internal, i.e. less likely to be a memorised public API.

     2 = internal and safe to build on
     0 = internal but its call edges are unreliable (name collision)
    -3 = on the declared public surface

    Task construction seeds on internality > 0, which is the single most
    selective condition (it removed 3216 of 4024 nodes on sympy/polys). Without
    it a walk starts from well-documented public API like `gcd`/`roots`/`cancel`
    -- exactly the symbols a model is most likely to have memorised, so a task
    built on them measures recall of training data rather than exploration.
    """
    phantom = COMMON_METHODS | frozenset(phantom_extra or ())

    def is_phantom(symbol: str) -> bool:
        base = symbol.split(".")[-1]
        return base in BUILTIN_NAMES or base in phantom or base.startswith("__")

    def internality(symbol: str) -> int:
        if symbol.split(".")[-1] in exported:
            return -3
        return 0 if is_phantom(symbol) else 2

    return internality


# --------------------------------------------------------------------------
# the graph
# --------------------------------------------------------------------------

def collect(repo, roots, phantom_extra=None, exclude=()) -> dict[str, dict]:
    """Walk `roots` for definitions; harvest test call sites repo-wide.

    Returns {symbol: node}, where a node carries its exact `(path, start, end)`,
    signature, first docstring line, internality, and call edges in BOTH
    directions. Reverse edges are not an optimisation: a freshly generated
    module has in-degree 0, so without `callers` a later round standing on it
    can only descend into implementation details (measured: 8 choices) instead
    of climbing to higher-level users (measured: 21 more).
    """
    repo = pathlib.Path(repo).resolve()
    internality = make_internality(public_surface(roots), phantom_extra)
    exclude = tuple(e.replace("\\", "/") for e in exclude)

    def excluded(rel: str) -> bool:
        rel = rel.replace("\\", "/")
        return any(rel == e or rel.startswith(e.rstrip("/") + "/") for e in exclude)

    nodes: dict[str, dict] = {}
    calls = collections.defaultdict(set)
    test_calls = collections.Counter()
    witness = collections.defaultdict(set)      # symbol -> test files using it
    seen_files = set()

    def add(symbol, kind, rel, node, owner=None):
        end = getattr(node, "end_lineno", node.lineno)
        dotted = rel.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
        nodes[symbol] = {
            "symbol": symbol, "kind": kind, "path": rel,
            "start": node.lineno, "end": end,
            "sig": signature(node),
            "doc": (ast.get_docstring(node) or "").strip().split("\n")[0][:120],
            "internality": internality(symbol),
            # How to reach this symbol from outside. Spelled out because a
            # method is NOT importable by its bare name: a generated solution
            # that tried `from sympy.polys.polytools import norm` failed every
            # time, since `norm` is `Poly.norm`.
            "access": (f"from {dotted} import {owner}   # then: <obj>.{node.name}(...)"
                       if owner else f"from {dotted} import {node.name}"),
        }
        calls[symbol] |= call_names(node)

    # Definitions: only inside the requested roots.
    #
    # Scopes are descended explicitly rather than with ast.walk, because walk
    # revisits a method as a bare FunctionDef and would record it a second time
    # as a module-level function. That mattered: 733 of 1622 "functions" on
    # sympy/polys were really methods or inner functions, so a walker offered
    # `norm` (actually Poly.norm) as importable and every generated solution
    # failed with `cannot import name 'norm'`. Only genuinely importable
    # top-level defs get kind="function"; methods keep their Class.method name.
    for root in roots:
        if not pathlib.Path(root).is_dir():
            continue
        for path, tree in iter_py(root):
            rel = str(path.relative_to(repo))
            if path in seen_files or is_test_path(rel) or excluded(rel):
                continue
            seen_files.add(path)
            for top in tree.body:
                if isinstance(top, ast.ClassDef):
                    for item in top.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            add(f"{top.name}.{item.name}", "method", rel, item, owner=top.name)
                elif isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    add(top.name, "function", rel, top)

    # Test call sites: repo-wide, since tests often live outside the package
    # (xarray keeps them at xarray/tests, a sibling of the package we build on).
    for path, tree in iter_py(repo):
        rel = str(path.relative_to(repo))
        if not is_test_path(rel):
            continue
        for name in call_names(tree):
            test_calls[name] += 1
            witness[name].add(rel)

    # Resolve callee names to nodes, then invert.
    #
    # Call sites give a bare name: `obj.norm()` yields "norm", but the node is
    # keyed `Poly.norm`. Resolving bare names to method nodes is what keeps the
    # graph connected -- without it sympy/polys lost 6270 of 9388 edges, since
    # most calls in a class-heavy package are method calls.
    #
    # When several classes define `.isel`, the call site does not say which, so
    # every owner is recorded as a candidate edge. This matters more than it
    # sounds: dropping ambiguous names left a generated module with calls=[] and
    # callers=[] in xarray (its functions call `.expand_dims()`, owned by both
    # DataArray and Dataset), so a later walk starting on it had an empty menu
    # and dead-ended immediately -- exactly what reverse edges exist to prevent.
    #
    # `ambiguous_calls` records which names were resolved by guess, so a caller
    # that needs certainty can tell them apart from exact hits.
    by_base = collections.defaultdict(set)
    for name in nodes:
        if "." in name:
            by_base[name.split(".")[-1]].add(name)

    def resolve(called):
        if called in nodes:
            return {called}, False
        owners = by_base.get(called) or set()
        if not owners or len(owners) > MAX_OWNERS:
            return set(), False
        return set(owners), len(owners) > 1

    resolved, guessed = {}, {}
    for src, names in calls.items():
        targets, uncertain = set(), set()
        for name in names:
            hits, is_guess = resolve(name)
            hits.discard(src)
            targets |= hits
            if is_guess and hits:
                uncertain.add(name)
        if targets:
            resolved[src] = sorted(targets)
        if uncertain:
            guessed[src] = sorted(uncertain)
    calls = resolved

    callers = collections.defaultdict(list)
    for src, dsts in calls.items():
        for dst in dsts:
            callers[dst].append(src)

    for name, node in nodes.items():
        base = name.split(".")[-1]
        node["loc"] = node["end"] - node["start"] + 1
        node["calls"] = calls.get(name, [])
        node["callers"] = sorted(callers.get(name, []))
        node["test_calls"] = test_calls.get(base, 0)
        node["witness"] = sorted(witness.get(base, []))[:5]
        # names among node["calls"] that were matched by guess, not exactly
        node["ambiguous_calls"] = guessed.get(name, [])
    return nodes
