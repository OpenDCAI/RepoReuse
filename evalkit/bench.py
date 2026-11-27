"""Load and validate a delivered RepoReuse task package."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import re
from typing import Iterator

from . import BENCH_ROOT

IDENTITY_SCHEMA = 1


@dataclasses.dataclass(frozen=True)
class Round:
    task_id: str
    number: int
    requirement: pathlib.Path
    functions_json: pathlib.Path
    test: pathlib.Path
    gold: pathlib.Path
    gold_sha256: str
    submit_to: str
    module: str
    functions: tuple[str, ...]
    function_specs: tuple[dict, ...]
    asserted_functions: tuple[str, ...]
    n_asserts: int
    evidence_symbols: tuple[str, ...]
    evidence_referenced: tuple[str, ...]
    reuses_prev: tuple[str, ...]
    read_targets: tuple[dict, ...]
    read_target_counts: dict
    prediction_agreement: float | None

    def requirement_bytes(self) -> bytes:
        return self.requirement.read_bytes()

    def requirement_text(self) -> str:
        return self.requirement_bytes().decode("utf-8")

    def gold_source(self) -> str:
        return self.gold.read_text()

    def repo_read_targets(self) -> list[dict]:
        return [t for t in self.read_targets if t.get("origin") == "repo"]

    def self_read_targets(self) -> list[dict]:
        return [t for t in self.read_targets if t.get("origin") == "self"]


@dataclasses.dataclass(frozen=True)
class Task:
    repo: str
    task_id: str
    dir: pathlib.Path
    benchmark_root: pathlib.Path
    commit: str
    pkg: str
    rounds: tuple[Round, ...]

    @property
    def n_rounds(self) -> int:
        return len(self.rounds)

    def round(self, t: int) -> Round:
        for rnd in self.rounds:
            if rnd.number == t:
                return rnd
        raise KeyError(f"{self.task_id} has no round {t}")

    @property
    def submit_paths(self) -> list[str]:
        return [rnd.submit_to for rnd in self.rounds]


@dataclasses.dataclass(frozen=True)
class Benchmark:
    root: pathlib.Path
    identity: dict
    tasks: tuple[Task, ...]

    def find_task(self, task_id: str) -> Task:
        matches = [task for task in self.tasks if task.task_id == task_id]
        if not matches:
            raise FileNotFoundError(f"no task {task_id!r} in benchmark {self.identity['id']}")
        if len(matches) != 1:
            raise ValueError(f"duplicate task id {task_id!r} in benchmark {self.identity['id']}")
        return matches[0]


@dataclasses.dataclass(frozen=True)
class RunInspection:
    manifest: dict
    benchmark: Benchmark
    tasks: tuple[Task, ...]
    modes: tuple[str, ...]
    prefixes: dict[str, dict[str, int]]
    results: dict[str, dict[str, dict[str, dict]]]

    @property
    def complete(self) -> bool:
        return all(
            self.prefixes[task.task_id][mode] == task.n_rounds
            for task in self.tasks
            for mode in self.modes
        )


def _root(root: pathlib.Path | None) -> pathlib.Path:
    return pathlib.Path(root if root is not None else BENCH_ROOT).resolve()


def _inside(root: pathlib.Path, path: pathlib.Path, label: str) -> pathlib.Path:
    try:
        resolved = path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError(f"{label} missing at {path}") from exc
    if not resolved.is_relative_to(root):
        raise ValueError(f"{label} escapes benchmark root: {path}")
    if not resolved.is_file():
        raise ValueError(f"{label} is not a file: {path}")
    return resolved


def load_repos(root: pathlib.Path | None = None) -> dict:
    root = _root(root)
    path = _inside(root, root / "setup" / "repos.json", "repository manifest")
    cfg = json.loads(path.read_text())
    return {key: value for key, value in cfg.items() if not key.startswith("_")}


def load_task(task_dir: pathlib.Path, *, benchmark_root: pathlib.Path | None = None,
              repos: dict | None = None) -> Task:
    task_dir = pathlib.Path(task_dir).resolve()
    root = _root(benchmark_root) if benchmark_root is not None else task_dir.parent.parent.resolve()
    if not task_dir.is_relative_to(root):
        raise ValueError(f"task directory escapes benchmark root: {task_dir}")
    manifest_path = _inside(root, task_dir / "bench.json", "task manifest")
    data = json.loads(manifest_path.read_text())
    task_id = data.get("task_id")
    repo = data.get("repo", {}).get("name")
    if task_id != task_dir.name:
        raise ValueError(f"{task_dir}: task_id {task_id!r} does not match directory name")
    if repo != task_dir.parent.name:
        raise ValueError(f"{task_id}: repo {repo!r} does not match parent directory")
    if repos is not None:
        if repo not in repos:
            raise ValueError(f"{task_id}: repo {repo!r} is absent from setup/repos.json")
        cfg = repos[repo]
        for key in ("commit", "pkg"):
            if data["repo"].get(key) != cfg.get(key):
                raise ValueError(f"{task_id}: repo {key} disagrees with setup/repos.json")

    raw_rounds = data.get("rounds", [])
    numbers = [rnd.get("round") for rnd in raw_rounds]
    expected = list(range(1, len(raw_rounds) + 1))
    if data.get("n_rounds") != len(raw_rounds) or numbers != expected:
        raise ValueError(f"{task_id}: rounds must be declared once in order as {expected}")

    nested = [path for path in task_dir.rglob("*")
              if path.is_dir() and re.fullmatch(r"round\d+", path.name)
              and path.parent != task_dir]
    if nested:
        raise ValueError(f"{task_id}: misplaced nested round directory: {nested[0]}")

    rounds = []
    for raw in raw_rounds:
        number = raw["round"]
        canonical = pathlib.Path(f"round{number}")
        if pathlib.Path(raw.get("requirement", "")) != canonical / "requirement.md":
            raise ValueError(f"{task_id}/round{number}: noncanonical requirement path")
        if pathlib.Path(raw.get("test", "")) != canonical / "test.py":
            raise ValueError(f"{task_id}/round{number}: noncanonical test path")
        if pathlib.Path(raw.get("gold", "")) != pathlib.Path("gold") / f"round{number}.py":
            raise ValueError(f"{task_id}/round{number}: noncanonical gold path")
        requirement = _inside(root, task_dir / raw["requirement"], "requirement")
        functions_json = _inside(root, task_dir / canonical / "functions.json", "functions contract")
        test = _inside(root, task_dir / raw["test"], "hidden test")
        gold = _inside(root, task_dir / raw["gold"], "gold solution")
        function_specs = json.loads(functions_json.read_text())
        if function_specs != raw.get("function_specs", []):
            raise ValueError(f"{task_id}/round{number}: functions.json disagrees with bench.json")
        if [spec.get("name") for spec in function_specs] != raw.get("functions", []):
            raise ValueError(f"{task_id}/round{number}: function names disagree with functions.json")
        digest = hashlib.sha256(gold.read_bytes()).hexdigest()
        if digest != raw.get("gold_sha256"):
            raise ValueError(
                f"{task_id}/round{number}: gold sha256 {digest[:12]} != recorded "
                f"{str(raw.get('gold_sha256', ''))[:12]}"
            )
        rounds.append(Round(
            task_id=task_id,
            number=number,
            requirement=requirement,
            functions_json=functions_json,
            test=test,
            gold=gold,
            gold_sha256=raw["gold_sha256"],
            submit_to=raw["submit_to"],
            module=raw["module"],
            functions=tuple(raw["functions"]),
            function_specs=tuple(raw.get("function_specs", [])),
            asserted_functions=tuple(raw.get("asserted_functions", [])),
            n_asserts=raw["n_asserts"],
            evidence_symbols=tuple(raw.get("evidence_symbols", [])),
            evidence_referenced=tuple(raw.get("evidence_referenced", [])),
            reuses_prev=tuple(raw.get("reuses_prev", [])),
            read_targets=tuple(raw.get("read_targets", [])),
            read_target_counts=dict(raw.get("read_target_counts", {})),
            prediction_agreement=raw.get("prediction_agreement"),
        ))
    return Task(
        repo=repo,
        task_id=task_id,
        dir=task_dir,
        benchmark_root=root,
        commit=data["repo"]["commit"],
        pkg=data["repo"]["pkg"],
        rounds=tuple(rounds),
    )


def iter_tasks(root: pathlib.Path | None = None, repos=None, task_ids=None) -> Iterator[Task]:
    """Tasks in deterministic order (repo, task_id). Filters are optional."""
    root = _root(root)
    repo_cfg = load_repos(root)
    for repo in sorted(repo_cfg):
        if repos and repo not in repos:
            continue
        repo_dir = root / repo
        if not repo_dir.is_dir():
            continue
        for task_dir in sorted(path for path in repo_dir.iterdir() if (path / "bench.json").is_file()):
            if task_ids and task_dir.name not in task_ids:
                continue
            yield load_task(task_dir, benchmark_root=root, repos=repo_cfg)


def find_task(task_id: str, root: pathlib.Path | None = None) -> Task:
    root = _root(root)
    repo = task_id.split("_", 1)[0]
    task_dir = root / repo / task_id
    if not (task_dir / "bench.json").is_file():
        raise FileNotFoundError(f"no task at {task_dir}")
    return load_task(task_dir, benchmark_root=root, repos=load_repos(root))


def _content_digest(root: pathlib.Path, paths: set[pathlib.Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix().encode()
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def load_benchmark(root: pathlib.Path | None = None) -> Benchmark:
    root = _root(root)
    load_repos(root)                 # validates the manifest before anything else
    tasks = tuple(iter_tasks(root))
    if not tasks:
        raise ValueError(f"benchmark has no tasks: {root}")
    task_ids = [task.task_id for task in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError(f"benchmark contains duplicate task IDs: {root}")
    discovered = {path.resolve() for path in root.glob("*/*/bench.json")}
    declared = {(task.dir / "bench.json").resolve() for task in tasks}
    if discovered != declared:
        extra = sorted(str(path) for path in discovered - declared)
        raise ValueError(f"benchmark contains tasks outside configured repositories: {extra[0]}")
    paths = {_inside(root, root / "setup" / "repos.json", "repository manifest")}
    for task in tasks:
        paths.add((task.dir / "bench.json").resolve())
        for rnd in task.rounds:
            paths.update((rnd.requirement, rnd.functions_json, rnd.test, rnd.gold))
    identity = {
        "id": root.name,
        "identity_schema": IDENTITY_SCHEMA,
        "sha256": _content_digest(root, paths),
    }
    return Benchmark(root=root, identity=identity, tasks=tasks)


def identity_for_tasks(tasks) -> dict:
    roots = {pathlib.Path(task.benchmark_root).resolve() for task in tasks}
    if len(roots) != 1:
        raise ValueError("all tasks in a run must come from one benchmark")
    benchmark = load_benchmark(roots.pop())
    for task in tasks:
        try:
            canonical = benchmark.find_task(task.task_id)
        except FileNotFoundError as exc:
            raise ValueError(f"task is absent from resolved benchmark: {task.task_id}") from exc
        if task != canonical:
            raise ValueError(f"task metadata disagrees with resolved benchmark: {task.task_id}")
    return benchmark.identity


def resolve_manifest_benchmark(manifest: dict) -> Benchmark:
    expected = manifest.get("benchmark")
    if expected is None:
        raise ValueError(
            "run manifest declares no benchmark identity; scoring requires a run "
            "produced by this version of the harness"
        )
    if set(expected) != {"id", "identity_schema", "sha256"}:
        raise ValueError("invalid benchmark identity in run manifest")
    if expected["identity_schema"] != IDENTITY_SCHEMA:
        raise ValueError(f"unsupported benchmark identity schema: {expected['identity_schema']!r}")
    root = pathlib.Path(BENCH_ROOT).resolve()
    if root.name == expected["id"]:
        try:
            benchmark = load_benchmark(root)
        except (FileNotFoundError, ValueError, json.JSONDecodeError):
            benchmark = None
        if benchmark is not None and benchmark.identity == expected:
            return benchmark
    raise ValueError(
        f"benchmark {expected['id']}@{expected['sha256'][:12]} is unavailable or has changed; "
        "set EVALKIT_BENCH to the exact package"
    )


def tasks_for_manifest(manifest: dict, benchmark: Benchmark) -> list[Task]:
    task_ids = manifest.get("tasks")
    if not isinstance(task_ids, list) or not task_ids or len(task_ids) != len(set(task_ids)):
        raise ValueError("run manifest must contain a non-empty unique task list")
    return [benchmark.find_task(task_id) for task_id in task_ids]


def _subdirs(path: pathlib.Path, label: str) -> set[str]:
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"{label} is not a regular directory: {path}")
    names = set()
    for item in path.iterdir():
        if item.is_symlink():
            raise ValueError(f"{label} contains a symlink: {item}")
        if item.is_dir():
            names.add(item.name)
    return names


def _reject_symlinks(path: pathlib.Path, label: str) -> None:
    if path.is_symlink():
        raise ValueError(f"{label} is a symlink")
    for item in path.rglob("*"):
        if item.is_symlink():
            raise ValueError(f"{label} contains a symlink: {item}")


def _validate_run_signature(manifest: dict) -> None:
    if "run_signature" not in manifest:
        if "continuation" in manifest:
            raise ValueError("continuation provenance requires a run signature")
        return
    signature = manifest["run_signature"]
    required = {
        "benchmark", "agent", "agent_info", "tasks", "modes", "backend", "scrub",
        "limits", "workspaces",
    }
    if "continuation" in manifest:
        required.add("continuation")
    if not isinstance(signature, dict) or set(signature) != required:
        raise ValueError("invalid run signature")
    for key, value in signature.items():
        if manifest.get(key) != value:
            raise ValueError(f"run manifest field {key!r} disagrees with run_signature")


def inspect_run(run_dir: pathlib.Path) -> RunInspection:
    run_dir = pathlib.Path(run_dir)
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError(f"run has no regular manifest: {run_dir}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("run_id") != run_dir.name:
        raise ValueError("run directory name disagrees with manifest run_id")
    _validate_run_signature(manifest)
    benchmark = resolve_manifest_benchmark(manifest)
    tasks = tuple(tasks_for_manifest(manifest, benchmark))
    raw_modes = manifest.get("modes")
    if not isinstance(raw_modes, list) or not raw_modes or len(raw_modes) != len(set(raw_modes)):
        raise ValueError("run manifest must contain a non-empty unique mode list")
    modes = tuple(raw_modes)
    expected_tasks = {task.task_id for task in tasks}
    actual_tasks = _subdirs(run_dir, "run")
    extra_tasks = actual_tasks - expected_tasks
    if extra_tasks:
        raise ValueError(f"run contains unexpected task directory: {sorted(extra_tasks)[0]}")

    prefixes = {}
    results = {}
    for task in tasks:
        prefixes[task.task_id] = {}
        results[task.task_id] = {}
        task_dir = run_dir / task.task_id
        actual_modes = _subdirs(task_dir, task.task_id) if task_dir.exists() else set()
        extra_modes = actual_modes - set(modes)
        if extra_modes:
            raise ValueError(f"{task.task_id}: unexpected mode directory: {sorted(extra_modes)[0]}")
        for mode in modes:
            results[task.task_id][mode] = {}
            mode_dir = task_dir / mode
            actual_rounds = _subdirs(mode_dir, f"{task.task_id}/{mode}") if mode_dir.exists() else set()
            expected_rounds = {f"round{rnd.number}" for rnd in task.rounds}
            extra_rounds = actual_rounds - expected_rounds
            if extra_rounds:
                raise ValueError(
                    f"{task.task_id}/{mode}: unexpected round directory: {sorted(extra_rounds)[0]}"
                )
            prefix = 0
            missing = False
            for rnd in task.rounds:
                label = f"{task.task_id}/{mode}/round{rnd.number}"
                round_dir = mode_dir / f"round{rnd.number}"
                result_path = round_dir / "result.json"
                if result_path.is_file() and not result_path.is_symlink():
                    if missing:
                        raise ValueError(f"{label}: completed round appears after a missing round")
                    _reject_symlinks(round_dir, label)
                    result = json.loads(result_path.read_text())
                    expected = (task.task_id, task.repo, mode, rnd.number)
                    actual = (
                        result.get("task_id"), result.get("repo"), result.get("mode"),
                        result.get("round"),
                    )
                    if actual != expected:
                        raise ValueError(f"result provenance mismatch at {label}")
                    # The requirement and the submission are digest-checked
                    # unconditionally: these two files are what the metrics are
                    # computed from, so "the bytes on disk are the bytes that
                    # were graded" has to be verifiable after the fact.
                    requirement_path = round_dir / "requirement.md"
                    if requirement_path.is_symlink() or not requirement_path.is_file():
                        raise ValueError(f"{label}: result has no regular requirement.md")
                    requirement_bytes = requirement_path.read_bytes()
                    if result.get("requirement_sha256") != hashlib.sha256(requirement_bytes).hexdigest():
                        raise ValueError(f"{label}: requirement digest mismatch")
                    submitted = result.get("submitted")
                    if not isinstance(submitted, bool):
                        raise ValueError(f"{label}: result must declare boolean submitted")
                    solution = round_dir / "solution.py"
                    if submitted and (solution.is_symlink() or not solution.is_file()):
                        raise ValueError(f"{label}: submitted result has no regular solution.py")
                    if not submitted and solution.exists():
                        raise ValueError(f"{label}: non-submitted result unexpectedly has solution.py")
                    if submitted:
                        if result.get("solution_sha256") != hashlib.sha256(solution.read_bytes()).hexdigest():
                            raise ValueError(f"{label}: solution digest mismatch")
                    elif "solution_sha256" in result:
                        raise ValueError(f"{label}: non-submitted result has a solution digest")
                    prefix = rnd.number
                    results[task.task_id][mode][f"round{rnd.number}"] = result
                    continue
                if result_path.exists():
                    raise ValueError(f"{label}: result.json is not a regular file")
                missing = True
                if round_dir.exists() and rnd.number != prefix + 1:
                    raise ValueError(f"{label}: artifacts appear after a missing round")
            prefixes[task.task_id][mode] = prefix
    return RunInspection(
        manifest=manifest, benchmark=benchmark, tasks=tasks, modes=modes,
        prefixes=prefixes, results=results,
    )


def resolve_complete_run(run_dir: pathlib.Path) -> tuple[dict, Benchmark, list[Task]]:
    inspection = inspect_run(run_dir)
    if not inspection.manifest.get("finished"):
        raise ValueError("run is unfinished; formal reparse and scoring require a complete run")
    if not inspection.complete:
        raise ValueError("run is incomplete; formal reparse and scoring require every declared round")
    return inspection.manifest, inspection.benchmark, list(inspection.tasks)


if __name__ == "__main__":
    import sys

    benchmark = load_benchmark()
    selected = [task for task in benchmark.tasks if not sys.argv[1:] or task.repo in sys.argv[1:]]
    print(f"{len(selected)} tasks  {benchmark.identity}")
    for task in selected:
        targets = [rnd.read_target_counts.get("repo", 0) for rnd in task.rounds]
        print(f"  {task.task_id:28s} rounds={task.n_rounds} "
              f"asserts={sum(rnd.n_asserts for rnd in task.rounds):3d} rt_repo={targets}")
