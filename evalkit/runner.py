"""Run an agent over tasks x modes x rounds, one workspace per (task, mode).

  python -m evalkit.runner --agent gold --tasks seaborn_20260831T150021Z
  python -m evalkit.runner --agent null --repos seaborn
  python -m evalkit.runner --agent mini-swe --repos seaborn --workers 2 --run-id smoke1
  python -m evalkit.runner --backend local --agent gold --repos seaborn

Backends
  docker   one container per (task, mode); isolated, --network none
  local    conda env per repo on the host; no isolation, and one checkout
           per repo means tasks on a repo serialise (see evalkit/local/)

Mode (self_invoking is the benchmark; teacher_forcing is an opt-in control)
  self_invoking     rounds 1..t-1 are whatever the agent wrote (missing if it
                    never submitted). No fail-stop: every round runs and is
                    scored independently (resolved / passed rate in score.py).
  teacher_forcing   opt-in control only (--modes teacher_forcing): gold
                    overwrites rounds 1..t-1. Not run by default.

Per round the protocol is (see README.md "The per-turn protocol"):
  prepare previous rounds -> put requirement.md -> adapter.solve -> read the
  module back from submit_to -> copy test.py in, run it from a temp cwd, remove
  it -> git status snapshot -> write result.json.

Artefacts: runs/<run_id>/<task_id>/<mode>/round<t>/
  solution.py  traj.json (harness-native)  traj.atif.json (interchange)
  read_events.json  test_output.txt  result.json
and runs/<run_id>/eval_results.json (aggregate) + manifest.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback

from . import RUNS_ROOT, bench
from .adapters import make_adapter
from .adapters.base import RoundContext
from .sandbox import DockerSandbox, image_exists, image_for

MODES = ("teacher_forcing", "self_invoking")
BACKENDS = ("docker", "local")


def make_sandbox(backend: str, repo: str, *, scrub: bool = True, label: str = ""):
    """A workspace for one task. Both backends expose the same surface."""
    if backend == "docker":
        return DockerSandbox(image_for(repo, scrub), label=label)
    from .local.sandbox import LocalSandbox
    return LocalSandbox(repo, label=label)


def check_backend_ready(backend: str, repos, scrub: bool = True) -> None:
    """Fail before any agent runs, naming the command that fixes it."""
    for repo in sorted(repos):
        if backend == "docker":
            img = image_for(repo, scrub)
            if not image_exists(img):
                raise SystemExit(f"image {img} not built: evalkit/images/build.sh {repo}")
        else:
            from .local.sandbox import env_ready
            if not env_ready(repo):
                raise SystemExit(f"conda backend not set up for {repo}: "
                                 f"python -m evalkit.local.setup {repo}")


def check_task_commits(tasks) -> None:
    """The tree a task was authored against must be the tree we evaluate on.

    Each bench.json records the commit its expected values were captured at, and
    repos.json says what we actually check out -- but nothing compared the two,
    so a divergence would show up only as puzzling failures, or worse as quietly
    wrong exploration scores: `read_targets` carry (path, start, end), and line
    numbers from another tree point at the wrong code while every test still
    passes.

    This is not hypothetical. sphinx's recorded commit 9a2c3c4a does not exist
    upstream at all (GitHub: "No commit found for SHA"), and was replaced by
    v4.1.0 bdcd1611 after checking that all 38 recorded read_target line ranges
    match it exactly. Had the substitute been a near miss instead, nothing here
    would have said so.
    """
    from .images import gen_install
    bad = {}
    for t in tasks:
        want = getattr(t, "commit", None)
        if not want:
            continue
        try:
            have = gen_install.repo_meta(t.repo)["commit"]
        except SystemExit:
            continue                      # unsupported repo: check_backend_ready reports it
        if want != have:
            bad.setdefault(t.repo, (want, have, []))[2].append(t.task_id)
    if bad:
        lines = [f"  {r}: tasks recorded {w[:12]}, repos.json checks out {h[:12]} "
                 f"({len(ids)} tasks, e.g. {ids[0]})" for r, (w, h, ids) in bad.items()]
        raise SystemExit(
            "task commit does not match the configured checkout:\n" + "\n".join(lines)
            + "\nExpected values and read_target line numbers were captured against the "
              "recorded commit; evaluating another tree scores exploration against the "
              "wrong lines. Reconcile repos.json and the bench.json files before running.")


# step_limit: mini-swe-agent's own SWE-bench config uses 250. 60 was an initial
# guess and proved far too low: measured on a seaborn round 1, the agent spent
# all 60 commands probing repository semantics and never wrote the module, so
# the round yielded no executor signal at all. 120 leaves room to explore and
# still write; wall_time is the real runaway guard.
# cost_limit is inert for gateway models litellm has no prices for (cost reads
# 0.0), so it must not be the only budget.
DEFAULT_LIMITS = {"step_limit": 120, "cost_limit": 5.0, "cmd_timeout": 120, "wall_time": 2400}
RESTORATION_STRATEGY = "target_modules_only"
_LOCK = threading.Lock()


@dataclasses.dataclass(frozen=True)
class ContinuationSeed:
    source_dir: pathlib.Path
    inspection: bench.RunInspection
    provenance: dict


def _log(msg):
    with _LOCK:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


_COST_WARNED = False


def _warn_inert_cost_limit(ar, limits: dict) -> None:
    """Say once, out loud, that cost_limit is not bounding this run.

    litellm prices a call from its model table, and a gateway model is not in
    it -- every round then reports 0.0 and `cost_limit` never trips, while the
    manifest still records the number it was given. Whoever reads that manifest
    later should not have to infer which budget was real. `tokens` is what
    separates "priced at zero" from "no API call to price": gold, null and
    oracle leave it empty, so they never trip this.
    """
    global _COST_WARNED
    with _LOCK:
        if _COST_WARNED or ar.cost_usd > 0 or not ar.tokens:
            return
        _COST_WARNED = True
    _log(f"note: this model reports cost 0.0, so --cost-limit "
         f"({limits.get('cost_limit')}) is inert; the budget that binds a round is "
         f"step_limit={limits.get('step_limit')} and wall_time={limits.get('wall_time')}s")


def _run_dir(run_id: str) -> pathlib.Path:
    if not run_id or pathlib.Path(run_id).name != run_id or run_id in (".", ".."):
        raise SystemExit(f"invalid run ID: {run_id!r}")
    return RUNS_ROOT / run_id


def _write_json(path: pathlib.Path, value) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=1, default=str))
    temporary.replace(path)


def _write_bytes(path: pathlib.Path, content: bytes) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def _committed_round_dirs(run_dir: pathlib.Path, inspection: bench.RunInspection):
    for task in inspection.tasks:
        for mode in inspection.modes:
            prefix = inspection.prefixes[task.task_id][mode]
            for number in range(1, prefix + 1):
                yield run_dir / task.task_id / mode / f"round{number}"


def _artifact_digest(run_dir: pathlib.Path, inspection: bench.RunInspection) -> str:
    digest = hashlib.sha256()
    files = [
        path
        for round_dir in _committed_round_dirs(run_dir, inspection)
        for path in round_dir.rglob("*")
        if path.is_file()
    ]
    for path in sorted(files, key=lambda item: item.relative_to(run_dir).as_posix()):
        relative = path.relative_to(run_dir).as_posix().encode()
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _initialize_continuation(run_dir: pathlib.Path, manifest: dict, seed: ContinuationSeed) -> None:
    if run_dir.exists():
        raise SystemExit(f"continuation target already exists: {run_dir.name}")
    source_manifest = seed.source_dir / "manifest.json"
    if hashlib.sha256(source_manifest.read_bytes()).hexdigest() != seed.provenance["source_manifest_sha256"]:
        raise SystemExit("continuation source manifest changed after validation")
    if _artifact_digest(seed.source_dir, seed.inspection) != seed.provenance["imported_artifacts_sha256"]:
        raise SystemExit("continuation source artifacts changed after validation")
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    temporary = pathlib.Path(tempfile.mkdtemp(prefix=f".{run_dir.name}.", dir=RUNS_ROOT))
    try:
        for source in _committed_round_dirs(seed.source_dir, seed.inspection):
            target = temporary / source.relative_to(seed.source_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, target)
        if hashlib.sha256(source_manifest.read_bytes()).hexdigest() != seed.provenance["source_manifest_sha256"]:
            raise SystemExit("continuation source manifest changed while copying source run")
        if _artifact_digest(seed.source_dir, seed.inspection) != seed.provenance["imported_artifacts_sha256"]:
            raise SystemExit("continuation source artifacts changed while copying source run")
        if _artifact_digest(temporary, seed.inspection) != seed.provenance["imported_artifacts_sha256"]:
            raise SystemExit("continuation artifact digest changed while copying source run")
        _write_json(temporary / "manifest.json", manifest)
        temporary.rename(run_dir)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _run_signature(*, benchmark_identity: dict, agent_spec: str, agent_info: dict,
                   tasks, modes, backend: str, scrub: bool, limits: dict,
                   workspaces: dict, continuation: dict | None = None) -> dict:
    signature = {
        "benchmark": benchmark_identity,
        "agent": agent_spec,
        "agent_info": agent_info,
        "tasks": [task.task_id for task in tasks],
        "modes": list(modes),
        "backend": backend,
        "scrub": scrub,
        "limits": limits,
        "workspaces": workspaces,
    }
    if continuation is not None:
        signature["continuation"] = continuation
    return signature


def run_task(task: bench.Task, mode: str, adapter, run_dir: pathlib.Path, *,
             limits: dict, requirements: dict[int, str], completed_prefix: int = 0,
             existing_results: dict | None = None, scrub: bool = True,
             redo: bool = False, backend: str = "docker",
             continuation: dict | None = None) -> dict:
    """Run only the missing suffix of one task/mode in a reconstructed workspace."""
    tdir = run_dir / task.task_id / mode
    prefix = 0 if redo else completed_prefix
    results = {} if redo else dict(existing_results or {})
    if prefix == task.n_rounds:
        _log(f"{task.task_id}/{mode}: complete, skipping")
        return results
    first_missing = tdir / f"round{prefix + 1}"
    if not redo and first_missing.exists():
        raise ValueError(
            f"{task.task_id}/{mode}/round{prefix + 1} has uncommitted artifacts; "
            "continue into a new run ID"
        )

    tag = f"{task.task_id}/{mode}"
    with make_sandbox(backend, task.repo, scrub=scrub, label=task.task_id[:12]) as sb:
        if mode == "self_invoking" and prefix:
            for prev in task.rounds[:prefix]:
                previous = results[f"round{prev.number}"]
                if previous["submitted"]:
                    solution = tdir / f"round{prev.number}" / "solution.py"
                    sb.put_file(sb.repo_path(prev.submit_to), local_path=solution)
        for rnd in task.rounds:
            t = rnd.number
            if t <= prefix:
                continue
            out = tdir / f"round{t}"
            if redo and out.exists():
                shutil.rmtree(out)
            out.mkdir(parents=True, exist_ok=True)
            requirement_text = requirements[t]
            requirement_bytes = requirement_text.encode("utf-8")
            res = {"round": t, "mode": mode, "task_id": task.task_id, "repo": task.repo,
                   "requirement_sha256": hashlib.sha256(requirement_bytes).hexdigest()}
            if prefix or continuation is not None:
                res["restoration"] = {
                    "strategy": "teacher_forcing_gold" if mode == "teacher_forcing"
                    else RESTORATION_STRATEGY,
                    "restored_prefix": prefix,
                    "source_run_id": continuation["source_run_id"] if continuation else run_dir.name,
                }

            if mode == "teacher_forcing":
                for prev in task.rounds:
                    if prev.number >= t:
                        break
                    sb.put_file(sb.repo_path(prev.submit_to), local_path=prev.gold)

            requirement_path = out / "requirement.md"
            _write_bytes(requirement_path, requirement_bytes)
            req_dst = "/task/requirement.md" if backend == "docker" else str(requirement_path)
            sb.put_file(req_dst, content=requirement_text)

            ctx = RoundContext(
                task_id=task.task_id, repo=task.repo, round_no=t, n_rounds=task.n_rounds,
                requirement_text=requirement_text, submit_to=rnd.submit_to,
                module=rnd.module, functions=rnd.functions, sandbox=sb,
                workdir=sb.workdir, out_dir=out, limits=limits, task=task, round=rnd,
            )
            _log(f"{tag} round {t}: agent {adapter.name} ...")
            t0 = time.time()
            try:
                ar = adapter.solve(ctx)
            except Exception as e:  # noqa: BLE001
                ar = None
                res["error"] = f"{type(e).__name__}: {e}"
                (out / "agent_error.txt").write_text(traceback.format_exc())
                _log(f"{tag} round {t}: agent ERROR {res['error'][:120]}")
            res["agent_wall_time_s"] = round(time.time() - t0, 1)

            src = sb.get_file(sb.repo_path(rnd.submit_to))
            res["submitted"] = src is not None
            if src is not None:
                solution_bytes = src.encode("utf-8")
                _write_bytes(out / "solution.py", solution_bytes)
                res["solution_sha256"] = hashlib.sha256(solution_bytes).hexdigest()
            if ar is not None:
                res.update({"exit_status": ar.exit_status, "steps": ar.steps,
                            "cost_usd": round(ar.cost_usd, 4), "tokens": ar.tokens})
                _warn_inert_cost_limit(ar, limits)
                if ar.error:
                    res["error"] = ar.error
                if ar.raw_trajectory is not None:
                    _write_json(out / "traj.json", ar.raw_trajectory)
                if ar.atif is not None:
                    (out / "traj.atif.json").write_text(ar.atif.dumps())
                _write_json(out / "read_events.json", ar.read_events)

            tr = sb.run_tests(rnd.test, t, timeout=limits.get("test_timeout", 600))
            (out / "test_output.txt").write_text(tr.output)
            res.update({"pass": tr.passed, "n_pass": tr.n_pass, "n_total": tr.n_total,
                        "n_asserts": rnd.n_asserts, "per_case": tr.per_case,
                        "test_rc": tr.rc, "test_timed_out": tr.timed_out})
            res["git_status"] = sb.git_status()
            _write_json(out / "result.json", res)
            results[f"round{t}"] = res
            _log(f"{tag} round {t}: {'PASS' if tr.passed else 'FAIL'} {tr.n_pass}/{tr.n_total}"
                 f"{'' if res['submitted'] else '  (no submission)'}")
    return results


def run(agent_spec: str, tasks: list[bench.Task], modes, run_id: str, *, workers: int = 1,
        limits: dict | None = None, scrub: bool = True, redo: bool = False, adapter_kw=None,
        backend: str = "docker",
        continuation_seed: ContinuationSeed | None = None) -> pathlib.Path:
    if not tasks:
        raise SystemExit("no tasks selected")
    if any(mode not in MODES for mode in modes):
        raise SystemExit(f"unknown mode; choose from {MODES}")
    if redo and continuation_seed is not None:
        raise SystemExit("--redo cannot be combined with --continue-from")
    limits = {**DEFAULT_LIMITS, **(limits or {})}
    run_dir = _run_dir(run_id)
    manifest_path = run_dir / "manifest.json"
    try:
        benchmark_identity = bench.identity_for_tasks(tasks)
    except ValueError as exc:
        raise SystemExit(f"invalid benchmark: {exc}") from exc
    # Decode every requirement up front: a package whose bytes are not UTF-8 must
    # fail before the first API call, not three hours into a run.
    requirements = {}
    for task in tasks:
        requirements[task.task_id] = {}
        for rnd in task.rounds:
            try:
                requirements[task.task_id][rnd.number] = rnd.requirement_text()
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                raise SystemExit(f"{task.task_id}/round{rnd.number}: {exc}") from exc
    repos = {task.repo for task in tasks}
    check_backend_ready(backend, repos, scrub)
    if continuation_seed is None:
        check_task_commits(tasks)
    workspaces = _workspace_ids(backend, repos, scrub)
    if continuation_seed is not None and workspaces != continuation_seed.inspection.manifest.get("workspaces"):
        raise SystemExit("continuation workspace identifiers differ from the source run")
    adapter = make_adapter(agent_spec, **(adapter_kw or {}))
    adapter.preflight()             # credentials and model, once, before any round
    agent_info = adapter.describe()
    if continuation_seed is not None and agent_info != continuation_seed.inspection.manifest.get("agent_info"):
        raise SystemExit("continuation agent configuration differs from the source run")
    continuation = continuation_seed.provenance if continuation_seed is not None else None
    signature = _run_signature(
        benchmark_identity=benchmark_identity,
        agent_spec=agent_spec,
        agent_info=agent_info,
        tasks=tasks,
        modes=modes,
        backend=backend,
        scrub=scrub,
        limits=limits,
        workspaces=workspaces,
        continuation=continuation,
    )
    existed = manifest_path.exists()
    if existed:
        if continuation_seed is not None:
            raise SystemExit(f"continuation target already exists: {run_id}")
        previous = json.loads(manifest_path.read_text())
        if "benchmark" not in previous or "run_signature" not in previous:
            try:
                bench.resolve_manifest_benchmark(previous)
            except ValueError as exc:
                raise SystemExit(f"run {run_id} has invalid legacy provenance: {exc}") from exc
            raise SystemExit(f"run {run_id} predates strict run signatures; use a new run ID with --continue-from")
        if previous["benchmark"] != benchmark_identity or previous["run_signature"] != signature:
            raise SystemExit(f"run {run_id} configuration differs from its manifest; use a new run ID")
        manifest = previous
    else:
        manifest = {
            "run_id": run_id,
            **signature,
            "workers": workers,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "run_signature": signature,
        }
        if continuation_seed is not None:
            _initialize_continuation(run_dir, manifest, continuation_seed)
        else:
            run_dir.mkdir(parents=True, exist_ok=True)
            _write_json(manifest_path, manifest)

    try:
        progress = bench.inspect_run(run_dir)
    except (ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"run {run_id} cannot resume: {exc}") from exc
    if not redo:
        for task in tasks:
            for mode in modes:
                prefix = progress.prefixes[task.task_id][mode]
                first_missing = run_dir / task.task_id / mode / f"round{prefix + 1}"
                if prefix < task.n_rounds and first_missing.exists():
                    raise SystemExit(
                        f"run {run_id} has uncommitted artifacts at "
                        f"{task.task_id}/{mode}/round{prefix + 1}; use --continue-from and a new run ID"
                    )
    if redo and manifest.pop("finished", None) is not None:
        _write_json(manifest_path, manifest)
    if existed and not redo and any(
        0 < progress.prefixes[task.task_id][mode] < task.n_rounds
        for task in tasks for mode in modes
    ):
        manifest.setdefault("resume_events", []).append({
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "strategy": RESTORATION_STRATEGY,
            "prefixes": progress.prefixes,
        })
        _write_json(manifest_path, manifest)

    jobs = [(t, m) for t in tasks for m in modes]
    if len(jobs) > 1 and len({t.repo for t, _ in jobs}) > 1:
        by_repo: dict[str, list] = {}
        for job in jobs:
            by_repo.setdefault(job[0].repo, []).append(job)
        jobs = [by_repo[repo][i]
                for i in range(max(len(items) for items in by_repo.values()))
                for repo in sorted(by_repo) if i < len(by_repo[repo])]
    _log(f"run {run_id}: {len(tasks)} tasks x {list(modes)} = {len(jobs)} workspaces "
         f"({backend}), workers={workers}")
    fatal_errors = {}

    def one(job):
        task, mode = job
        try:
            return task.task_id, mode, run_task(
                task, mode, adapter, run_dir, limits=limits,
                requirements=requirements[task.task_id],
                completed_prefix=progress.prefixes[task.task_id][mode],
                existing_results=progress.results[task.task_id][mode],
                scrub=scrub, redo=redo, backend=backend, continuation=continuation,
            )
        except KeyboardInterrupt:
            raise                       # a deliberate Ctrl-C must still stop the run
        except BaseException as exc:  # noqa: BLE001
            # BaseException, not Exception. The adapters and the local backend
            # signal unrecoverable conditions with SystemExit -- a missing
            # EVAL_API_BASE/EVAL_API_KEY/model in either agent adapter, or a
            # vanished pristine snapshot in local.setup.restore(), which runs at
            # the start of every task. SystemExit is not an Exception, so it used
            # to escape this handler, escape executor.map, and abort run() before
            # it could write `finished`, eval_results.json or the summary: the
            # whole run disappeared with no record of the cause, leaving only the
            # round directories already on disk. Observed once on a long run that
            # stopped at 152 of 275 rounds with no stated reason. Contained here
            # it costs one (task, mode) and the run still produces a resumable
            # prefix and a named reason.
            _log(f"{task.task_id}/{mode}: FATAL {type(exc).__name__}: {exc}")
            return task.task_id, mode, {
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for task_id, mode, result in executor.map(one, jobs):
            if "error" in result and not any(key.startswith("round") for key in result):
                fatal_errors.setdefault(task_id, {})[mode] = result

    try:
        final = bench.inspect_run(run_dir)
    except (ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"run {run_id} produced invalid artifacts: {exc}") from exc
    manifest = final.manifest
    if final.complete:
        manifest.setdefault("finished", time.strftime("%Y-%m-%dT%H:%M:%S"))
    else:
        manifest.pop("finished", None)
    _write_json(manifest_path, manifest)
    aggregate = {"manifest": manifest, "tasks": final.results}
    if fatal_errors:
        aggregate["errors"] = fatal_errors
    _write_json(run_dir / "eval_results.json", aggregate)
    _summary(final.results, modes, tasks)
    _log(f"results: {run_dir / 'eval_results.json'}")
    return run_dir


def continue_run(source_run_id: str, run_id: str, *, workers: int = 1,
                 adapter_kw=None) -> pathlib.Path:
    source_dir = _run_dir(source_run_id)
    target_dir = _run_dir(run_id)
    if source_dir == target_dir:
        raise SystemExit("continuation requires a new run ID")
    if target_dir.exists():
        raise SystemExit(f"continuation target already exists: {run_id}")
    try:
        inspection = bench.inspect_run(source_dir)
    except (ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"invalid continuation source: {exc}") from exc
    if inspection.complete:
        raise SystemExit(f"source run {source_run_id} is already complete")
    if inspection.manifest.get("finished"):
        raise SystemExit("continuation source is marked finished but is incomplete")
    manifest = inspection.manifest
    agent_spec = manifest.get("agent")
    backend = manifest.get("backend")
    scrub = manifest.get("scrub")
    limits = manifest.get("limits")
    if not isinstance(agent_spec, str) or not agent_spec:
        raise SystemExit("continuation source has no agent specification")
    if backend not in BACKENDS or not isinstance(scrub, bool) or not isinstance(limits, dict):
        raise SystemExit("continuation source has invalid backend, scrub, or limits")
    if any(mode not in MODES for mode in inspection.modes):
        raise SystemExit("continuation source has an unsupported mode")
    if not isinstance(manifest.get("agent_info"), dict) or not isinstance(manifest.get("workspaces"), dict):
        raise SystemExit("continuation source lacks agent or workspace provenance")
    source_manifest = source_dir / "manifest.json"
    strategies = {
        mode: "teacher_forcing_gold" if mode == "teacher_forcing" else RESTORATION_STRATEGY
        for mode in inspection.modes
    }
    unique_strategies = set(strategies.values())
    provenance = {
        "schema": 1,
        "source_run_id": source_run_id,
        "source_manifest_sha256": hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
        "source_signed": "run_signature" in manifest,
        "source_benchmark": inspection.benchmark.identity,
        "imported_prefixes": inspection.prefixes,
        "imported_artifacts_sha256": _artifact_digest(source_dir, inspection),
        "restoration": {
            "strategy": unique_strategies.pop() if len(unique_strategies) == 1 else "per_mode",
            "by_mode": strategies,
            "fidelity": "partial",
            "limitation": (
                "Only canonical target modules are reconstructed from saved solutions or gold; "
                "arbitrary edits, deletions, generated files, and other workspace side effects "
                "are not recoverable."
            ),
        },
    }
    seed = ContinuationSeed(source_dir=source_dir, inspection=inspection, provenance=provenance)
    return run(
        agent_spec, list(inspection.tasks), inspection.modes, run_id,
        workers=workers, limits=limits, scrub=scrub, adapter_kw=adapter_kw,
        backend=backend, continuation_seed=seed,
    )


def _workspace_ids(backend: str, repos, scrub: bool) -> dict:
    """What the run actually executed against, recorded so results stay traceable."""
    if backend == "docker":
        return {r: subprocess.run(["docker", "image", "inspect", image_for(r, scrub),
                                   "--format", "{{.Id}}"],
                                  capture_output=True, text=True).stdout.strip()
                for r in sorted(repos)}
    from .local import checkout_dir, manifest_path
    import hashlib
    out = {}
    for r in sorted(repos):
        mp = manifest_path(r)
        digest = hashlib.sha256(mp.read_bytes()).hexdigest()[:16] if mp.exists() else "?"
        out[r] = f"conda:{checkout_dir(r)}@manifest:{digest}"
    return out


def _summary(all_results, modes, tasks=()):
    # n_rounds per task: a task whose last rounds never ran has not "fully
    # passed" however well its recorded rounds went, and after the fatal-error
    # containment above an incomplete task is a normal outcome rather than an
    # impossible one. Counting it as a pass would overstate exactly the runs
    # that need looking at.
    expected = {t.task_id: t.n_rounds for t in tasks}
    for mode in modes:
        rounds_pass, rounds_total, tasks_all, tasks_short = 0, 0, 0, 0
        for task_id, per_mode in all_results.items():
            r = per_mode.get(mode, {})
            rr = [v for k, v in r.items() if k.startswith("round")]
            if not rr:
                continue
            rounds_total += len(rr)
            rounds_pass += sum(1 for v in rr if v.get("pass"))
            complete = len(rr) >= expected.get(task_id, len(rr))
            tasks_short += not complete
            tasks_all += complete and all(v.get("pass") for v in rr)
        _log(f"{mode}: rounds {rounds_pass}/{rounds_total} pass, tasks fully passed "
             f"{tasks_all}/{len(all_results)}"
             + (f", {tasks_short} tasks incomplete" if tasks_short else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", help="gold | null | oracle | mini-swe[:config.yaml]")
    ap.add_argument("--continue-from", metavar="RUN_ID",
                    help="import a validated partial run into a new --run-id and run only missing rounds")
    ap.add_argument("--repos", help="comma list, default all")
    ap.add_argument("--tasks", help="comma list of task ids")
    ap.add_argument("--limit", type=int, default=0, help="first N tasks (after filters)")
    ap.add_argument("--modes",
                    help="self_invoking (default, the benchmark). teacher_forcing is kept only as an "
                         "opt-in control (gold overwrites earlier rounds); it doubles inference cost.")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--backend", choices=BACKENDS,
                    help="docker (containers, isolated) or local (conda envs on the host, "
                         "no isolation -- see evalkit/local/__init__.py)")
    ap.add_argument("--no-scrub", action="store_true", help="use reporeuse:<repo>-noscrub images")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--step-limit", type=int)
    ap.add_argument("--cost-limit", type=float)
    ap.add_argument("--cmd-timeout", type=int)
    args = ap.parse_args()

    if args.continue_from:
        overrides = any((
            args.agent, args.repos, args.tasks, args.limit, args.modes, args.backend,
            args.no_scrub, args.redo, args.step_limit, args.cost_limit, args.cmd_timeout,
        ))
        if overrides:
            sys.exit("--continue-from derives evaluation settings from its source; only --run-id and --workers may vary")
        if not args.run_id:
            sys.exit("--continue-from requires a new --run-id")
        continue_run(args.continue_from, args.run_id, workers=args.workers)
        return
    if not args.agent:
        sys.exit("--agent is required unless --continue-from is used")
    repos = args.repos.split(",") if args.repos else None
    task_ids = set(args.tasks.split(",")) if args.tasks else None
    tasks = list(bench.iter_tasks(repos=repos, task_ids=task_ids))
    if args.limit:
        tasks = tasks[:args.limit]
    if not tasks:
        sys.exit("no tasks selected")
    modes = tuple(m for m in (args.modes or "self_invoking").split(",") if m)
    for mode in modes:
        if mode not in MODES:
            sys.exit(f"unknown mode {mode!r}; choose from {MODES}")
    limits = {key: value for key, value in {
        "step_limit": args.step_limit,
        "cost_limit": args.cost_limit,
        "cmd_timeout": args.cmd_timeout,
    }.items() if value is not None}
    run_id = args.run_id or f"{args.agent.split(':')[0]}_{time.strftime('%Y%m%dT%H%M%S')}"
    run(args.agent, tasks, modes, run_id, workers=args.workers, limits=limits,
        scrub=not args.no_scrub, redo=args.redo, backend=args.backend or "docker")


if __name__ == "__main__":
    main()
