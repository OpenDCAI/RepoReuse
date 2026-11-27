import dataclasses
import hashlib
import json

import pytest

from evalkit import bench, reparse, score


def make_benchmark(tmp_path):
    root = tmp_path / "RepoReuse-test"
    task_dir = root / "mock" / "mock_task"
    (root / "setup").mkdir(parents=True)
    (task_dir / "round1").mkdir(parents=True)
    (task_dir / "gold").mkdir()
    (root / "setup" / "repos.json").write_text(json.dumps({
        "mock": {"commit": "a" * 40, "pkg": "pkg"}
    }))
    requirement = task_dir / "round1" / "requirement.md"
    functions = task_dir / "round1" / "functions.json"
    hidden_test = task_dir / "round1" / "test.py"
    gold = task_dir / "gold" / "round1.py"
    requirement.write_text("# Task\n")
    functions.write_text(json.dumps([{
        "name": "solve", "signature": "def solve()", "returns": "int", "behaviour": "Return one."
    }]))
    hidden_test.write_text("def test_case_01():\n    assert solve() == 1\n")
    gold.write_text("def solve():\n    return 1\n")
    manifest = {
        "task_id": "mock_task",
        "n_rounds": 1,
        "repo": {"name": "mock", "commit": "a" * 40, "pkg": "pkg"},
        "rounds": [{
            "round": 1,
            "requirement": "round1/requirement.md",
            "test": "round1/test.py",
            "functions": ["solve"],
            "function_specs": json.loads(functions.read_text()),
            "asserted_functions": ["solve"],
            "submit_to": "pkg/current.py",
            "module": "pkg.current",
            "gold": "gold/round1.py",
            "gold_sha256": hashlib.sha256(gold.read_bytes()).hexdigest(),
            "n_asserts": 1,
        }],
    }
    (task_dir / "bench.json").write_text(json.dumps(manifest))
    return root


def make_two_round_benchmark(tmp_path):
    root = make_benchmark(tmp_path)
    task_dir = root / "mock" / "mock_task"
    round_dir = task_dir / "round2"
    round_dir.mkdir()
    (round_dir / "requirement.md").write_text("# Task 2\n")
    functions = [{
        "name": "finish", "signature": "def finish()", "returns": "int",
        "behaviour": "Return two.",
    }]
    (round_dir / "functions.json").write_text(json.dumps(functions))
    (round_dir / "test.py").write_text("def test_case_01():\n    assert finish() == 2\n")
    gold = task_dir / "gold" / "round2.py"
    gold.write_text("def finish():\n    return 2\n")
    manifest_path = task_dir / "bench.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["n_rounds"] = 2
    manifest["rounds"].append({
        "round": 2,
        "requirement": "round2/requirement.md",
        "test": "round2/test.py",
        "functions": ["finish"],
        "function_specs": functions,
        "asserted_functions": ["finish"],
        "submit_to": "pkg/finish.py",
        "module": "pkg.finish",
        "gold": "gold/round2.py",
        "gold_sha256": hashlib.sha256(gold.read_bytes()).hexdigest(),
        "n_asserts": 1,
    })
    manifest_path.write_text(json.dumps(manifest))
    return root


def make_complete_run(tmp_path, benchmark):
    run_dir = tmp_path / "complete"
    round_dir = run_dir / "mock_task" / "self_invoking" / "round1"
    round_dir.mkdir(parents=True)
    manifest = {
        "run_id": "complete",
        "benchmark": benchmark.identity,
        "tasks": ["mock_task"],
        "modes": ["self_invoking"],
        "finished": "2026-09-14T00:00:00",
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    requirement = "# Task\n"
    (round_dir / "requirement.md").write_text(requirement)
    (round_dir / "result.json").write_text(json.dumps({
        "task_id": "mock_task",
        "repo": "mock",
        "mode": "self_invoking",
        "round": 1,
        "pass": True,
        "submitted": False,
        "requirement_sha256": hashlib.sha256(requirement.encode()).hexdigest(),
        "n_pass": 1,
        "n_total": 1,
        "per_case": [],
    }))
    return run_dir


def test_benchmark_identity_is_stable_and_content_sensitive(tmp_path):
    root = make_benchmark(tmp_path)
    first = bench.load_benchmark(root)
    second = bench.load_benchmark(root)
    assert first.identity == second.identity
    assert first.identity["id"] == "RepoReuse-test"
    assert first.identity["identity_schema"] == 1
    (root / "mock" / "mock_task" / "round1" / "requirement.md").write_text("# Changed\n")
    assert bench.load_benchmark(root).identity["sha256"] != first.identity["sha256"]


def test_benchmark_rejects_nested_round_directory(tmp_path):
    root = make_benchmark(tmp_path)
    nested = root / "mock" / "mock_task" / "round1" / "round2"
    nested.mkdir()
    with pytest.raises(ValueError, match="misplaced nested round directory"):
        bench.load_benchmark(root)


def test_benchmark_rejects_symlink_escape(tmp_path):
    root = make_benchmark(tmp_path)
    outside = tmp_path / "outside.py"
    outside.write_text("pass\n")
    hidden_test = root / "mock" / "mock_task" / "round1" / "test.py"
    hidden_test.unlink()
    hidden_test.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes benchmark root"):
        bench.load_benchmark(root)


def test_manifest_without_identity_is_rejected(tmp_path, monkeypatch):
    """A run that records no benchmark identity cannot be scored.

    Scoring resolves the package the run was produced against and re-verifies
    its content digest. Without a recorded identity there is nothing to verify,
    so the metrics would silently describe whichever package happens to be on
    disk now.
    """
    monkeypatch.setattr(bench, "BENCH_ROOT", make_benchmark(tmp_path))
    with pytest.raises(ValueError, match="no benchmark identity"):
        bench.resolve_manifest_benchmark({})


def test_manifest_identity_prevents_cross_benchmark_resolution(tmp_path, monkeypatch):
    root = make_benchmark(tmp_path)
    identity = bench.load_benchmark(root).identity
    monkeypatch.setattr(bench, "BENCH_ROOT", root)
    assert bench.resolve_manifest_benchmark({"benchmark": identity}).root == root.resolve()
    changed = dict(identity, sha256="f" * 64)
    with pytest.raises(ValueError, match="unavailable or has changed"):
        bench.resolve_manifest_benchmark({"benchmark": changed})


def test_task_metadata_must_match_the_resolved_benchmark(tmp_path):
    benchmark = bench.load_benchmark(make_benchmark(tmp_path))
    task = dataclasses.replace(benchmark.tasks[0], commit="b" * 40)
    with pytest.raises(ValueError, match="task metadata disagrees"):
        bench.identity_for_tasks([task])


def test_complete_run_requires_finished_and_every_declared_result(tmp_path, monkeypatch):
    root = make_benchmark(tmp_path)
    benchmark = bench.load_benchmark(root)
    monkeypatch.setattr(bench, "BENCH_ROOT", root)
    run_dir = make_complete_run(tmp_path, benchmark)
    manifest, resolved, tasks = bench.resolve_complete_run(run_dir)
    assert manifest["run_id"] == "complete"
    assert resolved.identity == benchmark.identity
    assert [task.task_id for task in tasks] == ["mock_task"]
    del manifest["finished"]
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unfinished"):
        bench.resolve_complete_run(run_dir)


def test_score_and_reparse_use_manifest_benchmark(tmp_path, monkeypatch):
    root = make_benchmark(tmp_path)
    benchmark = bench.load_benchmark(root)
    monkeypatch.setattr(bench, "BENCH_ROOT", root)
    run_dir = make_complete_run(tmp_path, benchmark)
    metrics = score.score_run(run_dir)
    assert metrics["benchmark"] == benchmark.identity
    assert metrics["modes"]["self_invoking"]["n_rounds"] == 1
    assert reparse.reparse_run(run_dir, dry_run=True)["no_traj"] == 1


def test_partial_run_is_not_scored_or_written(tmp_path, monkeypatch):
    root = make_benchmark(tmp_path)
    benchmark = bench.load_benchmark(root)
    monkeypatch.setattr(bench, "BENCH_ROOT", root)
    run_dir = make_complete_run(tmp_path, benchmark)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["finished"]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unfinished"):
        score.score_run(run_dir)
    assert not (run_dir / "metrics.json").exists()


def _make_partial_run(tmp_path, benchmark):
    run_dir = tmp_path / "partial"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(json.dumps({
        "run_id": "partial",
        "benchmark": benchmark.identity,
        "tasks": ["mock_task"],
        "modes": ["self_invoking"],
    }))
    return run_dir


def _write_result(run_dir, round_no, *, submitted=False, **changes):
    round_dir = run_dir / "mock_task" / "self_invoking" / f"round{round_no}"
    round_dir.mkdir(parents=True)
    requirement = f"# Task round {round_no}\n"
    (round_dir / "requirement.md").write_text(requirement)
    result = {
        "task_id": "mock_task",
        "repo": "mock",
        "mode": "self_invoking",
        "round": round_no,
        "submitted": submitted,
        "requirement_sha256": hashlib.sha256(requirement.encode()).hexdigest(),
    }
    result.update(changes)
    (round_dir / "result.json").write_text(json.dumps(result))
    return round_dir


def test_partial_inspection_rejects_completed_round_after_gap(tmp_path, monkeypatch):
    root = make_two_round_benchmark(tmp_path)
    benchmark = bench.load_benchmark(root)
    monkeypatch.setattr(bench, "BENCH_ROOT", root)
    run_dir = _make_partial_run(tmp_path, benchmark)
    _write_result(run_dir, 2)

    with pytest.raises(ValueError, match="completed round appears after a missing round"):
        bench.inspect_run(run_dir)


def test_partial_inspection_rejects_artifacts_after_gap(tmp_path, monkeypatch):
    root = make_two_round_benchmark(tmp_path)
    benchmark = bench.load_benchmark(root)
    monkeypatch.setattr(bench, "BENCH_ROOT", root)
    run_dir = _make_partial_run(tmp_path, benchmark)
    abandoned = run_dir / "mock_task" / "self_invoking" / "round2"
    abandoned.mkdir(parents=True)
    (abandoned / "agent_error.txt").write_text("interrupted")

    with pytest.raises(ValueError, match="artifacts appear after a missing round"):
        bench.inspect_run(run_dir)


def test_partial_inspection_rejects_bad_provenance_and_missing_solution(tmp_path, monkeypatch):
    root = make_benchmark(tmp_path)
    benchmark = bench.load_benchmark(root)
    monkeypatch.setattr(bench, "BENCH_ROOT", root)
    run_dir = _make_partial_run(tmp_path, benchmark)
    round_dir = _write_result(run_dir, 1, mode="teacher_forcing")
    with pytest.raises(ValueError, match="result provenance mismatch"):
        bench.inspect_run(run_dir)

    result_path = round_dir / "result.json"
    result = json.loads(result_path.read_text())
    result["mode"] = "self_invoking"
    result["submitted"] = True
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="has no regular solution.py"):
        bench.inspect_run(run_dir)


def test_partial_inspection_rejects_symlinks_and_unknown_directories(tmp_path, monkeypatch):
    root = make_benchmark(tmp_path)
    benchmark = bench.load_benchmark(root)
    monkeypatch.setattr(bench, "BENCH_ROOT", root)
    run_dir = _make_partial_run(tmp_path, benchmark)
    round_dir = _write_result(run_dir, 1, submitted=True)
    outside = tmp_path / "outside.py"
    outside.write_text("pass\n")
    (round_dir / "solution.py").symlink_to(outside)
    with pytest.raises(ValueError, match="contains a symlink"):
        bench.inspect_run(run_dir)

    (round_dir / "solution.py").unlink()
    (round_dir / "solution.py").write_text("pass\n")
    (run_dir / "unknown_task").mkdir()
    with pytest.raises(ValueError, match="unexpected task directory"):
        bench.inspect_run(run_dir)


def test_score_preserves_continuation_provenance(tmp_path, monkeypatch):
    root = make_benchmark(tmp_path)
    benchmark = bench.load_benchmark(root)
    monkeypatch.setattr(bench, "BENCH_ROOT", root)
    run_dir = make_complete_run(tmp_path, benchmark)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update({
        "agent": "fake",
        "agent_info": {"adapter": "fake"},
        "backend": "docker",
        "scrub": True,
        "limits": {},
        "workspaces": {"mock": "image:1"},
        "continuation": {
            "source_run_id": "source",
            "restoration": {"strategy": "target_modules_only", "fidelity": "partial"},
        },
    })
    manifest["run_signature"] = {
        key: manifest[key] for key in (
            "benchmark", "agent", "agent_info", "tasks", "modes", "backend", "scrub",
            "limits", "workspaces", "continuation",
        )
    }
    manifest_path.write_text(json.dumps(manifest))

    metrics = score.score_run(run_dir)

    assert metrics["continuation"] == manifest["continuation"]
    assert json.loads((run_dir / "metrics.json").read_text())["continuation"] == manifest["continuation"]


def test_partial_or_null_run_signature_is_rejected(tmp_path, monkeypatch):
    root = make_benchmark(tmp_path)
    benchmark = bench.load_benchmark(root)
    monkeypatch.setattr(bench, "BENCH_ROOT", root)
    run_dir = make_complete_run(tmp_path, benchmark)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["continuation"] = {"source_run_id": "unsigned"}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="continuation provenance requires a run signature"):
        bench.inspect_run(run_dir)
    del manifest["continuation"]

    for signature in (None, {}, {"benchmark": benchmark.identity}):
        manifest["run_signature"] = signature
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="invalid run signature"):
            bench.inspect_run(run_dir)
