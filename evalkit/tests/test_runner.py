import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from evalkit import bench, runner
from evalkit.adapters import cli, mini_swe
from evalkit.adapters.base import AgentResult



NOTE = (
    "## Note\n\nThe repository already provides `first`, `second`, `third` "
    "in `pkg.previous`. You are encouraged to reuse them.\n"
)
L3_NOTE = (
    "## Note\n\n"
    "The repository already contains modules you implemented in earlier rounds. "
    "You are encouraged to reuse them:\n\n"
    "- Round 1 — `pkg.previous`: `first`, `second`, `third`\n"
    "- Round 2 — `pkg.middle`: `fourth`, `fifth`\n"
)
PREFIX = (
    "# Round 2\n\n## Where to write it\n\n"
    "Create `pkg/current.py`, imported as `pkg.current`.\n\n"
    "## Required functions\n\n`def solve(value)`\nReturns: pkg.Value\n\n"
)
TEST_BENCHMARK = {
    "id": "test-benchmark",
    "identity_schema": 1,
    "sha256": "0" * 64,
}


def test_mini_swe_trajectory_scrubbing_removes_credentials(tmp_path):
    secret = "secret-value-never-persist"
    value = {
        "info": {
            "api_key": secret,
            "Authorization": f"Bearer {secret}",
            "usage": {"prompt_tokens": 12},
            "message": f"prefix {secret} suffix",
        },
    }
    scrubbed = mini_swe._scrub_credentials(value, (secret,))
    serialized = json.dumps(scrubbed)
    assert secret not in serialized
    assert "api_key" not in scrubbed["info"]
    assert "Authorization" not in scrubbed["info"]
    assert scrubbed["info"]["usage"]["prompt_tokens"] == 12

    live_path = tmp_path / "traj_live.json"
    live_path.write_text(json.dumps(value))
    mini_swe._scrub_live_trajectory(live_path, (secret,))
    assert secret not in live_path.read_text()
    assert "api_key" not in json.loads(live_path.read_text())["info"]


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    hidden_test = tmp_path / "hidden_test.py"
    requirement1 = tmp_path / "requirement1.md"
    requirement2 = tmp_path / "requirement2.md"
    requirement1.write_bytes(PREFIX.encode("utf-8"))
    requirement2.write_bytes((PREFIX + NOTE).encode("utf-8"))
    previous = SimpleNamespace(
        number=1, requirement=requirement1, requirement_text=lambda: PREFIX,
        submit_to="pkg/previous.py", module="pkg.previous",
        functions=("first", "second", "third"),
        function_specs=tuple({
            "name": name, "signature": f"def {name}(value)", "returns": f"{name} result",
            "behaviour": f"Compute {name}.",
        } for name in ("first", "second", "third")),
        test=hidden_test, n_asserts=1, gold=tmp_path / "gold1.py",
    )
    current = SimpleNamespace(
        number=2, requirement=requirement2, requirement_text=lambda: PREFIX + NOTE,
        submit_to="pkg/current.py", module="pkg.current", functions=("solve",),
        function_specs=({
            "name": "solve", "signature": "def solve(value)", "returns": "solution",
            "behaviour": "Solve the current requirement.",
        },),
        test=hidden_test, n_asserts=1, gold=tmp_path / "gold2.py",
    )
    task = SimpleNamespace(
        task_id="mock_task", repo="mock", n_rounds=2, rounds=(previous, current)
    )
    sandbox = MagicMock()
    sandbox.__enter__.return_value = sandbox
    sandbox.workdir = str(tmp_path / "workspace")
    sandbox.repo_path.side_effect = lambda rel: f"{sandbox.workdir}/{rel}"
    sandbox.get_file.return_value = "def solve(value):\n    return value\n"
    sandbox.git_status.return_value = ""
    sandbox.run_tests.return_value = SimpleNamespace(
        output="PASSED", passed=True, n_pass=1, n_total=1,
        per_case=[], rc=0, timed_out=False,
    )
    adapter = MagicMock()
    adapter.name = "fake"
    adapter.describe.return_value = {"adapter": "fake"}
    adapter.solve.return_value = AgentResult(submitted=True, exit_status="Submitted")
    benchmark = SimpleNamespace(
        identity=TEST_BENCHMARK,
        tasks=(task,),
        find_task=lambda task_id: task if task_id == task.task_id else None,
    )
    monkeypatch.setattr(runner, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(runner.bench, "identity_for_tasks", lambda tasks: TEST_BENCHMARK)
    monkeypatch.setattr(runner.bench, "resolve_manifest_benchmark", lambda manifest: benchmark)
    monkeypatch.setattr(runner, "make_sandbox", lambda *args, **kwargs: sandbox)
    monkeypatch.setattr(runner, "make_adapter", lambda *args, **kwargs: adapter)
    monkeypatch.setattr(runner, "check_backend_ready", lambda *args: None)
    monkeypatch.setattr(runner, "check_task_commits", lambda *args: None)
    monkeypatch.setattr(runner, "_workspace_ids", lambda *args: {})
    return task, sandbox, adapter


@pytest.mark.parametrize("backend", runner.BACKENDS)
def test_saved_requirement_equals_adapter_input(fake_run, backend):
    """What is saved, what the agent saw, and the recorded digest must agree.

    The requirement is delivered to the agent verbatim from the package; the
    saved copy and its digest are what the metrics are later attributed to, so
    a divergence between the three would be unauditable.
    """
    task, sandbox, adapter = fake_run
    run_dir = runner.run(
        "fake", [task], ("self_invoking",), "experiment", backend=backend,
    )
    ctx = adapter.solve.call_args_list[-1].args[0]
    expected = PREFIX + NOTE
    req_path = (
        "/task/requirement.md" if backend == "docker"
        else str(ctx.out_dir / "requirement.md")
    )
    assert sandbox.put_file.call_args_list[-1].args == (req_path,)
    assert sandbox.put_file.call_args_list[-1].kwargs == {"content": expected}
    assert ctx.requirement_text == expected
    assert ctx.task is task and ctx.round is task.rounds[1]
    assert (ctx.submit_to, ctx.module, ctx.functions) == (
        "pkg/current.py", "pkg.current", ("solve",)
    )
    assert (ctx.out_dir / "requirement.md").read_text() == expected
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["benchmark"] == TEST_BENCHMARK
    result = json.loads((ctx.out_dir / "result.json").read_text())
    assert result["requirement_sha256"] == hashlib.sha256(expected.encode()).hexdigest()
    assert result["submitted"] is True


@pytest.mark.parametrize("redo", [False, True])
def test_legacy_run_id_cannot_be_resumed_or_rewritten(fake_run, tmp_path, redo):
    task, sandbox, adapter = fake_run
    run_dir = tmp_path / "existing"
    run_dir.mkdir()
    manifest = run_dir / "manifest.json"
    original = json.dumps({"agent": "fake", "modes": ["self_invoking"]})
    manifest.write_text(original)
    with pytest.raises(SystemExit, match="use a new run ID"):
        runner.run("fake", [task], ("self_invoking",), "existing", redo=redo)
    assert manifest.read_text() == original
    adapter.solve.assert_not_called()
    sandbox.__enter__.assert_not_called()


def test_matching_signature_can_resume_without_new_agent_calls(fake_run):
    task, sandbox, adapter = fake_run
    for _ in range(2):
        runner.run("fake", [task], ("self_invoking",), "resume")
    assert adapter.solve.call_count == 2
    assert sandbox.__enter__.call_count == 1


@pytest.mark.parametrize("redo", [False, True])
def test_signature_mismatch_fails_before_agent_or_manifest_write(fake_run, tmp_path, redo):
    task, sandbox, adapter = fake_run
    runner.run("fake", [task], ("self_invoking",), "mismatch")
    manifest_path = tmp_path / "mismatch" / "manifest.json"
    original = manifest_path.read_text()
    adapter.reset_mock()
    sandbox.reset_mock()
    with pytest.raises(SystemExit, match="configuration differs.*use a new run ID"):
        runner.run("fake", [task], ("teacher_forcing",), "mismatch", redo=redo)
    assert manifest_path.read_text() == original
    adapter.solve.assert_not_called()
    sandbox.__enter__.assert_not_called()


def test_signature_covers_all_immutable_run_inputs():
    task = SimpleNamespace(task_id="task")
    values = {
        "benchmark_identity": TEST_BENCHMARK,
        "agent_spec": "fake:model",
        "agent_info": {"adapter": "fake", "model": "model"},
        "tasks": [task],
        "modes": ("self_invoking",),
        "backend": "docker",
        "scrub": True,
        "limits": dict(runner.DEFAULT_LIMITS),
        "workspaces": {"mock": "image:1"},
    }
    original = runner._run_signature(**values)
    changes = {
        "benchmark_identity": dict(TEST_BENCHMARK, sha256="1" * 64),
        "agent_spec": "other:model",
        "agent_info": {"adapter": "fake", "model": "other"},
        "tasks": [SimpleNamespace(task_id="other")],
        "modes": ("teacher_forcing",),
        "backend": "local",
        "scrub": False,
        "limits": {**runner.DEFAULT_LIMITS, "step_limit": 1},
        "workspaces": {"mock": "image:2"},
    }
    for key, changed in changes.items():
        assert runner._run_signature(**{**values, key: changed}) != original


def test_all_prompts_validated_before_any_agent_runs(fake_run, tmp_path):
    """An unreadable requirement must fail before the first API call.

    Discovering it mid-run would waste every round already paid for and leave a
    partial run behind.
    """
    def unreadable():
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    task, sandbox, adapter = fake_run
    bad_round = SimpleNamespace(
        number=3, requirement_text=unreadable,
        submit_to="pkg/bad.py", module="pkg.bad", functions=("bad",),
    )
    task.rounds = (*task.rounds, bad_round)
    with pytest.raises(SystemExit, match="mock_task/round3"):
        runner.run("fake", [task], ("self_invoking",), "invalid")
    adapter.solve.assert_not_called()
    sandbox.__enter__.assert_not_called()
    assert not (tmp_path / "invalid").exists()


def _make_partial(run_dir):
    shutil.rmtree(run_dir / "mock_task" / "self_invoking" / "round2")
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("finished")
    manifest_path.write_text(json.dumps(manifest, indent=1))


def _tree_digest(path):
    digest = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        if item.is_file():
            digest.update(item.relative_to(path).as_posix().encode())
            digest.update(item.read_bytes())
    return digest.hexdigest()


def test_signed_run_resumes_only_missing_suffix_and_restores_solution(fake_run):
    task, sandbox, adapter = fake_run
    run_dir = runner.run("fake", [task], ("self_invoking",), "partial")
    round1 = run_dir / task.task_id / "self_invoking" / "round1"
    original = _tree_digest(round1)
    _make_partial(run_dir)
    adapter.reset_mock()
    sandbox.reset_mock()

    runner.run("fake", [task], ("self_invoking",), "partial")

    assert adapter.solve.call_count == 1
    assert adapter.solve.call_args.args[0].round_no == 2
    assert sandbox.put_file.call_args_list[0].kwargs == {"local_path": round1 / "solution.py"}
    assert _tree_digest(round1) == original
    result = json.loads((run_dir / task.task_id / "self_invoking" / "round2" / "result.json").read_text())
    assert result["restoration"] == {
        "strategy": "target_modules_only",
        "restored_prefix": 1,
        "source_run_id": "partial",
    }


def test_teacher_forcing_resume_restores_gold_not_saved_solution(fake_run):
    task, sandbox, adapter = fake_run
    run_dir = runner.run("fake", [task], ("teacher_forcing",), "teacher")
    mode_dir = run_dir / task.task_id / "teacher_forcing"
    shutil.rmtree(mode_dir / "round2")
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("finished")
    manifest_path.write_text(json.dumps(manifest, indent=1))
    adapter.reset_mock()
    sandbox.reset_mock()

    runner.run("fake", [task], ("teacher_forcing",), "teacher")

    local_paths = [call.kwargs["local_path"] for call in sandbox.put_file.call_args_list
                   if "local_path" in call.kwargs]
    assert local_paths == [task.rounds[0].gold]
    assert adapter.solve.call_count == 1


def test_teacher_forcing_continuation_records_gold_strategy(fake_run):
    task, _, _ = fake_run
    source = runner.run("fake", [task], ("teacher_forcing",), "teacher_source")
    mode_dir = source / task.task_id / "teacher_forcing"
    shutil.rmtree(mode_dir / "round2")
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("finished")
    manifest_path.write_text(json.dumps(manifest, indent=1))

    target = runner.continue_run("teacher_source", "teacher_target")

    restoration = json.loads((target / "manifest.json").read_text())["continuation"]["restoration"]
    assert restoration["strategy"] == "teacher_forcing_gold"
    assert restoration["by_mode"] == {"teacher_forcing": "teacher_forcing_gold"}


def test_legacy_continuation_copies_prefix_without_mutating_source(fake_run):
    task, sandbox, adapter = fake_run
    source = runner.run("fake", [task], ("self_invoking",), "legacy_source")
    _make_partial(source)
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("benchmark")
    manifest.pop("run_signature")
    manifest_path.write_text(json.dumps(manifest, indent=1))
    source_digest = _tree_digest(source)
    imported_result = (source / task.task_id / "self_invoking" / "round1" / "result.json").read_bytes()
    adapter.reset_mock()
    sandbox.reset_mock()

    target = runner.continue_run("legacy_source", "continued")

    assert _tree_digest(source) == source_digest
    assert (target / task.task_id / "self_invoking" / "round1" / "result.json").read_bytes() == imported_result
    assert adapter.solve.call_count == 1
    target_manifest = json.loads((target / "manifest.json").read_text())
    assert target_manifest["finished"]
    assert target_manifest["continuation"]["source_run_id"] == "legacy_source"
    assert target_manifest["continuation"]["source_signed"] is False
    assert target_manifest["continuation"]["restoration"]["strategy"] == "target_modules_only"
    assert target_manifest["run_signature"]["continuation"] == target_manifest["continuation"]
    aggregate = json.loads((target / "eval_results.json").read_text())
    combined = aggregate["tasks"][task.task_id]["self_invoking"]
    assert combined["round1"] == json.loads(imported_result)
    assert set(combined) == {"round1", "round2"}


def test_continuation_rejects_workspace_drift_before_creating_target(fake_run):
    task, _, adapter = fake_run
    source = runner.run("fake", [task], ("self_invoking",), "workspace_source")
    _make_partial(source)
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["workspaces"] = {"mock": "different"}
    manifest["run_signature"]["workspaces"] = manifest["workspaces"]
    manifest_path.write_text(json.dumps(manifest, indent=1))
    adapter.reset_mock()

    with pytest.raises(SystemExit, match="workspace identifiers differ"):
        runner.continue_run("workspace_source", "workspace_target")
    assert not (source.parent / "workspace_target").exists()
    adapter.solve.assert_not_called()


def test_outer_failure_leaves_run_unfinished(fake_run):
    task, sandbox, _ = fake_run
    sandbox.run_tests.side_effect = RuntimeError("grader unavailable")

    run_dir = runner.run("fake", [task], ("self_invoking",), "failed")

    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert "finished" not in manifest
    aggregate = json.loads((run_dir / "eval_results.json").read_text())
    assert aggregate["errors"][task.task_id]["self_invoking"]["error"] == "RuntimeError: grader unavailable"


def test_non_submitted_prefix_does_not_restore_a_module(fake_run):
    task, sandbox, adapter = fake_run
    run_dir = runner.run("fake", [task], ("self_invoking",), "not_submitted")
    round1 = run_dir / task.task_id / "self_invoking" / "round1"
    result_path = round1 / "result.json"
    result = json.loads(result_path.read_text())
    result["submitted"] = False
    result.pop("solution_sha256")           # the runner never records one without a submission
    result_path.write_text(json.dumps(result, indent=1))
    (round1 / "solution.py").unlink()
    _make_partial(run_dir)
    adapter.reset_mock()
    sandbox.reset_mock()

    runner.run("fake", [task], ("self_invoking",), "not_submitted")

    assert adapter.solve.call_count == 1
    assert not any("local_path" in call.kwargs for call in sandbox.put_file.call_args_list)


def test_continuation_rejects_existing_target(fake_run):
    task, _, adapter = fake_run
    source = runner.run("fake", [task], ("self_invoking",), "target_source")
    _make_partial(source)
    target = source.parent / "occupied"
    target.mkdir()
    adapter.reset_mock()

    with pytest.raises(SystemExit, match="target already exists"):
        runner.continue_run("target_source", "occupied")
    adapter.solve.assert_not_called()


def test_continuation_rejects_adapter_drift_before_creating_target(fake_run):
    task, _, adapter = fake_run
    source = runner.run("fake", [task], ("self_invoking",), "adapter_source")
    _make_partial(source)
    adapter.describe.return_value = {"adapter": "fake", "model": "changed"}
    adapter.reset_mock()

    with pytest.raises(SystemExit, match="agent configuration differs"):
        runner.continue_run("adapter_source", "adapter_target")
    assert not (source.parent / "adapter_target").exists()
    adapter.solve.assert_not_called()


def test_systemexit_in_one_round_does_not_abort_the_whole_run(fake_run):
    """A fatal adapter condition costs one (task, mode), not the run.

    The adapters raise SystemExit for a missing gateway URL, key or model, and
    local.setup.restore() raises it when the pristine snapshot is gone -- and
    SystemExit is a BaseException, so `except Exception` never caught it. It
    escaped executor.map and killed run() before `finished`, eval_results.json
    or the summary were written: the run vanished leaving only whatever round
    directories happened to be on disk. Observed once on a long run that
    stopped at 152 of 275 rounds with no recorded cause.
    """
    task, sandbox, adapter = fake_run
    adapter.solve.side_effect = [
        AgentResult(submitted=True, exit_status="Submitted"),
        SystemExit("opencode needs EVAL_API_BASE"),
    ]

    run_dir = runner.run("fake", [task], ("self_invoking",), "fatal")

    aggregate = json.loads((run_dir / "eval_results.json").read_text())
    assert aggregate["errors"]["mock_task"]["self_invoking"]["error"] == (
        "SystemExit: opencode needs EVAL_API_BASE")
    assert "finished" not in aggregate["manifest"]           # incomplete, and says so
    assert (run_dir / "mock_task/self_invoking/round1/result.json").exists()
    assert not (run_dir / "mock_task/self_invoking/round2/result.json").exists()
    # the committed prefix is exactly what --continue-from can resume from, and
    # round2's half-written directory is what makes an in-place resume refuse
    assert bench.inspect_run(run_dir).prefixes["mock_task"]["self_invoking"] == 1
    with pytest.raises(SystemExit, match="uncommitted artifacts"):
        runner.run("fake", [task], ("self_invoking",), "fatal")


def test_keyboard_interrupt_still_stops_the_run(fake_run):
    task, sandbox, adapter = fake_run
    adapter.solve.side_effect = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        runner.run("fake", [task], ("self_invoking",), "interrupted")


def test_preflight_runs_before_any_workspace(fake_run, tmp_path):
    task, sandbox, adapter = fake_run
    adapter.preflight.side_effect = SystemExit("opencode needs EVAL_API_KEY")
    with pytest.raises(SystemExit, match="EVAL_API_KEY"):
        runner.run("fake", [task], ("self_invoking",), "unconfigured")
    adapter.solve.assert_not_called()
    sandbox.__enter__.assert_not_called()
    assert not (tmp_path / "unconfigured").exists()


@pytest.mark.skipif(os.name != "posix", reason="process groups require POSIX")
def test_cli_reaps_descendants_on_a_normal_exit(tmp_path):
    """The harness exiting does not mean the agent's background commands did.

    An external CLI exits as soon as its own work is done; anything the agent
    backgrounded outlives the round. Over hundreds of rounds on a shared
    machine those accumulate, so the group is killed on every exit path, not
    only on timeout.
    """
    survived = tmp_path / "survived"
    child = (
        "import pathlib, time; time.sleep(1); "
        f"pathlib.Path({str(survived)!r}).write_text('survived')"
    )
    parent = f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child!r}])"

    rc = cli.run_cli([sys.executable, "-c", parent], cwd=tmp_path,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     env=os.environ.copy(), timeout=30)

    assert rc == 0                      # the harness itself finished normally
    time.sleep(1.4)
    assert not survived.exists()
