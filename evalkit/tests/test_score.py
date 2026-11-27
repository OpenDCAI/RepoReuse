import json
from types import SimpleNamespace

import pytest

from evalkit import score

from .conftest import requires_bench


@pytest.fixture
def round_case(tmp_path, monkeypatch):
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "core.py").write_text("def needed(value):\n    return value\n")
    tests = tmp_path / "test.py"
    tests.write_text("def test_case_01():\n    assert solve() == 1\n")
    self_target = {"symbol": "prior", "origin": "self", "prev_round": 1}
    evidence = {"symbol": "needed", "path": "pkg/core.py", "start": 1, "end": 2}
    rnd = SimpleNamespace(
        number=2, module="pkg.current", submit_to="pkg/current.py", functions=("solve",),
        evidence_referenced=("needed", "prior"),
        reuses_prev=("prior",), repo_read_targets=lambda: [evidence],
        self_read_targets=lambda: [self_target], test=tests,
        gold_source=lambda: "from pkg.previous import prior\ndef solve():\n    return prior()\n",
    )
    prev = SimpleNamespace(
        number=1, module="pkg.previous", submit_to="pkg/previous.py", functions=("prior",),
        gold_source=lambda: "def prior():\n    return 1\n",
    )
    task = SimpleNamespace(pkg="pkg", repo="mock", rounds=(prev, rnd),
                           round=lambda t: next(r for r in task.rounds if r.number == t))
    monkeypatch.setattr(score.tree_cache, "tree_path", lambda repo: tests)
    monkeypatch.setattr(score.tree_cache, "checkout_dir", lambda repo: tmp_path)

    def resolve(repo, symbols):
        assert list(symbols) == ["needed"]
        return [evidence]

    monkeypatch.setattr(score.tree_cache, "resolve", resolve)
    output = tmp_path / "round2"
    output.mkdir()
    (output / "result.json").write_text(json.dumps({
        "pass": True, "submitted": True, "n_pass": 1, "n_total": 1,
        "per_case": [{"test": "test_case_01", "status": "PASSED"}],
    }))
    state = {"seen": set(), "installed": {1: "def prior():\n    return 1\n"}}
    return task, output, state


def test_grounding_and_self_denominator_are_separate(round_case):
    task, output, state = round_case
    (output / "solution.py").write_text(
        "from pkg.core import needed as helper\n"
        "from pkg.previous import prior as earlier\n"
        "def solve():\n    return helper(earlier())\n")
    (output / "read_events.json").write_text(json.dumps([
        {"channel": "view", "path": "pkg/core.py", "start": 2, "end": 2}]))
    result = score.score_round(task, "self_invoking", 2, output, state)
    executor = result["executor"]
    assert executor["reuse_repo"] == 1
    assert executor["reuse_self"] == 1
    assert executor["reused_self"] == ["pkg.previous.prior"]
    assert executor["grounded_reuse_repo"] == 1
    assert executor["reuse_grounding"] == 1
    assert executor["reuse_read_coverage"] == 0.5
    assert executor["unread_reuse_rate"] == 0
    assert executor["attribution"] == [{
        "symbol": "needed", "qualified_name": "pkg.core.needed",
        "path": "pkg/core.py", "start": 1, "end": 2,
        "read": True, "read_coverage": 0.5, "reused": True,
    }]
    assert result["explorer"]["recall_repo"] == 1
    assert result["explorer"]["recall_repo_line_coverage"] == 0.5
    assert result["explorer"]["target_reads"]["repo"][0]["read"] is True
    assert result["test_pass_rate"] == 1


@pytest.mark.parametrize("read_events", [None, []], ids=["missing", "recorded-empty"])
def test_missing_reads_are_not_equivalent_to_recorded_no_reads(round_case, read_events):
    task, output, state = round_case
    (output / "solution.py").write_text(
        "from pkg.core import needed\ndef solve():\n    return needed(1)\n")
    if read_events is not None:
        (output / "read_events.json").write_text(json.dumps(read_events))
    else:
        (output / "traj.json").write_text("{}")
    result = score.score_round(task, "self_invoking", 2, output, state)
    executor = result["executor"]
    if read_events is None:
        assert result["explorer"]["recall_repo"] is None
        assert result["explorer"]["recall_repo_line_coverage"] is None
        assert executor["reuse_grounding"] is None
        assert executor["unread_reuse_rate"] is None
        assert executor["grounding_observed_fraction"] == 0
        assert executor["attribution"][0]["read"] is None
    else:
        assert result["explorer"]["recall_repo"] == 0
        assert result["explorer"]["recall_repo_line_coverage"] == 0
        assert executor["reuse_grounding"] == 0
        assert executor["unread_reuse_rate"] == 1
        assert executor["grounding_observed_fraction"] == 1
        assert executor["attribution"][0]["read"] is False


def test_import_only_has_no_reuse_and_undefined_conditional_grounding(round_case):
    task, output, state = round_case
    (output / "solution.py").write_text(
        "from pkg.core import needed\nfrom pkg.previous import prior\n"
        "def solve():\n    return 1\n")
    (output / "read_events.json").write_text("[]")
    executor = score.score_round(task, "self_invoking", 2, output, state)["executor"]
    assert executor["reuse_repo"] == executor["reuse_self"] == 0
    assert executor["reuse_grounding"] is None
    assert executor["grounded_reuse_repo"] == 0
    assert executor["unknown_repo"] == []


def test_syntax_error_is_unresolved_and_does_not_crash_scoring(round_case):
    task, output, state = round_case
    (output / "solution.py").write_text("def solve(:\n")
    (output / "read_events.json").write_text("[]")
    result = score.score_round(task, "self_invoking", 2, output, state)
    executor = result["executor"]
    assert executor["reuse_repo"] == 0
    assert executor["reuse_repo_unknown_rate"] == 1
    assert executor["reuse_self_unknown_rate"] == 1
    assert executor["unknown_repo"] == ["needed"]
    assert executor["missed_repo"] == []
    assert not executor["defines_all_functions"]
    aggregate = score.aggregate({"task": {"self_invoking": [result]}}, "self_invoking")
    assert aggregate["attribution"]["unknown"] == 1
    assert aggregate["attribution"]["unread_not_reused"] == 0
    assert aggregate["by_round"][2]["reuse_repo_unknown_rate"] == 1


def test_empty_evidence_has_no_defined_grounding():
    assert all(value is None for value in score._grounding([]).values())


def test_untyped_method_name_is_reuse_not_unknown(round_case):
    task, output, state = round_case
    (output / "solution.py").write_text("def solve(obj):\n    return obj.needed(1)\n")
    (output / "read_events.json").write_text("[]")
    executor = score.score_round(task, "self_invoking", 2, output, state)["executor"]
    assert executor["reuse_repo"] == 1
    assert executor["reuse_repo_unknown_rate"] == 0
    assert executor["unknown_repo"] == []
    assert executor["attribution"][0]["reused"] is True


@pytest.fixture
def history_case(round_case):
    task, output, state = round_case
    first, current = task.rounds
    first.functions = ("prior", "indirect", "import_only")
    second = SimpleNamespace(
        number=2, module="pkg.recent", submit_to="pkg/recent.py", functions=("recent",),
    )
    current.number = 3
    current.reuses_prev = ("recent",)
    current.self_read_targets = lambda: [
        {"symbol": "recent", "origin": "self", "prev_round": 2},
        {"symbol": "indirect", "origin": "self", "prev_round": 1},
    ]
    current.evidence_referenced = ("needed", "recent", "indirect")
    current.gold_source = lambda: (
        "from pkg.previous import prior as earlier, import_only\n"
        "from pkg.recent import recent\n"
        "def solve():\n    return earlier() + recent()\n"
    )
    future = SimpleNamespace(
        number=4, module="pkg.future", submit_to="pkg/future.py", functions=("future",),
    )
    task.rounds = (first, second, current, future)
    state["installed"] = {
        1: "def prior():\n    return 1\ndef indirect():\n    return 2\n",
        2: "def recent():\n    return indirect()\n",
    }
    (output / "solution.py").write_text(
        "from pkg.previous import prior as earlier\ndef solve():\n    return earlier()\n")
    return task, output, state


def test_self_read_and_reuse_share_direct_all_history_targets(history_case):
    task, output, state = history_case
    (output / "read_events.json").write_text(json.dumps([
        {"channel": "view", "path": "pkg/previous.py", "start": 2, "end": 4},
        {"channel": "view", "path": "pkg/recent.py", "start": 1, "end": 2},
    ]))
    result = score.score_round(task, "self_invoking", 3, output, state)
    assert result["self_targets"] == [
        {"symbol": "prior", "qualified_name": "pkg.previous.prior", "prev_round": 1,
         "path": "pkg/previous.py", "start": 1, "end": 2},
        {"symbol": "recent", "qualified_name": "pkg.recent.recent", "prev_round": 2,
         "path": "pkg/recent.py", "start": 1, "end": 2},
    ]
    assert result["explorer"]["gt_lines_self"] == 4
    assert result["explorer"]["recall_self"] == 1
    assert result["explorer"]["recall_self_line_coverage"] == 0.75
    assert result["executor"]["reuse_self"] == 0.5
    assert result["executor"]["reused_self"] == ["pkg.previous.prior"]
    assert result["executor"]["missed_self"] == ["pkg.recent.recent"]
    assert result["executor"]["unknown_self"] == []
    assert [row["reused"] for row in result["executor"]["self_attribution"]] == [True, False]


@pytest.mark.parametrize("gold", [
    "from pkg.previous import prior\ndef solve():\n    return 1\n",
    "def solve(prior):\n    return prior()\n",
    "def solve(value: prior) -> prior:\n    return value\n",
])
def test_non_value_references_do_not_create_self_targets(round_case, gold):
    task, output, state = round_case
    task.round(2).gold_source = lambda: gold
    (output / "solution.py").write_text("def solve():\n    return prior()\n")
    (output / "read_events.json").write_text(json.dumps([
        {"channel": "view", "path": "pkg/previous.py", "start": 1, "end": 2},
    ]))
    result = score.score_round(task, "self_invoking", 2, output, state)
    assert result["self_targets"] == []
    assert result["explorer"]["gt_lines_self"] == 0
    assert result["explorer"]["recall_self"] is None
    assert result["executor"]["reuse_self"] is None


def test_current_and_future_declarations_are_not_historical_targets(history_case):
    task, _, _ = history_case
    targets = score._self_targets(task, 3, "callback = prior\nresult = solve() + future()\n")
    assert [s["qualified_name"] for s in targets] == ["pkg.previous.prior"]
    assert score._self_targets(task, 1, "result = prior()\n") == []


@pytest.mark.parametrize("prior_source", [None, "", "def other():\n    return 1\n", "def prior(:\n"])
def test_missing_prior_body_excluded_from_read_not_reuse(history_case, prior_source):
    task, output, state = history_case
    state["installed"][1] = prior_source
    (output / "read_events.json").write_text(json.dumps([
        {"channel": "view", "path": "pkg/recent.py", "start": 1, "end": 2},
    ]))
    result = score.score_round(task, "self_invoking", 3, output, state)
    assert len(result["self_targets"]) == 2
    assert result["self_targets"][0]["start"] is None
    assert result["self_targets"][0]["end"] is None
    assert result["explorer"]["gt_lines_self"] == 2
    assert result["explorer"]["recall_self"] == 0.5
    assert result["explorer"]["recall_self_line_coverage"] == 1
    assert result["executor"]["reuse_self"] == 0.5


def test_all_prior_bodies_missing_has_undefined_read_coverage(history_case):
    task, output, state = history_case
    state["installed"] = {}
    (output / "traj.json").write_text("{}")
    (output / "read_events.json").write_text("[]")
    result = score.score_round(task, "self_invoking", 3, output, state)
    assert len(result["self_targets"]) == 2
    assert result["explorer"]["gt_lines_self"] == 0
    assert result["explorer"]["recall_self"] == 0
    assert result["explorer"]["recall_self_line_coverage"] is None
    assert result["executor"]["reuse_self"] == 0.5


def test_missing_current_solution_does_not_become_zero_reuse(round_case):
    task, output, state = round_case
    result = score.score_round(task, "self_invoking", 2, output, state)
    assert len(result["self_targets"]) == 1
    assert result["executor"] is None
    assert result["repo_attribution"][0]["reused"] is None
    assert result["self_attribution"][0]["reused"] is None
    aggregate = score.aggregate({"task": {"self_invoking": [result]}}, "self_invoking")
    assert aggregate["attribution"]["unknown"] == 1
    assert aggregate["self_attribution"]["unknown"] == 1
    assert state["installed"][2] is None


def test_teacher_forcing_locates_history_in_installed_gold(round_case):
    task, output, state = round_case
    current = task.round(2)
    score.score_round(task, "teacher_forcing", 2, output, state)
    assert state["installed"][2] == current.gold_source()
    third = SimpleNamespace(
        number=3, module="pkg.third", submit_to="pkg/third.py", functions=("third",),
        evidence_referenced=("needed",), repo_read_targets=current.repo_read_targets,
        self_read_targets=lambda: [], test=current.test,
        gold_source=lambda: "from pkg.current import solve\ndef third():\n    return solve()\n",
    )
    task.rounds += (third,)
    (output / "solution.py").write_text(third.gold_source())
    (output / "read_events.json").write_text(json.dumps([
        {"channel": "view", "path": "pkg/current.py", "start": 2, "end": 3},
    ]))
    result = score.score_round(task, "teacher_forcing", 3, output, state)
    assert result["self_targets"] == [
        {"symbol": "solve", "qualified_name": "pkg.current.solve", "prev_round": 2,
         "path": "pkg/current.py", "start": 2, "end": 3},
    ]
    assert result["explorer"]["recall_self"] == 1
    assert result["executor"]["reuse_self"] == 1
    assert state["installed"][3] == third.gold_source()


def test_function_recall_equal_weights_unequal_length_targets():
    targets = [
        {"symbol": "short", "path": "pkg/core.py", "start": 1, "end": 2},
        {"symbol": "long", "path": "pkg/core.py", "start": 10, "end": 19},
    ]
    viewed = {("pkg/core.py", 15)}
    rows = score._target_read_rows(targets, viewed, observed=True)
    assert [row["read"] for row in rows] == [False, True]
    assert score._target_recall(rows, observed=True) == 0.5
    assert score._line_coverage(targets, viewed, observed=True) == 0.0833


def test_unresolved_evidence_remains_in_function_denominator(round_case, monkeypatch):
    task, output, state = round_case
    monkeypatch.setattr(score.tree_cache, "resolve", lambda repo, symbols: [])
    (output / "solution.py").write_text("def solve():\n    return needed(1)\n")
    (output / "read_events.json").write_text("[]")
    result = score.score_round(task, "self_invoking", 2, output, state)
    assert result["explorer"]["gt_targets_repo"] == 1
    assert result["explorer"]["gt_lines_repo"] == 0
    assert result["explorer"]["recall_repo"] == 0
    assert result["explorer"]["recall_repo_line_coverage"] is None
    assert result["executor"]["attribution"] == [{
        "symbol": "needed", "read": False, "read_coverage": None, "reused": True,
    }]


def test_attribution_summary_conditionals_and_unknowns():
    rows = [
        {"read": True, "reused": True},
        {"read": True, "reused": True},
        {"read": True, "reused": False},
        {"read": False, "reused": True},
        {"read": False, "reused": False},
        {"read": False, "reused": False},
        {"read": False, "reused": False},
        {"read": None, "reused": True},
    ]
    summary = score._attribution_summary(rows)
    assert summary == {
        "read_reused": 2,
        "read_not_reused": 1,
        "unread_reused": 1,
        "unread_not_reused": 3,
        "unknown": 1,
        "p_reuse_given_recalled": 0.6667,
        "p_reuse_given_unrecalled": 0.25,
        "reuse_uplift": 0.4167,
    }


def test_aggregate_uses_function_recall_for_macro_means_and_relations():
    rounds = []
    for number, recall in enumerate((0, 0.5, 1), start=1):
        rounds.append({
            "round": number,
            "pass": recall == 1,
            "test_pass_rate": recall,
            "steps": None,
            "explorer": {
                "recall_read": 1,
                "recall_repo": recall,
                "recall_self": recall,
                "recall_read_line_coverage": 0.25,
                "recall_repo_line_coverage": 0.25,
                "recall_self_line_coverage": 0.25,
            },
            "executor": {
                "reuse_repo": recall,
                "reuse_self": recall,
                "attribution": [{"read": recall > 0, "reused": recall == 1}],
                "self_attribution": [{"read": recall > 0, "reused": recall == 1}],
            },
        })
    aggregate = score.aggregate({"task": {"self_invoking": rounds}}, "self_invoking")
    assert aggregate["explorer"]["recall_repo"] == 0.5
    assert aggregate["explorer"]["recall_repo_line_coverage"] == 0.25
    assert aggregate["by_round"][2]["recall_repo"] == 0.5
    assert aggregate["relations"]["recall_metric"] == "recall_repo"
    assert aggregate["relations"]["pearson_r"] == 1
    assert aggregate["attribution"]["read_reused"] == 1
    assert aggregate["self_attribution"]["unread_not_reused"] == 1


def test_score_run_writes_versioned_output_without_overwriting_default(tmp_path, monkeypatch):
    manifest = {
        "run_id": "run", "modes": [], "agent": "agent",
        "agent_info": {}, "requirement_ablation": "none",
    }
    benchmark = SimpleNamespace(identity={"id": "benchmark"})
    monkeypatch.setattr(
        score.bench, "resolve_complete_run", lambda run_dir: (manifest, benchmark, []),
    )
    metrics = score.score_run(tmp_path, "metrics.function_recall_v5.json")
    output = tmp_path / "metrics.function_recall_v5.json"
    assert output.is_file()
    assert not (tmp_path / "metrics.json").exists()
    assert json.loads(output.read_text()) == metrics
    assert metrics["metric_semantics_version"] == 6
    assert metrics["recall_metric_version"] == 5
    assert metrics["reuse_metric_version"] == 4
    assert len(metrics["scorer_sha256"]) == 64


@pytest.mark.parametrize("output_name", ["nested/metrics.json", "metrics.txt"])
def test_score_run_rejects_unsafe_output_name(tmp_path, output_name):
    with pytest.raises(ValueError, match="JSON filename"):
        score.score_run(tmp_path, output_name)


@requires_bench
def test_self_targets_reach_back_past_the_previous_round():
    """`_self_targets` walks every earlier round, not only the previous one.

    Swept over the package rather than pinned to one task ID: the property is
    about the scorer, and a pinned ID silently turns into a skip the next time
    the task package is revised. A chain whose later round references something
    authored two or more rounds earlier is what exercises the walk, so the sweep
    asserts such a chain exists and that each target carries usable provenance.
    """
    reaching_back = []
    for task in score.bench.iter_tasks():
        for rnd in task.rounds:
            if rnd.number < 3:
                continue
            targets = score._self_targets(task, rnd.number, rnd.gold_source())
            for spec in targets:
                assert spec["prev_round"] < rnd.number
                assert spec["symbol"] and spec["qualified_name"] and spec["path"]
                assert spec["qualified_name"].endswith("." + spec["symbol"])
            rounds = {spec["prev_round"] for spec in targets}
            if rounds and min(rounds) < rnd.number - 1:
                reaching_back.append((task.task_id, rnd.number, sorted(rounds)))
    assert reaching_back, "no chain references a round before its immediate predecessor"
