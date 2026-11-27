"""ATIF model, the mini-swe-agent converter, and tool-name dispatch.

The load-bearing test here is `test_golden_real_trajectory`: it replays a stored
94-step run through native -> ATIF -> ReadEvents and demands the result be
identical to the pre-ATIF parser. A conversion that drops events -- the failure
mode that already cost us a whole run's explorer metrics -- fails it loudly.
"""
import json
import pathlib

import pytest

from evalkit import readevents as re_
from evalkit.atif import Observation, ObservationResult, Step, ToolCall, Trajectory
from evalkit.mini_swe_atif import to_atif

RUNS = pathlib.Path(__file__).resolve().parents[2] / "runs"
GOLDEN = RUNS / "smoke_dsv4pro/seaborn_20260831T150021Z/self_invoking/round1/traj.json"


def _step(fn, args, out="", extra=None, step_id=1):
    return Step(step_id=step_id, source="agent",
                tool_calls=[ToolCall("c1", fn, args)],
                observation=Observation([ObservationResult("c1", out, extra or {})]))


def only(events, channel):
    return [(e["path"], e["start"], e["end"]) for e in events if e["channel"] == channel]


# ---------------------------------------------------------------- model
def test_round_trip():
    t = Trajectory(agent={"name": "x", "version": "1"}, steps=[
        Step(1, "system", message="sys"),
        _step("bash", {"command": "ls"}, "out", step_id=2),
    ])
    assert Trajectory.from_json(json.loads(t.dumps())).to_json() == t.to_json()


def test_token_usage_and_cost():
    t = Trajectory(agent={}, steps=[
        Step(1, "agent", metrics={"prompt_tokens": 10, "completion_tokens": 5,
                                  "total_tokens": 15, "cost": 0.25}),
        Step(2, "agent", metrics={"prompt_tokens": 20, "completion_tokens": 7,
                                  "total_tokens": 27, "cost": 0.25}),
        Step(3, "user", message="no metrics"),
    ])
    assert t.token_usage() == {"prompt_tokens": 30, "completion_tokens": 12,
                               "total_tokens": 42, "n_llm_calls": 2}
    assert t.cost() == 0.5


# ---------------------------------------------------------------- converter
def test_to_atif_pairs_tool_role_observations():
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "look",
         "extra": {"actions": [{"command": "sed -n '1,10p' a/b.py"}],
                   "cost": 0.1,
                   "response": {"usage": {"prompt_tokens": 3, "completion_tokens": 4,
                                          "total_tokens": 7}}}},
        {"role": "tool", "tool_call_id": "t1", "content": "rendered",
         "extra": {"raw_output": "...", "returncode": 0}},
    ]
    t = to_atif(msgs)
    assert [s.source for s in t.steps] == ["system", "user", "agent"]
    agent = t.steps[2]
    assert agent.tool_calls[0].function_name == "bash"
    assert agent.observation.results[0].content == "..."
    assert agent.metrics["prompt_tokens"] == 3 and agent.metrics["cost"] == 0.1
    assert t.final_metrics["total_tokens"] == 7


def test_to_atif_text_based_role_user_observation():
    """Text-based models emit observations as role 'user'; they must still pair."""
    msgs = [
        {"role": "assistant", "extra": {"actions": [{"command": "cat a/b.py"}]}},
        {"role": "user", "content": "obs", "extra": {"raw_output": "x", "returncode": 0}},
    ]
    t = to_atif(msgs)
    assert len(t.steps) == 1 and t.steps[0].observation.results[0].content == "x"


# ---------------------------------------------------------------- dispatch
def test_dispatch_bash():
    ev = re_.from_atif([_step("bash", {"command": "sed -n '5,9p' a/b.py"})])
    assert only(ev, "view") == [("a/b.py", 5, 9)]


def test_dispatch_read_prefers_result_metadata():
    """Read's result window is authoritative: the tool caps output regardless of args."""
    ev = re_.from_atif([_step("Read", {"file_path": "/testbed/a/b.py"},
                              extra={"file": {"startLine": 12, "numLines": 30,
                                              "totalLines": 400}})])
    assert only(ev, "view") == [("a/b.py", 12, 41)]


def test_dispatch_read_falls_back_to_args():
    ev = re_.from_atif([_step("Read", {"file_path": "a/b.py", "offset": 5, "limit": 10})])
    assert only(ev, "view") == [("a/b.py", 5, 14)]
    ev = re_.from_atif([_step("Read", {"file_path": "a/b.py"})], line_counts={"a/b.py": 77})
    assert only(ev, "view") == [("a/b.py", 1, 77)]


def test_dispatch_grep():
    out = "seaborn/_core/rules.py:125:def categorical_order(...)\n"
    ev = re_.from_atif([_step("Grep", {"pattern": "categorical_order", "path": "seaborn"}, out)])
    assert ("seaborn/_core/rules.py", 125, 125) in only(ev, "search")


def test_dispatch_editor_view_only():
    ev = re_.from_atif([_step("str_replace_editor", {"command": "view", "path": "a/b.py",
                                                     "view_range": [10, 20]})])
    assert only(ev, "view") == [("a/b.py", 10, 20)]
    assert re_.from_atif([_step("str_replace_editor", {"command": "str_replace",
                                                       "path": "a/b.py"})]) == []


def test_unknown_tool_is_skipped_not_guessed():
    assert re_.from_atif([_step("browse_web", {"url": "http://x"})]) == []


def test_unwrap_rendered_observation():
    """Harbor stores the RENDERED observation, with the real output JSON-escaped.

    Read as text, every \\n becomes a literal `n` that glues onto the next path
    (`n./tests/__init__.py`) and every `file:line:` grep hit is destroyed --
    measured on a real Harbor run: 0 search events until this unwrap landed.
    """
    rendered = json.dumps({"returncode": 0,
                           "output": "seaborn/_core/rules.py:125:def categorical_order(v)\n"})
    ev = re_.from_atif([_step("bash", {"command": "grep -rn categorical_order seaborn"}, rendered)])
    assert ("seaborn/_core/rules.py", 125, 125) in only(ev, "search")


def test_unwrap_leaves_plain_output_alone():
    ev = re_.from_atif([_step("bash", {"command": "grep -n x a/b.py"}, "12:x\n")])
    assert ("a/b.py", 12, 12) in only(ev, "search")


def test_unwrap_does_not_eat_a_json_file_the_agent_read():
    """`cat pkg.json` yields JSON that is not an observation envelope: leave it."""
    content = json.dumps({"name": "x", "output": "not an envelope"})
    ev = re_.from_atif([_step("bash", {"command": "cat a/pkg.json"}, content)],
                       line_counts={"a/pkg.json": 3})
    assert only(ev, "view") == [("a/pkg.json", 1, 3)]


# ---------------------------------------------------------------- golden
@pytest.mark.skipif(not GOLDEN.is_file(), reason="stored smoke trajectory not present")
def test_golden_real_trajectory():
    """native -> ATIF -> ReadEvents must equal the pre-ATIF parser, event for event."""
    messages = json.loads(GOLDEN.read_text())["messages"]

    events_via_atif = re_.from_atif(to_atif(messages))

    # the parser as it was before the pivot, inlined so the test is self-contained
    legacy, step, pending = [], 0, []
    for m in messages:
        extra = m.get("extra") or {}
        if m.get("role") == "assistant" and extra.get("actions"):
            pending = [a.get("command", "") for a in extra["actions"]]
            step += 1
        elif m.get("role") in ("tool", "user") and pending and "raw_output" in extra:
            legacy.extend(re_.parse_step(pending.pop(0), extra.get("raw_output") or "", step))

    assert len(events_via_atif) == len(legacy) > 0
    assert events_via_atif == legacy
