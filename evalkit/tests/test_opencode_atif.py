"""OpenCode run --format json -> ATIF -> ReadEvents.

Event shapes are the ones observed from opencode 1.18.30, captured by running
a real read and a real bash tool call through `opencode run --pure` (see
opencode_atif.py's docstring for the exact JSON).
"""
import json

import pytest

from evalkit import opencode_atif
from evalkit import readevents as re_

WORK = "/testbed"


def _stream(*events) -> str:
    return "\n".join(json.dumps(e) for e in events) + "\n"


def _read_event(cid, path, output="1: x", line_start=None, line_end=None, total=None):
    state = {"status": "completed", "input": {"filePath": path}, "output": output}
    if line_start is not None:
        state["metadata"] = {
            "preview": "", "truncated": False, "loaded": [],
            "display": {"type": "file", "path": path, "text": "x",
                        "lineStart": line_start, "lineEnd": line_end,
                        "totalLines": total, "truncated": False}}
    return {"type": "tool_use", "sessionID": "ses_1",
            "part": {"type": "tool", "tool": "read", "callID": cid, "state": state}}


def _bash_event(cid, command, output, rc=0):
    return {"type": "tool_use", "sessionID": "ses_1",
            "part": {"type": "tool", "tool": "bash", "callID": cid,
                     "state": {"status": "completed",
                               "input": {"command": command, "workdir": WORK},
                               "output": output,
                               "metadata": {"exit": rc, "truncated": False}}}}


def _text_event(text):
    return {"type": "text", "sessionID": "ses_1",
            "part": {"type": "text", "text": text}}


def _finish(reason="stop", tokens=None, cost=0.0):
    return {"type": "step_finish", "sessionID": "ses_1",
            "part": {"type": "step-finish", "reason": reason,
                     "tokens": tokens or {"total": 100, "input": 80, "output": 20},
                     "cost": cost}}


def only(events, channel):
    return [(e["path"], e["start"], e["end"]) for e in events if e["channel"] == channel]


def test_read_display_window_is_line_exact():
    s = _stream(
        _read_event("c1", "/testbed/seaborn/_core/rules.py", "12: ...",
                    line_start=12, line_end=41, total=400),
        _finish(),
    )
    traj = opencode_atif.to_atif(s)
    assert traj.agent["name"] == "opencode"
    assert traj.session_id == "ses_1"
    call = traj.steps[0].tool_calls[0]
    assert call.function_name == "read"
    assert call.arguments["file_path"] == "/testbed/seaborn/_core/rules.py"

    ev = re_.from_atif(traj, cwd=WORK, root=WORK)
    assert only(ev, "view") == [("seaborn/_core/rules.py", 12, 41)]


def test_bash_flows_through_the_shared_extractor():
    s = _stream(
        _bash_event("c1", "grep -rn categorical_order seaborn",
                    "seaborn/_core/rules.py:125:def categorical_order(v)\n"),
        _finish(reason="tool-calls"),
        _text_event("found it"),
        _finish(cost=0.01),
    )
    traj = opencode_atif.to_atif(s)
    ev = re_.from_atif(traj, cwd=WORK, root=WORK)
    assert ("seaborn/_core/rules.py", 125, 125) in only(ev, "search")

    u = traj.token_usage()
    assert u["prompt_tokens"] == 160        # 80 per step_finish x 2 steps
    assert u["completion_tokens"] == 40
    assert u["n_llm_calls"] == 2
    assert abs(traj.final_metrics["cost"] - 0.01) < 1e-9


def test_read_without_display_falls_back_to_whole_file():
    s = _stream(_read_event("c1", "/testbed/a/b.py"), _finish())
    ev = re_.from_atif(opencode_atif.to_atif(s), cwd=WORK, root=WORK)
    assert only(ev, "view") == [("a/b.py", 1, None)]


def test_step_finish_tokens_accumulate_per_step():
    s = _stream(
        _bash_event("c1", "ls", ""),
        _finish(reason="tool-calls",
                tokens={"total": 50, "input": 40, "output": 10,
                        "cache": {"read": 30, "write": 5}}),
        _text_event("hi"),
        _finish(tokens={"total": 70, "input": 60, "output": 10}),
    )
    traj = opencode_atif.to_atif(s)
    u = traj.token_usage()
    assert u["prompt_tokens"] == 100
    assert u["completion_tokens"] == 20
    assert u["n_llm_calls"] == 2
    assert traj.steps[0].metrics["cached_tokens"] == 30   # per-step, not rolled up


def test_error_event_sets_exit_status():
    s = _stream({"type": "error", "sessionID": "ses_1", "part": {"error": "boom"}})
    traj = opencode_atif.to_atif(s)
    assert traj.final_metrics["exit_status"] == "Error"
    assert traj.final_metrics["error"] == "boom"


def test_truncated_final_line_is_survivable():
    s = _stream(_text_event("hi")) + '{"type":"text","part":{"ty'
    assert len(opencode_atif.to_atif(s).steps) == 1


def test_assert_schema_catches_dropped_inputs():
    s = _stream({"type": "tool_use", "sessionID": "ses_1",
                 "part": {"type": "tool", "tool": "bash", "callID": "c1",
                          "state": {"status": "completed", "output": "x"}}})
    with pytest.raises(RuntimeError, match="no input"):
        opencode_atif.assert_schema(opencode_atif.to_atif(s))


def test_assert_schema_catches_zero_steps():
    with pytest.raises(RuntimeError, match="zero steps"):
        opencode_atif.assert_schema(opencode_atif.to_atif(""))


def test_assert_schema_catches_missing_display_on_reads():
    s = _stream(_read_event("c1", "/testbed/a/b.py"), _finish())
    with pytest.raises(RuntimeError, match="display line"):
        opencode_atif.assert_schema(opencode_atif.to_atif(s))


def test_assert_schema_silent_when_only_talking():
    s = _stream(_text_event("just talking"), _finish())
    opencode_atif.assert_schema(opencode_atif.to_atif(s))     # must not raise


def _directory_event(path, entries):
    event = _read_event("directory-call", path, "directory listing")
    event["part"]["state"]["metadata"] = {"display": {
        "type": "directory", "path": path, "entries": entries,
        "offset": 0, "totalEntries": len(entries), "truncated": False,
    }}
    return event


@pytest.mark.parametrize("workdir", [WORK, "/home/user/evaluation/local/repos/xarray"])
def test_directory_read_is_a_list_not_source_coverage(workdir):
    event = _directory_event(workdir + "/xarray/core", ["utils.py", "indexes.py", "nested/"])
    traj = opencode_atif.to_atif(_stream(event, _finish()))
    opencode_atif.assert_schema(traj)
    assert traj.steps[0].tool_calls[0].function_name == "read"
    events = re_.from_atif(traj, cwd=workdir, root=workdir)
    assert only(events, "view") == []
    assert only(events, "list") == [
        ("xarray/core/utils.py", None, None),
        ("xarray/core/indexes.py", None, None),
        ("xarray/core/nested", None, None),
    ]


def test_empty_directory_read_is_valid_with_no_source_coverage():
    traj = opencode_atif.to_atif(_stream(_directory_event(WORK + "/empty", []), _finish()))
    opencode_atif.assert_schema(traj)
    assert re_.from_atif(traj, cwd=WORK, root=WORK) == []


@pytest.mark.parametrize("path", [WORK, "."])
def test_workspace_root_directory_read(path):
    traj = opencode_atif.to_atif(_stream(_directory_event(path, ["module.py"]), _finish()))
    opencode_atif.assert_schema(traj)
    events = re_.from_atif(traj, cwd=WORK, root=WORK)
    assert only(events, "list") == [("module.py", None, None)]
    assert only(events, "view") == []


def test_directory_read_does_not_hide_a_file_missing_its_window():
    traj = opencode_atif.to_atif(_stream(
        _directory_event(WORK + "/pkg", ["a.py"]),
        _read_event("file-call", WORK + "/pkg/a.py"), _finish(),
    ))
    with pytest.raises(RuntimeError, match="display line"):
        opencode_atif.assert_schema(traj)


def test_directory_and_file_reads_keep_separate_channels():
    traj = opencode_atif.to_atif(_stream(
        _directory_event(WORK + "/pkg", ["a.py"]),
        _read_event("file-call", WORK + "/pkg/a.py", line_start=10, line_end=20, total=30),
        _finish(),
    ))
    opencode_atif.assert_schema(traj)
    events = re_.from_atif(traj, cwd=WORK, root=WORK)
    assert only(events, "list") == [("pkg/a.py", None, None)]
    assert only(events, "view") == [("pkg/a.py", 10, 20)]


def _interrupted_read(args):
    return {"type": "tool_use", "sessionID": "ses_1", "part": {
        "type": "tool", "tool": "read", "callID": "cancelled", "state": {
            "status": "error", "input": args, "raw": "",
            "error": "Tool execution aborted", "metadata": {"interrupted": True},
        },
    }}


@pytest.mark.parametrize("args", [{}, {"filePath": WORK + "/pkg/a.py"}])
def test_interrupted_read_is_preserved_without_source_exposure(args):
    traj = opencode_atif.to_atif(_stream(_interrupted_read(args), _finish()))
    opencode_atif.assert_schema(traj)
    assert len(traj.steps) == 1
    result = traj.steps[0].observation.results[0]
    assert result.content == "Tool execution aborted"
    assert result.extra["interrupted"] is True
    assert traj.steps[0].extra["status"] == "error"
    assert not traj.final_metrics.get("exit_status")
    assert re_.from_atif(traj, cwd=WORK, root=WORK) == []


def test_interrupted_read_does_not_hide_later_successful_read():
    traj = opencode_atif.to_atif(_stream(
        _interrupted_read({"filePath": WORK + "/pkg/a.py"}),
        _read_event("actual", WORK + "/pkg/a.py", line_start=10, line_end=20),
        _finish(),
    ))
    opencode_atif.assert_schema(traj)
    events = re_.from_atif(traj, cwd=WORK, root=WORK)
    assert only(events, "view") == [("pkg/a.py", 10, 20)]
    assert events[0]["step"] == 2


@pytest.mark.parametrize("status,metadata", [
    ("completed", {"interrupted": True}), ("error", {}),
])
def test_empty_payload_needs_explicit_error_and_interruption(status, metadata):
    event = _interrupted_read({})
    event["part"]["state"].update(status=status, metadata=metadata)
    with pytest.raises(RuntimeError, match="no input"):
        opencode_atif.assert_schema(opencode_atif.to_atif(_stream(event)))


@pytest.mark.parametrize("event,message", [
    ({"type": "tool_use", "part": {"tool": "bash", "callID": "missing",
      "state": {"status": "completed", "input": {}, "output": "x"}}}, "no input"),
    (_read_event("missing", WORK + "/pkg/a.py"), "display line"),
])
def test_interruption_does_not_hide_another_call_missing_data(event, message):
    traj = opencode_atif.to_atif(_stream(_interrupted_read({}), event, _finish()))
    with pytest.raises(RuntimeError, match=message):
        opencode_atif.assert_schema(traj)
