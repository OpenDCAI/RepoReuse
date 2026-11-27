"""OpenCode `opencode run --format json` event stream -> ATIF.

The stream is NDJSON, one event per line. Shapes verified empirically against
opencode 1.18.30 (a tool round-trip, not documentation):

  {"type":"step_start","sessionID":"ses_...","part":{"type":"step-start",...}}
  {"type":"tool_use","sessionID":"ses_...","part":{"type":"tool","tool":"read",
    "callID":"call_...","state":{"status":"completed",
      "input":{"filePath":"/abs/path.py"},          <- bash: {"command"}
      "output":"<content>...",
      "metadata":{"exit":0,                          <- bash exit code
        "display":{"type":"file","path":"...","lineStart":1,"lineEnd":30,
                   "totalLines":988,"truncated":true}}}}}
  {"type":"text","part":{"type":"text","text":"..."}}
  {"type":"step_finish","part":{"reason":"stop"|"tool-calls",
    "tokens":{"total","input","output","reasoning","cache":{"read","write"}},
    "cost":0.02}}

The `metadata.display` block on a completed read is OpenCode's analogue of
Claude Code's tool_use_result sidecar: exact line window even when the model
passed no range. It is carried into `ObservationResult.extra` as `file`, the
shape `readevents._tool_read` already consumes -- so this harness yields
line-exact explorer metrics, not bash-grade guesses.

Tool names (`bash`, `read`, `grep`, `glob`, `edit`, `write`, ...) land in
readevents.TOOL_EXTRACTORS as-is; `read` gets `filePath` mapped to the
`file_path` key the extractor reads.
"""
from __future__ import annotations

import json
from typing import Any

from .atif import Observation, ObservationResult, Step, ToolCall, Trajectory

# tool argument renames: opencode's key -> the key readevents' extractor reads
_ARG_RENAMES = {"read": {"filePath": "file_path"}}


def parse_stream(lines) -> list[dict]:
    """NDJSON text (or an iterable of lines) -> events, skipping unparseable ones."""
    if isinstance(lines, str):
        lines = lines.splitlines()
    events = []
    for line in lines:
        line = line.strip()
        if not line or line[0] != "{":
            continue
        try:
            events.append(json.loads(line))
        except ValueError:
            continue                      # a truncated final line is not fatal
    return events


def _usage_metrics(tokens: Any) -> dict:
    if not isinstance(tokens, dict):
        return {}
    out = {}
    if tokens.get("input") is not None:
        out["prompt_tokens"] = tokens["input"]
    if tokens.get("output") is not None:
        out["completion_tokens"] = tokens["output"]
    if out:
        out["total_tokens"] = tokens.get("total") or (
            out["prompt_tokens"] + out["completion_tokens"])
    cache = (tokens.get("cache") or {})
    if cache.get("read") is not None:
        out["cached_tokens"] = cache["read"]
    return out


def _file_extra(state: dict) -> dict:
    """The read line window (state.metadata.display), in the `file` shape
    _tool_read consumes."""
    display = (state.get("metadata") or {}).get("display")
    if isinstance(display, dict) and display.get("type") == "directory":
        return {"directory": display}
    if isinstance(display, dict) and display.get("lineStart") is not None:
        return {"file": {"startLine": display["lineStart"],
                         "numLines": (display.get("lineEnd") or display["lineStart"])
                                     - display["lineStart"] + 1,
                         "totalLines": display.get("totalLines")}}
    return {}


def to_atif(events, *, agent_version: str = "", session_id: str | None = None) -> Trajectory:
    """OpenCode run --format json events -> ATIF trajectory."""
    if isinstance(events, str):
        events = parse_stream(events)
    steps: list[Step] = []
    by_call: dict[str, Step] = {}        # callID -> the step that issued it
    step_id = 0
    cost = 0.0
    exit_status: str | None = None
    error_msg: str | None = None

    for ev in events:
        kind = ev.get("type")
        part = ev.get("part") or {}

        if kind == "tool_use":
            state = part.get("state") or {}
            tool = str(part.get("tool") or "")
            args = dict(state.get("input") or {})
            for src, dst in _ARG_RENAMES.get(tool, {}).items():
                if src in args:
                    args[dst] = args.pop(src)
            cid = str(part.get("callID") or f"c{step_id + 1}")
            step_id += 1
            call = ToolCall(tool_call_id=cid, function_name=tool, arguments=args)
            s = Step(step_id=step_id, source="agent", message="",
                     tool_calls=[call], observation=Observation(),
                     extra={"status": state.get("status")})
            s.observation.results.append(ObservationResult(
                source_call_id=cid,
                content=state.get("output") or state.get("error") or "",
                extra={**_file_extra(state),
                       "interrupted": state.get("status") == "error" and
                                      (state.get("metadata") or {}).get("interrupted") is True,
                       "exit_code": (state.get("metadata") or {}).get("exit")}))
            steps.append(s)
            by_call[cid] = s
            continue

        if kind == "text":
            text = part.get("text") or ""
            if not text:
                continue
            step_id += 1
            steps.append(Step(step_id=step_id, source="agent", message=text))
            continue

        if kind == "step_finish":
            part_cost = part.get("cost")
            if isinstance(part_cost, (int, float)):
                cost += part_cost
            s = steps[-1] if steps else None
            if s is not None and s.source == "agent":
                for k, v in _usage_metrics(part.get("tokens")).items():
                    s.metrics.setdefault(k, v)
            if part.get("reason") == "error":
                exit_status = exit_status or "StepError"
            continue

        if kind == "error":
            exit_status = exit_status or "Error"
            error_msg = error_msg or str(part.get("error") or part.get("message") or ev.get("message"))
            continue

    session_id = session_id or next((e.get("sessionID") for e in events
                                     if e.get("sessionID")), None)
    final = {"exit_status": exit_status, "cost": cost or None,
             "error": error_msg}
    traj = Trajectory(agent={"name": "opencode", "version": agent_version},
                      steps=steps, session_id=session_id,
                      final_metrics={k: v for k, v in final.items() if v is not None})
    usage = traj.token_usage()
    if usage["n_llm_calls"]:
        traj.final_metrics.update(usage)
    return traj


def assert_schema(traj: Trajectory) -> None:
    """Fail loudly if the trajectory carries no usable signal.

    `opencode run --format json` has had regressions that dropped post-tool
    events entirely (1.14.50). A stream where every tool call lost its input,
    or a run with steps but zero text and zero tool events, must fail here
    rather than score as an empty explorer picture.
    """
    calls = [c for s in traj.steps for c in s.tool_calls]
    if not calls:
        if traj.steps:                    # talked but never acted: legitimate
            return
        raise RuntimeError(
            "opencode stream parsed to zero steps -- the run produced nothing "
            "parseable. Fix evalkit/opencode_atif.py (or the opencode version) "
            "before trusting this run.")
    interrupted_calls = {r.source_call_id for s in traj.steps if s.observation
                         for r in s.observation.results
                         if r.extra.get("interrupted") is True}
    bad_input = [c for c in calls if not c.arguments and c.tool_call_id not in interrupted_calls]
    if bad_input:
        raise RuntimeError(
            f"{len(bad_input)}/{len(calls)} tool calls have no input -- opencode's "
            f"event schema changed (or a known --format json regression dropped "
            f"payloads). Exploration metrics would be silently empty; fix "
            f"evalkit/opencode_atif.py before trusting this run.")
    directory_calls = {r.source_call_id for s in traj.steps if s.observation
                       for r in s.observation.results
                       if isinstance((r.extra or {}).get("directory"), dict)}
    reads = [c for c in calls if c.function_name in ("read", "read_file")
             and c.tool_call_id not in directory_calls | interrupted_calls]
    if reads:
        with_window = sum(1 for s in traj.steps if s.observation
                          for r in s.observation.results
                          if isinstance((r.extra or {}).get("file"), dict))
        if with_window == 0:
            raise RuntimeError(
                f"{len(reads)} read calls but no result carried a display line "
                f"window -- opencode's display metadata changed shape. Line-exact "
                f"metrics would silently degrade to whole-file guesses; fix "
                f"evalkit/opencode_atif.py before trusting this run.")
