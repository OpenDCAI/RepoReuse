"""mini-swe-agent's native message list -> ATIF.

Its trajectory is a flat `messages` list where an assistant message carries the
parsed actions in `extra.actions` and the raw provider response in
`extra.response`, and each following observation message carries the command's
output in `extra.raw_output`. The observation's role depends on the model class:
the tool-call models (LitellmModel, the default) use "tool", the text-based ones
use "user" -- so the pairing keys off `raw_output`, never off the role. Matching
the role is what produced zero events from a real 94-step run.

Token usage comes from `extra.response.usage`, which mini-swe-agent persists on
every assistant message. That makes cost accounting retroactive: no change to the
agent path, and it works on runs already on disk.
"""
from __future__ import annotations

from typing import Any

from .atif import Observation, ObservationResult, Step, ToolCall, Trajectory


def _metrics(extra: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    usage = ((extra.get("response") or {}).get("usage")) or {}
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if usage.get(k) is not None:
            out[k] = usage[k]
    if extra.get("cost") is not None:
        out["cost"] = extra["cost"]
    return out


def to_atif(messages: list[dict], *, agent_name: str = "mini-swe-agent",
            agent_version: str = "", session_id: str | None = None,
            info: dict | None = None) -> Trajectory:
    """Convert mini-swe-agent messages into an ATIF trajectory.

    Assistant steps carry their tool calls; the observations that follow are
    attached to that same step, so a step is one LLM turn plus its results --
    which is what ATIF's StepObject means.
    """
    steps: list[Step] = []
    pending_ids: list[str] = []
    step_id = 0

    for m in messages:
        role = m.get("role")
        extra = m.get("extra") or {}
        content = m.get("content")
        text = content if isinstance(content, str) else ""

        if role in ("system", "user") and not (pending_ids and "raw_output" in extra):
            step_id += 1
            steps.append(Step(step_id=step_id, source=role, message=text))
            continue

        if role == "assistant":
            step_id += 1
            calls = []
            for i, a in enumerate(extra.get("actions") or []):
                cid = a.get("tool_call_id") or f"s{step_id}-{i}"
                calls.append(ToolCall(tool_call_id=cid, function_name="bash",
                                      arguments={"command": a.get("command", "")}))
            pending_ids = [c.tool_call_id for c in calls]
            steps.append(Step(step_id=step_id, source="agent", message=text,
                              reasoning_content=m.get("reasoning_content") or None,
                              tool_calls=calls, metrics=_metrics(extra),
                              observation=Observation() if calls else None))
            continue

        # observation: role is "tool" (tool-call models) or "user" (text-based)
        if role in ("tool", "user") and "raw_output" in extra:
            cid = m.get("tool_call_id") or (pending_ids.pop(0) if pending_ids else "")
            res = ObservationResult(
                source_call_id=cid, content=extra.get("raw_output") or "",
                extra={k: extra[k] for k in ("returncode", "exception_info") if k in extra})
            for s in reversed(steps):
                if s.source == "agent":
                    if s.observation is None:
                        s.observation = Observation()
                    s.observation.results.append(res)
                    break
            continue

        if role == "exit":
            step_id += 1
            steps.append(Step(step_id=step_id, source="system", message=text,
                              extra={k: extra[k] for k in ("exit_status", "submission") if k in extra}))

    info = info or {}
    final = {}
    stats = info.get("model_stats") or {}
    if stats:
        final = {"cost": stats.get("instance_cost"), "n_llm_calls": stats.get("api_calls")}
    traj = Trajectory(agent={"name": agent_name, "version": agent_version or info.get("mini_version", "")},
                      steps=steps, session_id=session_id, final_metrics={k: v for k, v in final.items() if v is not None})
    usage = traj.token_usage()
    if usage["n_llm_calls"]:
        traj.final_metrics.update(usage)
    if info.get("exit_status"):
        traj.extra["exit_status"] = info["exit_status"]
    return traj
