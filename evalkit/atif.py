"""ATIF -- Agent Trajectory Interchange Format, the pivot our tooling consumes.

Every harness records trajectories in its own shape: mini-swe-agent keeps a flat
message list with `extra.actions`, Claude Code streams `tool_use`/`tool_use_result`
blocks, OpenHands emits an event stream of actions and observations. Writing one
ReadEvent front-end per harness means the number of parsers grows with the number
of harnesses, and each one is a place to silently lose events -- which already
happened once here: matching only `role == "user"` produced zero ReadEvents from a
real 94-step run, with no error anywhere.

ATIF (harbor-framework/harbor, rfcs/0001-trajectory-format.md, v1.8) exists exactly
to unify those three shapes, and Harbor's 26 agent adapters already convert into it.
Adopting it lets `readevents.from_atif` dispatch on the TOOL name rather than on the
harness, so a new harness reusing a known tool (`bash`, `Read`, `Grep`) costs
nothing, and our trajectories stay readable by the wider ecosystem.

Only the subset the scorer needs is modelled. Unrecognised fields survive a
round-trip in `extra`, so this stays forward-compatible with the RFC without
tracking every version bump.
"""
from __future__ import annotations

import dataclasses
import json
from typing import Any

SCHEMA_VERSION = "ATIF-v1.7"      # the version whose fields we populate


@dataclasses.dataclass
class ToolCall:
    tool_call_id: str
    function_name: str
    arguments: dict[str, Any] = dataclasses.field(default_factory=dict)
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_json(self) -> dict:
        d = {"tool_call_id": self.tool_call_id, "function_name": self.function_name,
             "arguments": self.arguments}
        if self.extra:
            d["extra"] = self.extra
        return d

    @classmethod
    def from_json(cls, d: dict) -> "ToolCall":
        return cls(tool_call_id=str(d.get("tool_call_id", "")),
                   function_name=str(d.get("function_name", "")),
                   arguments=d.get("arguments") or {},
                   extra=d.get("extra") or {})


@dataclasses.dataclass
class ObservationResult:
    """One tool's result. `source_call_id` ties it back to its ToolCall."""
    source_call_id: str = ""
    content: str = ""
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_json(self) -> dict:
        d = {"source_call_id": self.source_call_id, "content": self.content}
        if self.extra:
            d["extra"] = self.extra
        return d

    @classmethod
    def from_json(cls, d: dict) -> "ObservationResult":
        return cls(source_call_id=str(d.get("source_call_id", "")),
                   content=d.get("content") or "",
                   extra=d.get("extra") or {})


@dataclasses.dataclass
class Observation:
    results: list[ObservationResult] = dataclasses.field(default_factory=list)

    def to_json(self) -> dict:
        return {"results": [r.to_json() for r in self.results]}

    @classmethod
    def from_json(cls, d: dict) -> "Observation":
        return cls(results=[ObservationResult.from_json(r) for r in (d.get("results") or [])])


@dataclasses.dataclass
class Step:
    step_id: int
    source: str                                  # "system" | "user" | "agent"
    message: str = ""
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] = dataclasses.field(default_factory=list)
    observation: Observation | None = None
    metrics: dict[str, Any] = dataclasses.field(default_factory=dict)
    timestamp: str | None = None
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_json(self) -> dict:
        d: dict[str, Any] = {"step_id": self.step_id, "source": self.source,
                             "message": self.message}
        if self.reasoning_content:
            d["reasoning_content"] = self.reasoning_content
        if self.tool_calls:
            d["tool_calls"] = [t.to_json() for t in self.tool_calls]
        if self.observation is not None:
            d["observation"] = self.observation.to_json()
        if self.metrics:
            d["metrics"] = self.metrics
        if self.timestamp:
            d["timestamp"] = self.timestamp
        if self.extra:
            d["extra"] = self.extra
        return d

    @classmethod
    def from_json(cls, d: dict) -> "Step":
        obs = d.get("observation")
        msg = d.get("message")
        return cls(step_id=int(d.get("step_id", 0)),
                   source=str(d.get("source", "agent")),
                   message=msg if isinstance(msg, str) else "",
                   reasoning_content=d.get("reasoning_content"),
                   tool_calls=[ToolCall.from_json(t) for t in (d.get("tool_calls") or [])],
                   observation=Observation.from_json(obs) if isinstance(obs, dict) else None,
                   metrics=d.get("metrics") or {},
                   timestamp=d.get("timestamp"),
                   extra=d.get("extra") or {})


@dataclasses.dataclass
class Trajectory:
    agent: dict[str, Any]                        # {"name": ..., "version": ...}
    steps: list[Step] = dataclasses.field(default_factory=list)
    session_id: str | None = None
    final_metrics: dict[str, Any] = dataclasses.field(default_factory=dict)
    notes: str = ""
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_json(self) -> dict:
        d: dict[str, Any] = {"schema_version": self.schema_version, "agent": self.agent,
                             "steps": [s.to_json() for s in self.steps]}
        for k, v in (("session_id", self.session_id), ("final_metrics", self.final_metrics),
                     ("notes", self.notes), ("extra", self.extra)):
            if v:
                d[k] = v
        return d

    @classmethod
    def from_json(cls, d: dict) -> "Trajectory":
        return cls(agent=d.get("agent") or {},
                   steps=[Step.from_json(s) for s in (d.get("steps") or [])],
                   session_id=d.get("session_id"),
                   final_metrics=d.get("final_metrics") or {},
                   notes=d.get("notes") or "", extra=d.get("extra") or {},
                   schema_version=d.get("schema_version", SCHEMA_VERSION))

    def dumps(self, indent: int = 1) -> str:
        return json.dumps(self.to_json(), indent=indent, default=str)

    # ---------------------------------------------------------------- helpers
    def agent_steps(self) -> list["Step"]:
        return [s for s in self.steps if s.source == "agent"]

    def token_usage(self) -> dict[str, int]:
        """Summed prompt/completion tokens, for cost accounting.

        Works on stored trajectories after the fact: mini-swe-agent persists the
        whole litellm response (including `usage`) on every assistant message, so
        a run costs nothing extra to account for retroactively.
        """
        out = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "n_llm_calls": 0}
        for s in self.steps:
            m = s.metrics or {}
            if not any(k in m for k in ("prompt_tokens", "completion_tokens")):
                continue
            out["n_llm_calls"] += 1
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                out[k] += int(m.get(k) or 0)
        return out

    def cost(self) -> float:
        return float(sum(float((s.metrics or {}).get("cost") or 0.0) for s in self.steps))
