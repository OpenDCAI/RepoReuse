"""The one interface an agent has to satisfy.

The runner hands the adapter a `RoundContext` -- a live sandbox with the repo
(and any earlier rounds' modules) inside, plus the requirement text -- and gets
back an `AgentResult`. The adapter must leave the module at
`ctx.submit_to` inside the sandbox; the runner reads it back from there, so an
agent that writes to the wrong path simply has no submission.

Trajectory: `raw_trajectory` is whatever the harness natively produces (kept
verbatim for audit); `atif` is the same run in the interchange format
(evalkit/atif.py), and `read_events` is what the scorer consumes. An adapter
normally only has to produce `atif` -- `readevents.from_atif` derives the events
from it by dispatching on tool name, so a harness reusing known tools (`bash`,
`Read`, `Grep`) needs no parsing code of its own. An adapter that can produce
neither returns [] and only executor metrics are computed for it.
"""
from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from typing import Any


@dataclasses.dataclass
class RoundContext:
    task_id: str
    repo: str
    round_no: int
    n_rounds: int
    requirement_text: str
    submit_to: str                  # repo-relative, e.g. seaborn/_core/category_mapping.py
    module: str                     # seaborn._core.category_mapping
    functions: tuple[str, ...]
    sandbox: Any                    # DockerSandbox | LocalSandbox, same surface
    workdir: str                    # workspace root: /testbed, or a host checkout
    out_dir: Any                    # pathlib.Path where the adapter may drop extra artefacts
    limits: dict                    # step_limit / cost_limit / cmd_timeout / wall_time
    task: Any                       # resolved benchmark task
    round: Any                      # resolved benchmark round


@dataclasses.dataclass
class AgentResult:
    submitted: bool                 # file present at submit_to after the run
    exit_status: str                # Submitted | LimitsExceeded | error class | ...
    steps: int = 0
    cost_usd: float = 0.0
    wall_time_s: float = 0.0
    raw_trajectory: Any = None      # harness-native, serialisable -- the audit record
    atif: Any = None                # evalkit.atif.Trajectory -- what tooling consumes
    read_events: list[dict] = dataclasses.field(default_factory=list)
    tokens: dict = dataclasses.field(default_factory=dict)
    error: str | None = None


class AgentAdapter(ABC):
    name = "abstract"

    @abstractmethod
    def solve(self, ctx: RoundContext) -> AgentResult:
        ...

    def describe(self) -> dict:
        """Anything worth recording in the run manifest (model, config)."""
        return {"adapter": self.name}

    def preflight(self) -> None:
        """Check everything that must hold for every round, before any round runs.

        Credentials, a model name, a reachable CLI -- conditions that do not
        depend on the task and cannot be repaired mid-run. The runner calls this
        once, so a misconfigured gateway fails in a second with one message
        instead of at round 1 of 275. Adapters raise SystemExit here; per-round
        failures belong in solve(), where the runner records them and moves on.
        """
        return None
