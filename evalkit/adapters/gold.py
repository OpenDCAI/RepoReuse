"""Reference solution as the agent. Every round must pass; anything else is a
harness or image problem, not a task problem."""
from __future__ import annotations

import time

from .base import AgentAdapter, AgentResult, RoundContext


class GoldAdapter(AgentAdapter):
    name = "gold"

    def solve(self, ctx: RoundContext) -> AgentResult:
        t0 = time.time()
        ctx.sandbox.put_file(ctx.sandbox.repo_path(ctx.submit_to), local_path=ctx.round.gold)
        return AgentResult(submitted=True, exit_status="Submitted",
                           wall_time_s=time.time() - t0)
