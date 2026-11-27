"""Empty stub as the agent: every declared function returns None. Every round
must FAIL its tests -- the non-triviality floor of the bench."""
from __future__ import annotations

import time

from .base import AgentAdapter, AgentResult, RoundContext


def make_stub(functions) -> str:
    return "\n\n".join(f"def {f}(*a, **k):\n    return None" for f in functions) + "\n"


class NullAdapter(AgentAdapter):
    name = "null"

    def solve(self, ctx: RoundContext) -> AgentResult:
        t0 = time.time()
        ctx.sandbox.put_file(ctx.sandbox.repo_path(ctx.submit_to), content=make_stub(ctx.functions))
        return AgentResult(submitted=True, exit_status="Submitted",
                           wall_time_s=time.time() - t0)
