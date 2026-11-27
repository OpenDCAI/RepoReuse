"""Scripted "oracle" agent: the real mini-swe-agent loop driven by a
DeterministicModel instead of an LLM. It reads exactly the ground-truth
locations (read_targets[origin=repo] line ranges, plus the previous round's
module in full), writes the gold solution through a heredoc, and submits.

Purpose: an end-to-end self-test of the agent path with no API -- sandbox
environment, agent loop, submission detection, trajectory capture, ReadEvent
extraction and the explorer metrics. Expected scores: every round passes,
recall_read = 1.0, recall_self = 1.0 (rounds >= 2), reuse = 1.0, bloat = 1.0.
"""
from __future__ import annotations

import time

from .. import readevents
from .base import AgentAdapter, AgentResult, RoundContext
from .mini_swe import SandboxEnvironment

EOF = "__EVALKIT_GOLD__"


class OracleAdapter(AgentAdapter):
    name = "oracle"

    def solve(self, ctx: RoundContext) -> AgentResult:
        from minisweagent.agents.default import DefaultAgent
        from minisweagent.models.test_models import DeterministicModel, make_output

        t0 = time.time()
        task = ctx.task
        rnd = ctx.round
        outputs = []
        # 1. look around (file level), 2. read every repo target range, 3. read the
        # previous round's module, 4. write gold, 5. submit
        outputs.append(make_output("list package", [{"command": f"find {task.pkg} -name '*.py' | head -50"}]))
        for rt in rnd.repo_read_targets():
            outputs.append(make_output(f"read {rt['symbol']}",
                                       [{"command": f"nl -ba {rt['path']} | sed -n '{rt['start']},{rt['end']}p'"}]))
        for prev in task.rounds:
            if prev.number < ctx.round_no:      # every earlier round: round 3 may need round 1's functions
                outputs.append(make_output(f"read round {prev.number}", [{"command": f"cat {prev.submit_to}"}]))
        gold = rnd.gold_source()
        outputs.append(make_output("write module",
                                   [{"command": f"cat <<'{EOF}' > {ctx.submit_to}\n{gold}\n{EOF}"}]))
        outputs.append(make_output("check import", [{"command": f"python -c 'import {ctx.module}; print(\"ok\")'"}]))
        outputs.append(make_output("submit", [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}]))

        model = DeterministicModel(outputs=outputs, cost_per_call=0.0)
        env = SandboxEnvironment(ctx.sandbox, cwd=ctx.workdir, timeout=ctx.limits.get("cmd_timeout", 120))
        agent = DefaultAgent(model, env, system_template="oracle", instance_template="{{task}}",
                             step_limit=len(outputs) + 2, cost_limit=0)
        info = agent.run(ctx.requirement_text)
        events = readevents.from_mini_swe_messages(agent.messages,
                                                  cwd=ctx.workdir, root=ctx.workdir)
        need = sorted({e["path"] for e in events if e["end"] is None})
        counts = {}
        if need:
            r = ctx.sandbox.exec("wc -l " + " ".join(f"'{p}'" for p in need), timeout=60)
            for line in r.output.splitlines():
                parts = line.strip().split(maxsplit=1)
                if len(parts) == 2 and parts[0].isdigit() and parts[1] != "total":
                    counts[parts[1]] = int(parts[0]) + 1
            events = readevents.from_mini_swe_messages(agent.messages, line_counts=counts,
                                                      cwd=ctx.workdir, root=ctx.workdir)
        return AgentResult(submitted=ctx.sandbox.exists(ctx.sandbox.repo_path(ctx.submit_to)),
                           exit_status=info.get("exit_status", ""), steps=agent.n_calls, cost_usd=0.0,
                           wall_time_s=time.time() - t0, raw_trajectory=agent.serialize(), read_events=events)
