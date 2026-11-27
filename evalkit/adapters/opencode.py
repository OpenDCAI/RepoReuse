"""OpenCode as the agent under evaluation.

`opencode run` is the headless mode: message as an argument, `--format json`
emits the NDJSON event stream the converter consumes, `--pure` skips external
plugins (the machine's loongsuite plugin must not leak into a measured run),
`--auto` auto-approves every tool call the permission system would otherwise
block headlessly.

Config isolation follows the usual CLI-harness pattern: `OPENCODE_CONFIG` points
at a generated json with exactly one provider -- evalkit, the OpenAI-compatible
gateway (EVAL_API_BASE/EVAL_API_KEY) -- so ~/.config/opencode
(user plugins, global agents) never enters a run. EVAL_MODEL_NAME's `openai/`
litellm prefix is stripped; opencode routes by its own `provider/model` ids.

Native tool set (bash/read/grep/glob/edit/write/list/...), disclosed in the run
manifest: read even carries a display line window (see opencode_atif.py), so
this harness's explorer metrics are line-exact -- but absolute values are still
not comparable against bash-only harnesses. No built-in step limit; only wall_time bounds a runaway.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import time

from .. import opencode_atif, readevents
from .base import AgentAdapter, AgentResult, RoundContext
from .cli import agent_env, run_cli
from .prompt import REQUIREMENT_PROMPT

PROVIDER = "evalkit"
TOOLS = "native build agent (bash/read/grep/glob/edit/write/...)"


class OpenCodeAdapter(AgentAdapter):
    name = "opencode"

    def __init__(self, model: str | None = None, cli: str | None = None, **kw):
        self.cli = cli or shutil.which("opencode") or "opencode"
        self.model = model or os.environ.get("EVAL_MODEL_NAME") or ""
        self.model = self.model.removeprefix("openai/")       # litellm prefix
        self.version = self._version()

    def _version(self) -> str:
        try:
            return subprocess.run([self.cli, "--version"], capture_output=True,
                                  text=True, timeout=60).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    def describe(self) -> dict:
        return {"adapter": self.name, "cli": self.cli, "version": self.version,
                "model": self.model, "tools": TOOLS}

    def preflight(self) -> str:
        """Returns the gateway base URL; raises SystemExit if anything is missing."""
        base = os.environ.get("EVAL_API_BASE")
        if not base:
            raise SystemExit("opencode needs EVAL_API_BASE (the OpenAI-compatible "
                             "gateway URL, e.g. https://host/api/openai/v1)")
        if not os.environ.get("EVAL_API_KEY"):
            raise SystemExit("opencode needs EVAL_API_KEY")
        if not self.model:
            raise SystemExit("opencode needs a model: --agent opencode:<model> "
                             "or EVAL_MODEL_NAME")
        if not self.version:
            raise SystemExit(f"opencode CLI not runnable at {self.cli!r}: `opencode --version` "
                             f"produced nothing (npm i -g opencode-ai)")
        return base

    def solve(self, ctx: RoundContext) -> AgentResult:
        base = self.preflight()
        out_dir = pathlib.Path(ctx.out_dir)
        cfg_p = out_dir / "opencode.json"
        # apiKey uses opencode's {env:VAR} interpolation: resolved from the
        # subprocess env at runtime, so the key itself never lands in a file.
        # (There is no OPENCODE_API_KEY_<provider> convention; without this
        # the request ships with no Authorization header and gateways that
        # 500 instead of 401 on missing auth look like platform errors.)
        cfg_p.write_text(json.dumps({
            "$schema": "https://opencode.ai/config.json",
            "provider": {PROVIDER: {
                "npm": "@ai-sdk/openai-compatible",
                "name": "evalkit gateway",
                "options": {"baseURL": base.rstrip("/"),
                            "apiKey": "{env:EVAL_API_KEY}"},
                "models": {self.model: {"name": self.model}},
            }},
        }, indent=1))
        stream_p, err_p = out_dir / "opencode_stream.jsonl", out_dir / "opencode_stderr.txt"

        prompt = REQUIREMENT_PROMPT.format(workdir=ctx.workdir, requirement=ctx.requirement_text,
                                           submit_to=ctx.submit_to, module=ctx.module)
        cmd = [self.cli, "run", "--pure", "--auto", "--format", "json",
               "--dir", ctx.workdir,
               "-m", f"{PROVIDER}/{self.model}",
               prompt]

        env = agent_env(ctx)
        env["OPENCODE_CONFIG"] = str(cfg_p)

        t0 = time.time()
        error, exit_status = None, "Submitted"
        try:
            with stream_p.open("w") as so, err_p.open("w") as se:
                # stdin is closed by run_cli: run mode otherwise waits on piped input.
                returncode = run_cli(cmd, cwd=ctx.workdir, stdout=so, stderr=se, env=env,
                                     timeout=ctx.limits.get("wall_time", 2400) or None)
            if returncode != 0:
                exit_status = f"ExitCode{returncode}"
        except subprocess.TimeoutExpired:
            exit_status = "TimeExceeded"
        except Exception as e:  # noqa: BLE001
            exit_status, error = type(e).__name__, f"{type(e).__name__}: {e}"

        traj = opencode_atif.to_atif(stream_p.read_text(errors="replace"),
                                     agent_version=self.version)
        opencode_atif.assert_schema(traj)
        if traj.final_metrics.get("exit_status"):
            exit_status = traj.final_metrics["exit_status"]

        events = readevents.from_atif(traj, cwd=ctx.workdir, root=ctx.workdir)
        need = sorted({e["path"] for e in events if e["end"] is None})
        if need:
            counts = {}
            r = ctx.sandbox.exec("wc -l " + " ".join(f"'{p}'" for p in need) + " 2>/dev/null",
                                 timeout=60)
            for line in r.output.splitlines():
                parts = line.strip().split(maxsplit=1)
                if len(parts) == 2 and parts[0].isdigit() and parts[1] != "total":
                    counts[parts[1]] = int(parts[0]) + 1
            events = readevents.from_atif(traj, line_counts=counts,
                                          cwd=ctx.workdir, root=ctx.workdir)

        return AgentResult(
            submitted=ctx.sandbox.exists(ctx.sandbox.repo_path(ctx.submit_to)),
            exit_status=exit_status, steps=len(traj.agent_steps()),
            cost_usd=float(traj.final_metrics.get("cost") or 0.0),
            wall_time_s=time.time() - t0,
            raw_trajectory={"stream": str(stream_p), "config": str(cfg_p)},
            atif=traj, read_events=events, tokens=traj.token_usage(), error=error,
        )
