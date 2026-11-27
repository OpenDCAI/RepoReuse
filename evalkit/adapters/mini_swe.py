"""mini-swe-agent (v2) as the agent under evaluation.

The agent's only tool is bash. We do NOT use its own DockerEnvironment (which
starts a fresh container per run); instead `SandboxEnvironment` forwards every
command to the runner-owned workspace, so rounds accumulate in one place. The
workspace may be a container or a conda checkout -- both expose the same
surface, so this adapter is backend-agnostic.

Config: evalkit/config/mini_repocall.yaml (agent + model templates, limits).
Model endpoint: EVAL_MODEL_NAME / EVAL_API_BASE / EVAL_API_KEY environment
variables (or the `model:` section of the yaml). For an OpenAI-compatible
gateway use model_name "openai/<name>" -- litellm routes on that prefix.

Trajectory: credential-scrubbed `agent.messages` (mini-swe-agent-1.1 format)
plus the ReadEvents derived from each (command, raw_output) pair.
"""
from __future__ import annotations

import json
import os
import pathlib
import platform
import re
import time
from typing import Any

import yaml
from pydantic import BaseModel

from .. import readevents
from ..mini_swe_atif import to_atif
from .base import AgentAdapter, AgentResult, RoundContext

DEFAULT_CONFIG = pathlib.Path(__file__).resolve().parents[1] / "config" / "mini_repocall.yaml"
SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


class SandboxEnvConfig(BaseModel):
    cwd: str = "/testbed"        # overridden per run with the workspace root
    timeout: int = 120
    env: dict[str, str] = {"PAGER": "cat", "MANPAGER": "cat", "LESS": "-R",
                           "PIP_PROGRESS_BAR": "off", "TQDM_DISABLE": "1", "PYTHONDONTWRITEBYTECODE": "1"}


class SandboxEnvironment:
    """mini-swe-agent Environment protocol over any evalkit sandbox."""

    def __init__(self, sandbox, **kwargs):
        self.config = SandboxEnvConfig(**kwargs)
        self.sandbox = sandbox

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        from minisweagent.exceptions import Submitted
        r = self.sandbox.exec(action.get("command", ""), timeout=timeout or self.config.timeout,
                              cwd=cwd or self.config.cwd, env=self.config.env)
        out = {"output": r.output, "returncode": r.rc,
               "exception_info": f"command timed out after {self.config.timeout}s" if r.timed_out else ""}
        lines = out["output"].lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == SUBMIT_MARKER and r.rc == 0:
            submission = "".join(lines[1:])
            raise Submitted({"role": "exit", "content": submission,
                             "extra": {"exit_status": "Submitted", "submission": submission}})
        return out

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return {**self.config.model_dump(), **platform.uname()._asdict(), "system": "Linux", **kwargs}

    def serialize(self) -> dict:
        return {"info": {"config": {"environment": self.config.model_dump(mode="json"),
                                    "environment_type": f"{__name__}.SandboxEnvironment"}}}


def _model_config(cfg: dict) -> dict:
    m = dict(cfg.get("model", {}))
    name = os.environ.get("EVAL_MODEL_NAME") or m.get("model_name")
    if not name:
        raise SystemExit("no model: set EVAL_MODEL_NAME (e.g. openai/deepseek-chat) or model.model_name in the yaml")
    m["model_name"] = name
    kw = dict(m.get("model_kwargs", {}))
    if os.environ.get("EVAL_API_BASE"):
        kw["api_base"] = os.environ["EVAL_API_BASE"]
    if os.environ.get("EVAL_API_KEY"):
        kw["api_key"] = os.environ["EVAL_API_KEY"]
    m["model_kwargs"] = kw
    # custom gateways are not in litellm's price table; do not let that abort a run
    m.setdefault("cost_tracking", "ignore_errors")
    _quiet_litellm()
    return m


def _quiet_litellm() -> None:
    """Stop the price-table miss from printing once per LLM call.

    `cost_tracking: ignore_errors` above swallows the exception, but litellm
    still writes its own "Provider List: ..." footer to stderr every time it
    fails to price a model -- 671 lines in a 705-call run, which buries the
    progress lines a long run is actually read for. The model name is in the
    manifest and the failure is expected for any gateway, so the footer carries
    no information. Importing litellm here costs nothing: mini-swe-agent is
    about to import it anyway.
    """
    try:
        import litellm
    except ImportError:          # gold/null/oracle run without it installed
        return
    litellm.suppress_debug_info = True


def _credential_key(key: object) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", str(key).lower())
    return normalized.endswith("apikey") or normalized in {
        "authorization", "token", "accesstoken", "refreshtoken", "bearertoken",
        "secret", "clientsecret", "password",
    }


def _scrub_credentials(value, secrets: tuple[str, ...]):
    if isinstance(value, dict):
        return {
            key: _scrub_credentials(item, secrets)
            for key, item in value.items()
            if not _credential_key(key)
        }
    if isinstance(value, list):
        return [_scrub_credentials(item, secrets) for item in value]
    if isinstance(value, tuple):
        return tuple(_scrub_credentials(item, secrets) for item in value)
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "[REDACTED]")
    return value


def _scrub_live_trajectory(path: pathlib.Path, secrets: tuple[str, ...]) -> None:
    if not path.is_file():
        return
    try:
        value = _scrub_credentials(json.loads(path.read_text()), secrets)
        path.write_text(json.dumps(value, indent=1, default=str))
    except (json.JSONDecodeError, UnicodeDecodeError):
        text = path.read_text(errors="replace")
        for secret in secrets:
            text = text.replace(secret, "[REDACTED]")
        path.write_text(text)


class MiniSweAdapter(AgentAdapter):
    name = "mini-swe"

    def __init__(self, config_path: str | None = None, **overrides):
        os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")
        self.config_path = pathlib.Path(config_path or DEFAULT_CONFIG)
        self.cfg = yaml.safe_load(self.config_path.read_text())
        self.overrides = overrides
        self.model_cfg = _model_config(self.cfg)

    def describe(self) -> dict:
        safe = {k: v for k, v in self.model_cfg.get("model_kwargs", {}).items() if k != "api_key"}
        return {"adapter": self.name, "config": str(self.config_path),
                "model_name": self.model_cfg["model_name"], "model_kwargs": safe}

    def solve(self, ctx: RoundContext) -> AgentResult:
        from minisweagent.agents.default import DefaultAgent
        from minisweagent.models import get_model

        t0 = time.time()
        model = get_model(config=self.model_cfg)
        env = SandboxEnvironment(ctx.sandbox, cwd=ctx.workdir,
                                 timeout=ctx.limits.get("cmd_timeout", 120))
        agent_cfg = dict(self.cfg.get("agent", {}))
        agent_cfg["step_limit"] = ctx.limits.get("step_limit", agent_cfg.get("step_limit", 60))
        agent_cfg["cost_limit"] = ctx.limits.get("cost_limit", agent_cfg.get("cost_limit", 1.0))
        agent_cfg["wall_time_limit_seconds"] = ctx.limits.get("wall_time", 0)
        live_path = pathlib.Path(ctx.out_dir) / "traj_live.json"
        agent_cfg["output_path"] = live_path
        agent = DefaultAgent(model, env, **agent_cfg)
        secrets = tuple({
            value for value in (
                os.environ.get("EVAL_API_KEY"),
                self.model_cfg.get("model_kwargs", {}).get("api_key"),
            ) if isinstance(value, str) and value
        })

        error = None
        try:
            info = agent.run(ctx.requirement_text, submit_to=ctx.submit_to, module=ctx.module,
                             workdir=ctx.workdir, round_no=ctx.round_no, n_rounds=ctx.n_rounds,
                             functions=list(ctx.functions))
            exit_status = info.get("exit_status", "")
        except Exception as e:  # noqa: BLE001  (already recorded as an exit message by the agent)
            exit_status = type(e).__name__
            error = f"{type(e).__name__}: {e}"
        finally:
            _scrub_live_trajectory(live_path, secrets)

        submitted = ctx.sandbox.exists(ctx.sandbox.repo_path(ctx.submit_to))

        native = _scrub_credentials(agent.serialize(), secrets)
        messages = _scrub_credentials(agent.messages, secrets)
        traj = to_atif(messages, agent_version=native.get("info", {}).get("mini_version", ""),
                       info=native.get("info", {}))

        # Line counts for whole-file views (`cat f`): only the live container knows
        # them, so resolve here rather than leaving end=None for the scorer to guess.
        events = readevents.from_atif(traj, cwd=ctx.workdir, root=ctx.workdir)
        need = sorted({e["path"] for e in events if e["end"] is None})
        counts = {}
        if need:
            r = ctx.sandbox.exec("wc -l " + " ".join(f"'{p}'" for p in need) + " 2>/dev/null",
                                 timeout=60)
            for line in r.output.splitlines():
                parts = line.strip().split(maxsplit=1)
                if len(parts) == 2 and parts[0].isdigit() and parts[1] != "total":
                    counts[parts[1]] = int(parts[0]) + 1  # wc counts newlines
            events = readevents.from_atif(traj, line_counts=counts,
                                          cwd=ctx.workdir, root=ctx.workdir)

        return AgentResult(
            submitted=submitted, exit_status=exit_status, steps=agent.n_calls,
            cost_usd=agent.cost, wall_time_s=time.time() - t0,
            raw_trajectory=native, atif=traj, read_events=events,
            tokens=traj.token_usage(), error=error,
        )
