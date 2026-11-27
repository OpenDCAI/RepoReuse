"""Agent adapters. `make_adapter(spec)` turns a CLI spec into an adapter:

    gold            reference solution  (upper bound; must pass)
    null            empty stub          (lower bound; must fail)
    oracle          scripted: read the ground-truth locations, then write gold
    mini-swe        mini-swe-agent v2, run in-process in the sandbox (bash only)
    opencode[:model]  the `opencode` CLI, headless (`opencode run --format json`)

Two real harnesses ship here: `mini-swe` is the reference (bash only, so read
events come from parsed shell commands) and `opencode` is the contrast (a native
tool set whose `read` carries a line window, so its read events are line-exact).
Between them they cover both shapes a harness can take, which is what you need
to port a third: implement `AgentAdapter` (see base.py), normalise its
trajectory in a `*_atif.py` module, and register it below. `cli.py` already
handles the subprocess, environment and credential plumbing for anything driven
as an external CLI.
"""
from .base import AgentAdapter, AgentResult, RoundContext


def make_adapter(spec: str, **kw) -> AgentAdapter:
    name, _, arg = spec.partition(":")
    if name == "gold":
        from .gold import GoldAdapter
        return GoldAdapter()
    if name == "null":
        from .null import NullAdapter
        return NullAdapter()
    if name == "oracle":
        from .oracle import OracleAdapter
        return OracleAdapter()
    if name in ("mini-swe", "mini_swe", "minisweagent"):
        from .mini_swe import MiniSweAdapter
        return MiniSweAdapter(config_path=arg or None, **kw)
    if name == "opencode":
        from .opencode import OpenCodeAdapter
        return OpenCodeAdapter(model=arg or None, **kw)
    raise ValueError(f"unknown agent spec {spec!r}")


__all__ = ["AgentAdapter", "AgentResult", "RoundContext", "make_adapter"]
