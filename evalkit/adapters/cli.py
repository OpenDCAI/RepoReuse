"""What every subprocess harness needs -- `opencode` today, and whatever
external CLI you add next.

Two things, both of which were previously duplicated or missing: the
environment a harness CLI must run with, and a way to run it that does not
leave processes behind.
"""
from __future__ import annotations

import os
import signal
import subprocess

from ..local import env_prefix
from ..local.sandbox import GRADER_ENV
from .base import RoundContext


def agent_env(ctx: RoundContext) -> dict:
    """The environment a harness CLI must run with.

    Same construction as LocalSandbox._env: the repo's env bin first on PATH --
    otherwise `python` resolves to evalkit's .venv, which has none of the repo
    packages installed, and the agent's `import seaborn` fails for a reason that
    has nothing to do with the task. GRADER_ENV keeps pager/progress output out
    of the trajectory.
    """
    env = dict(os.environ)
    env["PATH"] = f"{env_prefix(ctx.repo) / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    env.update(GRADER_ENV)
    return env


def run_cli(cmd, *, cwd, stdout, stderr, env, timeout) -> int:
    """Run a harness CLI in its own process group and leave nothing behind.

    `start_new_session` puts the CLI and everything it spawns in one group, so
    a timeout can kill the whole tree rather than the one process we hold a
    handle on -- an external CLI harness spawns shells that in turn spawn
    the agent's own commands.

    The group is killed on *every* exit path, not just the timeout. A harness
    exits as soon as its own work is done and does not wait for whatever the
    agent left running: one backgrounded command from one round survives the
    round, and across a 275-round run those accumulate on a shared machine
    until something else gets killed instead. Reaping costs nothing when the
    group is already empty.
    """
    process = subprocess.Popen(
        cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
        env=env, start_new_session=True,
    )
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _killpg(process.pid)
        process.wait()
        raise
    finally:
        _killpg(process.pid)


def _killpg(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
