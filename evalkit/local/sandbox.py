"""LocalSandbox: the conda backend's workspace, same surface as DockerSandbox.

The runner and every adapter talk to a sandbox through `exec` / `put_file` /
`get_file` / `exists` / `remove` / `repo_path` / `run_tests` / `git_status`, so
swapping the backend needs no change in either.

Two things replace what the container gave us:

  clean start   `start()` takes a per-repo lock and restores the scrubbed
                pristine snapshot. There is one checkout per repo and the conda
                env's editable install points at that exact path, so tasks on
                one repo serialise -- the same constraint the construction
                pipeline handles with a per-repo lock in run.sh.
  change report `git_status()` diffs a sha256 manifest, because the scrub
                deleted .git.

Isolation is NOT replaced. `exec` runs the agent's command as the calling user
on the host.
"""
from __future__ import annotations

import fcntl
import os
import pathlib
import shlex
import shutil
import subprocess
import tempfile

from .. import scrub as scrub_mod
from ..sandbox import ExecResult, TestResult, parse_pytest_verbose
from . import checkout_dir, env_prefix, lock_path, manifest_path
from .setup import restore

GRADER_ENV = {"PAGER": "cat", "MANPAGER": "cat", "LESS": "-R",
              "PIP_PROGRESS_BAR": "off", "TQDM_DISABLE": "1",
              "PYTHONDONTWRITEBYTECODE": "1"}


class LocalSandbox:
    def __init__(self, repo: str, *, restore_pristine: bool = True, label: str = ""):
        self.repo = repo
        self.workdir = str(checkout_dir(repo))
        self.name = f"evalkit-local-{repo}{('-' + label) if label else ''}"
        self._restore = restore_pristine
        self._lock_fh = None
        self._manifest: dict[str, str] | None = None

    # ------------------------------------------------------------ lifecycle
    def start(self) -> "LocalSandbox":
        p = lock_path(self.repo)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._lock_fh = p.open("w")
        fcntl.flock(self._lock_fh, fcntl.LOCK_EX)      # blocks until the repo is free
        self._lock_fh.write(f"{os.getpid()} {self.name}\n")
        self._lock_fh.flush()
        if self._restore:
            restore(self.repo)
        mp = manifest_path(self.repo)
        self._manifest = scrub_mod.load_manifest(mp) if mp.exists() else None
        return self

    def stop(self) -> None:
        if self._lock_fh is not None:
            fcntl.flock(self._lock_fh, fcntl.LOCK_UN)
            self._lock_fh.close()
            self._lock_fh = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ------------------------------------------------------------ exec
    def _env(self, extra: dict | None = None) -> dict:
        env = dict(os.environ)
        env["PATH"] = f"{env_prefix(self.repo) / 'bin'}{os.pathsep}{env.get('PATH', '')}"
        env.update(GRADER_ENV)
        env.update(extra or {})
        return env

    def exec(self, command: str, *, timeout: int = 120, cwd: str | None = None,
             env: dict | None = None) -> ExecResult:
        try:
            p = subprocess.run(command, shell=True, executable="/bin/bash",
                               cwd=cwd or self.workdir, env=self._env(env),
                               capture_output=True, text=True, timeout=timeout,
                               encoding="utf-8", errors="replace")
            return ExecResult(p.returncode, p.stdout + p.stderr)
        except subprocess.TimeoutExpired as e:
            out = e.stdout or ""
            out = out.decode("utf-8", "replace") if isinstance(out, bytes) else out
            return ExecResult(-1, out + f"\n[evalkit] command timed out after {timeout}s",
                              timed_out=True)

    # ------------------------------------------------------------ files
    def put_file(self, path: str, *, content: str | None = None,
                 local_path: str | os.PathLike | None = None) -> None:
        assert (content is None) != (local_path is None), "give content or local_path"
        dst = pathlib.Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if content is not None:
            dst.write_text(content)
        else:
            shutil.copy2(local_path, dst)

    def get_file(self, path: str) -> str | None:
        p = pathlib.Path(path)
        if not p.is_file():
            return None
        return p.read_text(encoding="utf-8", errors="replace")

    def exists(self, path: str) -> bool:
        return pathlib.Path(path).exists()

    def remove(self, path: str) -> None:
        p = pathlib.Path(path)
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)

    def repo_path(self, rel: str) -> str:
        return str(pathlib.Path(self.workdir) / rel)

    def git_status(self) -> str:
        if self._manifest is None:
            return ""
        return scrub_mod.diff_against_manifest(self.workdir, self._manifest)

    # ------------------------------------------------------------ grading
    def run_tests(self, test_file: pathlib.Path, round_no: int, *,
                  timeout: int = 600) -> TestResult:
        """Run one round's tests from a temp cwd.

        No copy is needed here -- unlike the container, the test file already
        lives outside the workspace, so the agent never had a chance to see it.
        The temp cwd is still essential: some tested functions write files, and
        running at the repo root would pollute the checkout.
        """
        with tempfile.TemporaryDirectory(prefix="evalkit-grade-") as tmp:
            cmd = (f"python -m pytest {shlex.quote(str(test_file))} -v "
                   f"-p no:cacheprovider --no-header -rN 2>&1")
            r = self.exec(cmd, timeout=timeout, cwd=tmp)
        cases = parse_pytest_verbose(r.output)
        return TestResult(rc=r.rc, output=r.output, per_case=cases,
                          n_pass=sum(1 for c in cases if c["status"] == "PASSED"),
                          n_total=len(cases), timed_out=r.timed_out)


def env_ready(repo: str) -> bool:
    """Whether this repo's conda backend is set up (env + pristine snapshot)."""
    from . import pristine_tar
    return (env_prefix(repo) / "bin" / "python").exists() and pristine_tar(repo).exists()
