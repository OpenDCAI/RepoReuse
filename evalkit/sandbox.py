"""Container lifecycle for one (task, mode) evaluation.

One `DockerSandbox` = one long-lived container on reporeuse:<repo>, started
with `sleep` and driven by `docker exec`, the same mechanism mini-swe-agent's
DockerEnvironment uses -- but owned by the runner, because rounds accumulate:
round t+1 must see the file round t wrote, so the container outlives a single
agent run.

Isolation choices:
  --network none   the agent's LLM calls are made on the host; the container
                   needs no network, which also closes the "download the answer"
                   channel
  --rm             a task leaves nothing behind; cross-task contamination is
                   impossible by construction
  temp cwd tests   the bench's known defect: some tested functions write files
                   relative to cwd. Tests run from a fresh mktemp dir, so they
                   cannot pollute /testbed (editable install keeps imports valid)

Grader files (test.py) enter the container only inside `run_tests`, after the
agent has finished, and are deleted afterwards.
"""
from __future__ import annotations

import dataclasses
import os
import pathlib
import re
import shlex
import subprocess
import tempfile
import uuid

WORKDIR = "/testbed"
GRADER_DIR = "/evalkit_grader"


@dataclasses.dataclass
class ExecResult:
    rc: int
    output: str                 # stdout+stderr interleaved
    timed_out: bool = False


@dataclasses.dataclass
class TestResult:
    rc: int
    output: str
    per_case: list[dict]        # [{"test": "test_case_01", "status": "PASSED"}]
    n_pass: int
    n_total: int
    timed_out: bool = False

    @property
    def passed(self) -> bool:
        return self.rc == 0 and not self.timed_out and self.n_total > 0


_CASE_RE = re.compile(r"::(test_\w+)\s+(PASSED|FAILED|ERROR)")


def parse_pytest_verbose(output: str) -> list[dict]:
    seen, out = set(), []
    for m in _CASE_RE.finditer(output):
        name, status = m.group(1), m.group(2)
        if name in seen:
            continue
        seen.add(name)
        out.append({"test": name, "status": status})
    return out


class DockerSandbox:
    def __init__(self, image: str, *, network: str = "none", memory: str = "4g",
                 cpus: str = "2", workdir: str = WORKDIR, docker: str = "docker",
                 lifetime: str = "12h", label: str = ""):
        self.image = image
        self.network = network
        self.memory = memory
        self.cpus = cpus
        self.workdir = workdir
        self.docker = docker
        self.lifetime = lifetime
        self.name = f"evalkit-{label + '-' if label else ''}{uuid.uuid4().hex[:8]}"
        self.container_id: str | None = None

    # ------------------------------------------------------------ lifecycle
    def start(self) -> "DockerSandbox":
        cmd = [self.docker, "run", "-d", "--rm", "--name", self.name,
               "--network", self.network, "--memory", self.memory, "--cpus", self.cpus,
               "-w", self.workdir, self.image, "sleep", self.lifetime]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            raise RuntimeError(f"docker run failed: {p.stderr.strip()}")
        self.container_id = p.stdout.strip()
        return self

    def stop(self) -> None:
        if self.container_id:
            subprocess.run([self.docker, "rm", "-f", self.container_id],
                           capture_output=True, text=True, timeout=60)
            self.container_id = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ------------------------------------------------------------ exec
    def exec(self, command: str, *, timeout: int = 120, cwd: str | None = None,
             env: dict | None = None) -> ExecResult:
        assert self.container_id, "sandbox not started"
        cmd = [self.docker, "exec", "-w", cwd or self.workdir]
        for k, v in (env or {}).items():
            cmd += ["-e", f"{k}={v}"]
        cmd += [self.container_id, "bash", "-lc", command]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                               encoding="utf-8", errors="replace")
            return ExecResult(p.returncode, p.stdout + p.stderr)
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"")
            out = out.decode("utf-8", "replace") if isinstance(out, bytes) else (out or "")
            return ExecResult(-1, out + f"\n[evalkit] command timed out after {timeout}s", timed_out=True)

    # ------------------------------------------------------------ files
    def put_file(self, container_path: str, *, content: str | None = None,
                 local_path: str | os.PathLike | None = None) -> None:
        """Write a file into the container (parent dirs created)."""
        assert (content is None) != (local_path is None), "give content or local_path"
        parent = str(pathlib.PurePosixPath(container_path).parent)
        self.exec(f"mkdir -p {shlex.quote(parent)}", timeout=30)
        if content is not None:
            with tempfile.NamedTemporaryFile("w", suffix=".tmp", delete=False) as f:
                f.write(content)
                local_path = f.name
        p = subprocess.run([self.docker, "cp", str(local_path), f"{self.container_id}:{container_path}"],
                           capture_output=True, text=True, timeout=60)
        if content is not None:
            os.unlink(local_path)
        if p.returncode != 0:
            raise RuntimeError(f"docker cp in failed: {p.stderr.strip()}")

    def get_file(self, container_path: str) -> str | None:
        """Read a file out of the container; None if it does not exist."""
        with tempfile.TemporaryDirectory() as d:
            dst = pathlib.Path(d) / "f"
            p = subprocess.run([self.docker, "cp", f"{self.container_id}:{container_path}", str(dst)],
                               capture_output=True, text=True, timeout=60)
            if p.returncode != 0:
                return None
            return dst.read_text(encoding="utf-8", errors="replace")

    def exists(self, container_path: str) -> bool:
        return self.exec(f"test -e {shlex.quote(container_path)}", timeout=30).rc == 0

    def remove(self, container_path: str) -> None:
        self.exec(f"rm -rf {shlex.quote(container_path)}", timeout=30)

    def repo_path(self, rel: str) -> str:
        return f"{self.workdir}/{rel}"

    def git_status(self) -> str:
        """What the agent changed under /testbed, `git status --porcelain` style.

        Strict images carry no .git; they carry /evalkit/manifest.json (sha256 of
        every file at build time) and the diff is computed against that. Control
        images have git and use it directly.
        """
        script = r'''
import hashlib, json, os, pathlib, subprocess, sys
root = pathlib.Path("/testbed")
if (root / ".git").exists():
    print(subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True).stdout, end="")
    sys.exit(0)
m = json.loads(pathlib.Path("/evalkit/manifest.json").read_text())
skip = {".git", "__pycache__", ".pytest_cache", "build", ".eggs"}
now = {}
for d, dn, fn in os.walk(root):
    dn[:] = [x for x in dn if x not in skip and not x.endswith(".egg-info")]
    for f in fn:
        if f.endswith((".pyc", ".pyo")): continue
        p = pathlib.Path(d) / f
        try: now[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError: pass
for k in sorted(set(m) | set(now)):
    if k not in m: print("?? " + k)
    elif k not in now: print(" D " + k)
    elif m[k] != now[k]: print(" M " + k)
'''
        return self.exec(f"python - <<'PY'\n{script}\nPY", timeout=120).output.strip()

    # ------------------------------------------------------------ grading
    def run_tests(self, test_file: pathlib.Path, round_no: int, *, timeout: int = 600) -> TestResult:
        """Copy one round's test.py in, run it from a temp cwd, remove it again."""
        dst = f"{GRADER_DIR}/test_round{round_no}.py"
        self.put_file(dst, local_path=test_file)
        try:
            cmd = (f"cd \"$(mktemp -d)\" && python -m pytest {shlex.quote(dst)} -v "
                   f"-p no:cacheprovider --no-header -rN 2>&1")
            r = self.exec(cmd, timeout=timeout)
        finally:
            self.remove(GRADER_DIR)
        cases = parse_pytest_verbose(r.output)
        n_pass = sum(1 for c in cases if c["status"] == "PASSED")
        return TestResult(rc=r.rc, output=r.output, per_case=cases,
                          n_pass=n_pass, n_total=len(cases), timed_out=r.timed_out)


def image_for(repo: str, scrub: bool = True) -> str:
    return f"reporeuse:{repo}" if scrub else f"reporeuse:{repo}-noscrub"


def image_exists(image: str, docker: str = "docker") -> bool:
    p = subprocess.run([docker, "image", "inspect", image], capture_output=True, text=True)
    return p.returncode == 0
