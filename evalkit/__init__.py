"""evalkit: run coding agents on the RepoReuse multi-round benchmark and score them.

RepoReuse asks whether a coding agent reuses the code that already exists --
the repository's, and the code the agent itself wrote in earlier turns -- or
quietly reimplements it. Requirements are revealed turn by turn and the
workspace accumulates across turns, so by turn 5 the agent is working in a
repository it has partly written itself.

Layout:
  bench.py       load, validate and identify a delivered benchmark package
  hub.py         fetch a benchmark package from the HuggingFace Hub
  deptree.py     AST dependency graph: symbol -> (path, start, end)
  local/         one conda/venv environment per repository + pristine snapshot
  images/        optional Docker backend, one image per repository
  adapters/      gold | null | oracle | mini-swe | opencode
  sandbox.py     container lifecycle + file transfer + test execution
  readevents.py  agent trajectory -> ReadEvent{path, start, end, channel}
  runner.py      self_invoking over tasks x rounds
  score.py       resolved / passed rate, plus explorer & executor metrics

Paths are overridable with environment variables, which is how a server run
points at a scratch disk without editing code:

  EVALKIT_BENCH   the task package        (default <project>/data/RepoReuse)
  EVALKIT_RUNS    per-run artefacts       (default <project>/runs)
  EVALKIT_CACHE   dependency trees        (default <project>/cache)
  EVALKIT_LOCAL   checkouts + envs        (default <project>/local)
"""
import os
import pathlib

PKG_DIR = pathlib.Path(__file__).resolve().parent          # <project>/evalkit
PROJECT_ROOT = PKG_DIR.parent                              # repository root

# The package directory name becomes the benchmark's identity `id`, which run
# manifests record and resume checks compare -- so it must be stable across
# machines. `hub.py` materialises downloads here for that reason.
DEFAULT_BENCH_ROOT = PROJECT_ROOT / "data" / "RepoReuse"

BENCH_ROOT = pathlib.Path(os.environ.get("EVALKIT_BENCH") or DEFAULT_BENCH_ROOT)
RUNS_ROOT = pathlib.Path(os.environ.get("EVALKIT_RUNS") or PROJECT_ROOT / "runs")
CACHE_ROOT = pathlib.Path(os.environ.get("EVALKIT_CACHE") or PROJECT_ROOT / "cache")
LOGS_ROOT = PROJECT_ROOT / "logs"
