"""Regenerate read_events.json from the trajectories of a finished run.

    python -m evalkit.reparse --run-id smoke_dsv4pro

Agent runs are expensive; the ReadEvent parser is not. When the parser is fixed
or extended, this replays the stored trajectories instead of re-running the
agent. It reads `traj.atif.json` (the interchange format every harness converts
into) when present, and falls back to the harness-native `traj.json` for runs
recorded before that pivot. Either source is the harness's own verbatim record,
so a reparse is exact, not an approximation.

Whole-file reads (`cat f`) need the file's length, which the adapter normally
gets from the live container. Here the container is gone, so lengths come from:
  * the cached checkout for repository files  (evalkit_cache/checkouts/<repo>)
  * the run's own solution.py for a module an earlier round wrote -- without
    this, reads of the agent's own previous output would be dropped and recall_self
    understated exactly where it matters.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from . import RUNS_ROOT, bench, readevents, tree_cache
from .atif import Trajectory
from .mini_swe_atif import to_atif


def _line_counts_for(task, run_task_dir: pathlib.Path, mode: str) -> dict:
    """Repo-relative path -> line count, from the checkout and earlier solutions."""
    counts: dict[str, int] = {}
    for rnd in task.rounds:
        sol = run_task_dir / mode / f"round{rnd.number}" / "solution.py"
        if sol.is_file():
            counts[rnd.submit_to] = len(sol.read_text(errors="replace").splitlines())
    return counts


def reparse_run(run_dir: pathlib.Path, *, dry_run: bool = False) -> dict:
    manifest, _, tasks = bench.resolve_complete_run(run_dir)
    summary = {"rounds": 0, "changed": 0, "events_before": 0, "events_after": 0, "no_traj": 0}
    for task in tasks:
        task_dir = run_dir / task.task_id
        for mode in manifest["modes"]:
            mode_dir = task_dir / mode
            counts = _line_counts_for(task, task_dir, mode)
            for rnd in task.rounds:
                rdir = mode_dir / f"round{rnd.number}"
                atif_p = rdir / "traj.atif.json"
                traj_p, ev_p = rdir / "traj.json", rdir / "read_events.json"
                if not (atif_p.is_file() or traj_p.is_file()):
                    summary["no_traj"] += 1
                    continue
                summary["rounds"] += 1
                before = len(json.loads(ev_p.read_text())) if ev_p.is_file() else 0
                if atif_p.is_file():
                    traj = Trajectory.from_json(json.loads(atif_p.read_text()))
                else:
                    traj = to_atif(json.loads(traj_p.read_text()).get("messages", []))

                events = readevents.from_atif(traj, line_counts=counts)
                need = {event["path"] for event in events if event["end"] is None}
                resolved = False
                for path in need:
                    lines = tree_cache.file_line_count(task.repo, path)
                    if lines is not None:
                        counts[path] = lines
                        resolved = True
                if resolved:
                    events = readevents.from_atif(traj, line_counts=counts)

                summary["events_before"] += before
                summary["events_after"] += len(events)
                summary["changed"] += len(events) != before
                print(f"  {task.task_id}/{mode}/round{rnd.number}: {before} -> {len(events)} events"
                      + ("  (dry run)" if dry_run else ""))
                if not dry_run:
                    ev_p.write_text(json.dumps(events, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    run_dir = RUNS_ROOT / args.run_id
    if not run_dir.is_dir():
        sys.exit(f"no run at {run_dir}")
    try:
        s = reparse_run(run_dir, dry_run=args.dry_run)
    except ValueError as exc:
        sys.exit(str(exc))
    print(f"\n{s['rounds']} round(s) reparsed, {s['changed']} changed: "
          f"{s['events_before']} -> {s['events_after']} events"
          + (f"  ({s['no_traj']} round(s) had no traj.json)" if s["no_traj"] else ""))
    if not args.dry_run:
        print(f"re-score with: python -m evalkit.score --run-id {args.run_id}")


if __name__ == "__main__":
    main()
