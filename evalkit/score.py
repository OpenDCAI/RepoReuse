"""Compute metrics for one run directory.

  python -m evalkit.score --run-id smoke1
  python -m evalkit.score --run-id smoke1 --json   # print metrics.json to stdout

Three layers (see README.md "What it measures"), per mode.

Metric names follow one scheme: <family>_<target set>. The target sets are

  read   the task's declared `read_targets` -- what the author model said a
         developer must read. Broad, and only as good as that claim.
  repo   `evidence_referenced` -- repository symbols the reference solution
         verifiably uses. The strict set, and what the paper reports.
  self   functions the agent itself authored in earlier rounds and that the
         reference solution references.

`recall_*` and `reuse_*` share each set exactly, so the two are comparable:
the same denominator, counted in targets rather than lines.

overall   every round scored independently, no fail-stop:
            resolved_rate    share of rounds whose tests all pass   (binary)
            passed_rate      mean of passed/total assertions        (soft)
          both also at task level (task resolved = all rounds resolved; task
          passed = mean over its rounds) and per round index (by_round).
explorer  per round, from read_events.json vs. ground truth:
            recall_read      share of declared read targets whose body was viewed
            recall_repo      share of repository evidence symbols likewise
            recall_self      share of earlier self-authored functions likewise
            *_line_coverage  line-weighted reading-depth diagnostics
            hit_file         fraction of GT files opened at all (any channel)
            ctx_eff          GT lines / all lines the agent viewed
            rediscovery      lines viewed this round already viewed/written before
            effort           files, lines, steps, cost, passive events
executor  per round, from solution.py vs. bench + gold:
            reuse_repo       name-based reuse of repository evidence symbols
            reuse_self       name-based reuse of earlier self-authored functions
            *_unknown_rate   unscorable symbols, e.g. an unparseable submission
            reuse_grounding  source-read overlap among matched uses with observed reads
            bloat            agent LOC / gold LOC
            test_pass_rate, per-function attribution (test cases -> function)
            attribution      per repo symbol: read coverage x static reuse status
relations Pearson(recall_repo, test_pass_rate); non-vacuity split by median
          recall, plus target-level conditional reuse for repo and self targets.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pathlib
import statistics
import sys

from . import RUNS_ROOT, bench, deptree, readevents, reuse, tree_cache

MODES = ("self_invoking", "teacher_forcing")   # scored only if present in the run dir
GROUNDING_METRICS = ("grounded_reuse_repo", "reuse_grounding", "unread_reuse_rate",
                     "reuse_read_coverage", "grounding_observed_fraction",
                     "reuse_repo_unknown_rate", "reuse_self_unknown_rate")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _lines(ranges: dict[str, list[tuple[int, int]]]) -> set[tuple[str, int]]:
    out = set()
    for p, rs in ranges.items():
        for s, e in rs:
            out.update((p, i) for i in range(s, e + 1))
    return out


def _target_lines(target: dict) -> set[tuple[str, int]]:
    path, start, end = target.get("path"), target.get("start"), target.get("end")
    if not path or start is None or end is None:
        return set()
    return {(path, line) for line in range(int(start), int(end) + 1)}


def _gt_lines(targets: list[dict]) -> set[tuple[str, int]]:
    return set().union(*(_target_lines(target) for target in targets))


def _target_read_rows(targets: list[dict], viewed: set[tuple[str, int]], observed: bool) -> list[dict]:
    rows = []
    for target in targets:
        lines = _target_lines(target)
        overlap = len(lines & viewed)
        rows.append({
            key: target.get(key)
            for key in ("symbol", "qualified_name", "path", "start", "end", "prev_round")
            if key in target
        } | {
            "read": bool(overlap) if observed else None,
            "read_coverage": _safe_div(overlap, len(lines)) if observed and lines else None,
        })
    return rows


def _target_recall(rows: list[dict], observed: bool) -> float | None:
    return _safe_div(sum(row["read"] is True for row in rows), len(rows)) if observed and rows else None


def _line_coverage(targets: list[dict], viewed: set[tuple[str, int]], observed: bool) -> float | None:
    lines = _gt_lines(targets)
    return _safe_div(len(lines & viewed), len(lines)) if observed and lines else None


def _agent_view_lines(events: list[dict], repo: str) -> set[tuple[str, int]]:
    """Lines the agent actively viewed (view + search hits); unknown ends clamped to file length."""
    fixed = []
    for e in events:
        if e["channel"] not in ("view", "search") or not e["start"]:
            continue
        end = e["end"]
        if end is None:
            n = tree_cache.file_line_count(repo, e["path"])
            if n is None:
                continue
            end = n
        fixed.append({**e, "end": end})
    return _lines(readevents.merge_ranges(fixed))


def _func_ranges(src: str, names) -> dict[str, tuple[int, int]]:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return {}
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names:
            out[n.name] = (n.lineno, getattr(n, "end_lineno", n.lineno))
    return out


def _self_targets(task: bench.Task, t: int, gold_src: str) -> list[dict]:
    candidates = [
        {"symbol": name, "qualified_name": f"{rnd.module}.{name}",
         "prev_round": rnd.number, "path": rnd.submit_to}
        for rnd in task.rounds if rnd.number < t
        for name in rnd.functions
    ]
    uses = reuse.resolve_uses(gold_src, [s["qualified_name"] for s in candidates])
    return [s for s in candidates if uses[s["qualified_name"]] is True]


def _loc(src: str) -> int:
    return sum(1 for l in src.splitlines() if l.strip() and not l.strip().startswith("#"))


def _test_to_function(test_src: str, functions) -> dict[str, str | None]:
    """test_case_NN -> the declared function it calls (first match)."""
    out = {}
    try:
        tree = ast.parse(test_src)
    except SyntaxError:
        return out
    fset = set(functions)
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"):
            called = deptree.call_names(n) & fset
            out[n.name] = sorted(called)[0] if called else None
    return out


def _safe_div(a, b):
    return round(a / b, 4) if b else None


def _grounding(attribution: list[dict]) -> dict:
    used = [a for a in attribution if a["reused"] is True]
    observed = [a for a in used if a["read"] is not None]
    grounded = sum(a["read"] for a in observed)
    return {
        "grounded_reuse_repo": _safe_div(grounded, len(attribution)),
        "reuse_grounding": _safe_div(grounded, len(observed)),
        "unread_reuse_rate": _safe_div(len(observed) - grounded, len(observed)),
        "reuse_read_coverage": _mean([a["read_coverage"] for a in observed]),
        "grounding_observed_fraction": _safe_div(len(observed), len(used)),
    }


def _with_reuse(rows: list[dict], uses: dict[str, bool | None], key: str) -> list[dict]:
    return [{**row, "reused": uses[row[key]]} for row in rows]


def _attribution_summary(rows: list[dict]) -> dict:
    counts = {
        "read_reused": 0,
        "read_not_reused": 0,
        "unread_reused": 0,
        "unread_not_reused": 0,
        "unknown": 0,
    }
    for row in rows:
        if row["read"] is None or row["reused"] is None:
            counts["unknown"] += 1
        else:
            counts[f"{'read' if row['read'] else 'unread'}_{'reused' if row['reused'] else 'not_reused'}"] += 1
    recalled = counts["read_reused"] + counts["read_not_reused"]
    unrecalled = counts["unread_reused"] + counts["unread_not_reused"]
    given_recalled = _safe_div(counts["read_reused"], recalled)
    given_unrecalled = _safe_div(counts["unread_reused"], unrecalled)
    return {
        **counts,
        "p_reuse_given_recalled": given_recalled,
        "p_reuse_given_unrecalled": given_unrecalled,
        "reuse_uplift": round(given_recalled - given_unrecalled, 4)
        if given_recalled is not None and given_unrecalled is not None else None,
    }


# --------------------------------------------------------------------------
# per round
# --------------------------------------------------------------------------

def score_round(task: bench.Task, mode: str, t: int, rdir: pathlib.Path, prev_state: dict) -> dict:
    rnd = task.round(t)
    res = json.loads((rdir / "result.json").read_text())
    out = {"round": t, "pass": bool(res.get("pass")), "submitted": bool(res.get("submitted")),
           "n_pass": res.get("n_pass", 0), "n_total": res.get("n_total", 0),
           "steps": res.get("steps"), "cost_usd": res.get("cost_usd"),
           "exit_status": res.get("exit_status")}
    out["test_pass_rate"] = _safe_div(out["n_pass"], out["n_total"]) if out["n_total"] else 0.0

    # ---------------- ground truth
    read_targets = rnd.repo_read_targets()
    gt_read = _gt_lines(read_targets)
    # the tree is the only input resolve() needs; probing for a docker image here
    # crashed scoring on dockerless machines (and docker availability says nothing
    # about whether the tree json was built)
    self_symbols = {s["symbol"] for s in rnd.self_read_targets()}
    repo_symbols = set(rnd.evidence_referenced) - self_symbols
    repo_resolved = tree_cache.resolve(task.repo, sorted(repo_symbols)) \
        if tree_cache.tree_path(task.repo).exists() else []
    resolved_by_symbol = {target["symbol"]: target for target in repo_resolved}
    source_root = "src" if task.pkg.startswith("src/") else ""
    repo_targets = []
    for symbol in sorted(repo_symbols):
        resolved = resolved_by_symbol.get(symbol, {})
        target = {"symbol": symbol, **resolved}
        if resolved:
            target["qualified_name"] = f"{reuse.module_name(resolved['path'], source_root)}.{symbol}"
        repo_targets.append(target)
    gt_repo = _gt_lines(repo_targets)

    gold_src = rnd.gold_source()
    self_targets = _self_targets(task, t, gold_src)
    for st in self_targets:
        prev_src = prev_state.get("installed", {}).get(st["prev_round"])
        rng = _func_ranges(prev_src, [st["symbol"]]).get(st["symbol"]) if prev_src else None
        st["start"], st["end"] = rng if rng else (None, None)
    gt_self = _gt_lines(self_targets)
    out["self_targets"] = self_targets

    # ---------------- explorer
    events = []
    ep = rdir / "read_events.json"
    read_observed = ep.is_file()
    if read_observed:
        events = json.loads(ep.read_text())
    viewed = _agent_view_lines(events, task.repo)
    read_target_rows = _target_read_rows(read_targets, viewed, read_observed)
    repo_read_rows = _target_read_rows(repo_targets, viewed, read_observed)
    self_read_rows = _target_read_rows(self_targets, viewed, read_observed)
    explorer = None
    if read_observed or (rdir / "traj.json").exists():
        opened = {e["path"] for e in events if e["channel"] in ("view", "search", "list")}
        gt_files = {p for p, _ in gt_read} | {p for p, _ in gt_self}
        active_lines = len(viewed)
        explorer = {
            "recall_read": _target_recall(read_target_rows, read_observed),
            "recall_repo": _target_recall(repo_read_rows, read_observed),
            "recall_self": _target_recall(self_read_rows, read_observed),
            "recall_read_line_coverage": _line_coverage(read_targets, viewed, read_observed),
            "recall_repo_line_coverage": _line_coverage(repo_targets, viewed, read_observed),
            "recall_self_line_coverage": _line_coverage(self_targets, viewed, read_observed),
            "hit_file": _safe_div(len(gt_files & opened), len(gt_files)) if read_observed and gt_files else None,
            "ctx_eff": _safe_div(len((gt_read | gt_self) & viewed), active_lines) if active_lines else None,
            "rediscovery": _safe_div(len(viewed & prev_state["seen"]), active_lines) if active_lines else None,
            "n_files_opened": len(opened), "n_lines_viewed": active_lines,
            "n_view_events": sum(1 for e in events if e["channel"] == "view"),
            "n_search_events": sum(1 for e in events if e["channel"] == "search"),
            "n_passive_events": sum(1 for e in events if e["channel"] == "passive"),
            "gt_targets_read": len(read_target_rows),
            "gt_targets_repo": len(repo_read_rows),
            "gt_targets_self": len(self_read_rows),
            "gt_lines_read": len(gt_read), "gt_lines_repo": len(gt_repo), "gt_lines_self": len(gt_self),
            "per_target": read_target_rows,
            "target_reads": {
                "read": read_target_rows,
                "repo": repo_read_rows,
                "self": self_read_rows,
            },
        }
        prev_state["seen"] |= viewed
    out["explorer"] = explorer

    # ---------------- executor
    executor = None
    attribution = _with_reuse(
        repo_read_rows, {symbol: None for symbol in repo_symbols}, "symbol",
    )
    self_attribution = _with_reuse(
        self_read_rows, {target["qualified_name"]: None for target in self_targets}, "qualified_name",
    )
    sol_p = rdir / "solution.py"
    if sol_p.exists():
        src = sol_p.read_text()
        previous = [s["qualified_name"] for s in self_targets]
        uses = reuse.resolve_uses(src, [*sorted(repo_symbols), *previous])
        repo_uses = {s: uses[s] for s in sorted(repo_symbols)}
        self_uses = {s: uses[s] for s in previous}
        try:
            defined = deptree.defined_functions(src)
        except SyntaxError:
            defined = set()
        tests_map = _test_to_function(rnd.test.read_text(), rnd.functions)
        per_fn: dict[str, list[int]] = {}
        for c in res.get("per_case", []):
            fn = tests_map.get(c["test"])
            if fn:
                per_fn.setdefault(fn, [0, 0])
                per_fn[fn][1] += 1
                per_fn[fn][0] += c["status"] == "PASSED"
        attribution = _with_reuse(repo_read_rows, repo_uses, "symbol")
        self_attribution = _with_reuse(self_read_rows, self_uses, "qualified_name")
        executor = {
            "reuse_repo": _safe_div(sum(v is True for v in repo_uses.values()), len(repo_uses)),
            "reused_repo": sorted(s for s, v in repo_uses.items() if v is True),
            "missed_repo": sorted(s for s, v in repo_uses.items() if v is False),
            "unknown_repo": sorted(s for s, v in repo_uses.items() if v is None),
            "reuse_repo_unknown_rate": _safe_div(sum(v is None for v in repo_uses.values()), len(repo_uses)),
            "reuse_self": _safe_div(sum(v is True for v in self_uses.values()), len(self_uses)),
            "reused_self": sorted(s for s, v in self_uses.items() if v is True),
            "missed_self": sorted(s for s, v in self_uses.items() if v is False),
            "unknown_self": sorted(s for s, v in self_uses.items() if v is None),
            "reuse_self_unknown_rate": _safe_div(sum(v is None for v in self_uses.values()), len(self_uses)),
            "loc": _loc(src), "gold_loc": _loc(gold_src), "bloat": _safe_div(_loc(src), _loc(gold_src)),
            "defines_all_functions": set(rnd.functions) <= defined,
            "per_function_pass": {fn: _safe_div(p, n) for fn, (p, n) in per_fn.items()},
            "attribution": attribution,
            "self_attribution": self_attribution,
            **_grounding(attribution),
        }
        prev_state.setdefault("installed", {})[t] = src
    else:
        prev_state.setdefault("installed", {})[t] = None
    if mode == "teacher_forcing":
        # the next round will see gold, not the agent's file
        prev_state["installed"][t] = rnd.gold_source()
    out["executor"] = executor
    out["repo_attribution"] = attribution
    out["self_attribution"] = self_attribution
    return out


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------

def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 4) if xs else None


def aggregate(per_task: dict, mode: str) -> dict:
    tasks = {tid: v[mode] for tid, v in per_task.items() if mode in v and v[mode]}
    if not tasks:
        return {}
    max_r = max(r["round"] for rs in tasks.values() for r in rs)
    # Primary metrics, SWE-style, every round scored independently, no fail-stop:
    #   resolved_rate  share of rounds whose tests all pass        (binary, = Resolved Rate)
    #   passed_rate    mean over rounds of passed/total assertions (soft,   = Passed Rate)
    # plus the same two at task level (task resolved = all its rounds resolved;
    # task passed = mean of its rounds) and broken out by round index.
    all_rounds = [r for rounds in tasks.values() for r in rounds]
    resolved_rate = _safe_div(sum(r["pass"] for r in all_rounds), len(all_rounds))
    passed_rate = _mean([r["test_pass_rate"] for r in all_rounds])
    task_resolved = _safe_div(sum(all(r["pass"] for r in rs) for rs in tasks.values()), len(tasks))
    task_passed = _mean([_mean([r["test_pass_rate"] for r in rs]) for rs in tasks.values()])
    resolved_at, passed_at = {}, {}
    for t in range(1, max_r + 1):
        rs = [r for r in all_rounds if r["round"] == t]
        resolved_at[t] = _safe_div(sum(r["pass"] for r in rs), len(rs))
        passed_at[t] = _mean([r["test_pass_rate"] for r in rs])

    def col(section, key, t=None):
        vals = []
        for rounds in tasks.values():
            for r in rounds:
                if t is not None and r["round"] != t:
                    continue
                s = r.get(section)
                if s and s.get(key) is not None:
                    vals.append(s[key])
        return _mean(vals)

    by_round = {t: {"resolved": resolved_at[t], "passed": passed_at[t],
                    "n": sum(1 for r in all_rounds if r["round"] == t),
                    "recall_read": col("explorer", "recall_read", t), "recall_repo": col("explorer", "recall_repo", t),
                    "recall_self": col("explorer", "recall_self", t),
                    "recall_read_line_coverage": col("explorer", "recall_read_line_coverage", t),
                    "recall_repo_line_coverage": col("explorer", "recall_repo_line_coverage", t),
                    "recall_self_line_coverage": col("explorer", "recall_self_line_coverage", t),
                    "hit_file": col("explorer", "hit_file", t),
                    "ctx_eff": col("explorer", "ctx_eff", t), "rediscovery": col("explorer", "rediscovery", t),
                    "reuse_repo": col("executor", "reuse_repo", t), "reuse_self": col("executor", "reuse_self", t),
                    **{k: col("executor", k, t) for k in GROUNDING_METRICS},
                    "bloat": col("executor", "bloat", t),
                    "steps": _mean([r["steps"] for rounds in tasks.values() for r in rounds
                                    if r["round"] == t and r.get("steps") is not None])}
                for t in range(1, max_r + 1)}

    # relations: function-level repository recall vs test_pass_rate
    pairs = [(r["explorer"]["recall_repo"], r["test_pass_rate"]) for rounds in tasks.values() for r in rounds
             if r.get("explorer") and r["explorer"].get("recall_repo") is not None]
    rel = {"recall_metric": "recall_repo", "n_pairs": len(pairs)}
    if len(pairs) >= 3:
        xs, ys = zip(*pairs)
        mx, my = statistics.fmean(xs), statistics.fmean(ys)
        cov = sum((x - mx) * (y - my) for x, y in pairs)
        vx = sum((x - mx) ** 2 for x in xs); vy = sum((y - my) ** 2 for y in ys)
        rel["pearson_r"] = round(cov / (vx * vy) ** 0.5, 4) if vx and vy else None
        med = statistics.median(xs)
        lo = [y for x, y in pairs if x <= med]; hi = [y for x, y in pairs if x > med]
        rel["non_vacuity"] = {"median_rec": round(med, 4), "pass_rate_low_rec": _mean(lo),
                              "pass_rate_high_rec": _mean(hi), "n_low": len(lo), "n_high": len(hi)}

    repo_attribution = [
        row
        for rounds in tasks.values()
        for result in rounds
        for row in result.get(
            "repo_attribution", (result.get("executor") or {}).get("attribution", []),
        )
    ]
    self_attribution = [
        row
        for rounds in tasks.values()
        for result in rounds
        for row in result.get(
            "self_attribution", (result.get("executor") or {}).get("self_attribution", []),
        )
    ]

    return {
        "n_tasks": len(tasks), "n_rounds": len(all_rounds),
        "resolved_rate": resolved_rate, "passed_rate": passed_rate,
        "task_resolved_rate": task_resolved, "task_passed_rate": task_passed,
        "explorer": {k: col("explorer", k) for k in (
            "recall_read", "recall_repo", "recall_self",
            "recall_read_line_coverage", "recall_repo_line_coverage", "recall_self_line_coverage",
            "hit_file", "ctx_eff", "rediscovery", "n_files_opened", "n_lines_viewed",
        )},
        "executor": {k: col("executor", k) for k in ("reuse_repo", "reuse_self", "bloat", *GROUNDING_METRICS)},
        "by_round": by_round,
        "relations": rel,
        "attribution": _attribution_summary(repo_attribution),
        "self_attribution": _attribution_summary(self_attribution),
    }


def score_run(run_dir: pathlib.Path, output_name: str = "metrics.json") -> dict:
    if pathlib.PurePath(output_name).name != output_name or not output_name.endswith(".json"):
        raise ValueError("metrics output must be a JSON filename in the run directory")
    manifest, benchmark, tasks = bench.resolve_complete_run(run_dir)
    unknown_modes = set(manifest["modes"]) - set(MODES)
    if unknown_modes:
        raise ValueError(f"unsupported modes in run manifest: {sorted(unknown_modes)}")
    per_task: dict = {}
    for task in tasks:
        task_dir = run_dir / task.task_id
        for mode in manifest["modes"]:
            state = {"seen": set(), "installed": {}}
            rounds = [
                score_round(task, mode, rnd.number,
                            task_dir / mode / f"round{rnd.number}", state)
                for rnd in task.rounds
            ]
            per_task.setdefault(task.task_id, {})[mode] = rounds
    metrics = {"run_id": manifest.get("run_id"), "benchmark": benchmark.identity,
               "agent": manifest.get("agent"), "agent_info": manifest.get("agent_info"),
               "modes": {}, "per_task": per_task,
               "continuation": manifest.get("continuation"),
               "metric_semantics_version": 6,
               "recall_metric_version": 5,
               "reuse_metric_version": 4,
               "scorer_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
               "recall_definition": "equal-weight target functions/symbols; recalled iff active view/search overlaps at least one target body line",
               "recall_unknown_definition": "missing read telemetry is unknown; with telemetry, an unlocatable target remains in the denominator with no recall credit",
               "line_coverage_definition": "line-weighted reading depth retained only in *_line_coverage diagnostics",
               "reuse_definition": "value-reference name matching, excluding import-only and obvious local bindings; method receiver types are not resolved",
               "self_target_definition": "shared recall_self/reuse_self targets: declared functions from any earlier round with value-reference name matches in current gold; no transitive call expansion",
               "grounding_definition": "active source-read overlap, not comprehension or prompt exposure",
               "grounding_denominator": "name-matched reused symbols with observed read status",
               "aggregation": "macro mean over rounds with defined metric"}
    for mode in MODES:
        agg = aggregate(per_task, mode)
        if agg:
            metrics["modes"][mode] = agg
    output_path = run_dir / output_name
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    temporary.write_text(json.dumps(metrics, indent=1, default=str))
    temporary.replace(output_path)
    return metrics


def print_summary(metrics: dict):
    print(f"run {metrics['run_id']}  agent={metrics['agent']}")
    for mode, m in metrics["modes"].items():
        print(f"\n== {mode}: {m['n_tasks']} tasks / {m['n_rounds']} rounds")
        print(f"   ROUND  resolved={m['resolved_rate']}  passed={m['passed_rate']}"
              f"   TASK  resolved={m['task_resolved_rate']}  passed={m['task_passed_rate']}")
        print("   by round: " + "  ".join(
            f"r{t}: {v['resolved']}/{v['passed']} (n={v['n']})" for t, v in m["by_round"].items()))
        ex = m["explorer"]
        print(f"   explorer  recall_read={ex['recall_read']}  recall_repo={ex['recall_repo']}  recall_self={ex['recall_self']}"
              f"  hit_file={ex['hit_file']}  ctx_eff={ex['ctx_eff']}  rediscovery={ex['rediscovery']}")
        print(f"   line coverage  read={ex['recall_read_line_coverage']}  repo={ex['recall_repo_line_coverage']}"
              f"  self={ex['recall_self_line_coverage']}")
        xe = m["executor"]
        print(f"   executor  reuse_repo={xe['reuse_repo']}  reuse_self={xe['reuse_self']}  bloat={xe['bloat']}")
        print(f"   unscorable  repo={xe['reuse_repo_unknown_rate']}  self={xe['reuse_self_unknown_rate']}")
        print(f"   grounding  coverage={xe['grounded_reuse_repo']}  among_reused={xe['reuse_grounding']}"
              f"  unread={xe['unread_reuse_rate']}  source_coverage={xe['reuse_read_coverage']}")
        print(f"   repo recall/reuse {m['attribution']}")
        print(f"   self recall/reuse {m['self_attribution']}")
        if m["relations"].get("pearson_r") is not None:
            print(f"   recall_repo~pass r={m['relations']['pearson_r']}  non-vacuity {m['relations']['non_vacuity']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--output", default="metrics.json")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    run_dir = RUNS_ROOT / args.run_id
    if not run_dir.is_dir():
        sys.exit(f"no run at {run_dir}")
    try:
        metrics = score_run(run_dir, args.output)
    except ValueError as exc:
        sys.exit(str(exc))
    if args.json:
        print(json.dumps(metrics, indent=1, default=str))
    else:
        print_summary(metrics)
        print(f"\nwritten: {run_dir / args.output}")


if __name__ == "__main__":
    main()
