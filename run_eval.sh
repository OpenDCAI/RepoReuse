#!/usr/bin/env bash
# One entry point for the whole evaluation: credentials -> backend -> self-check
# -> run -> score. Fill in .env.local (copy .env.example) and run this.
#
#   ./run_eval.sh --smoke        # 3 seaborn tasks, proves the wiring
#   ./run_eval.sh                # mini-swe, all tasks
#   ./run_eval.sh --agents mini-swe,opencode     # both harnesses
#
# Everything it does is re-runnable: an interrupted run continues in place when
# called with the same --run-id, and finished stages are skipped.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"            # repository root

AGENTS="mini-swe"
REPOS=""
TASKS=""
LIMIT=""
WORKERS=4
BACKEND="local"
RUN_ID=""
ENV_FILE="$HERE/.env.local"
DO_SETUP=1
DO_SELFCHECK=1
DRY_RUN=0
EXTRA=()

say() { printf '\n### %s\n' "$*"; }
warn() { printf '### WARNING: %s\n' "$*" >&2; }
die() { printf '### ERROR: %s\n' "$*" >&2; exit 1; }

usage() {
    sed -n '2,7p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    cat <<'EOF'

Options
  --agents LIST     comma list: mini-swe | opencode                       (default mini-swe)
  --repos LIST      comma list of repositories (default: all in the bench package)
  --tasks LIST      comma list of task ids (overrides --repos)
  --limit N         first N tasks after filtering
  --smoke           --repos seaborn --limit 3
  --workers N       parallel (task, mode) chains (default 4)
  --backend NAME    local (conda/venv per repo, no docker) | docker          (default local)
  --run-id ID       only valid with a single agent; default full_<agent>_<ts>
  --env FILE        credentials file to source (default <repo>/.env.local)
  --skip-setup      assume the per-repo backend is already built
  --skip-selfcheck  skip the free gold/null sanity runs
  --dry-run         print the plan and exact commands; skip network, setup, and evaluation
  -- ARGS...        everything after -- is forwarded to evalkit.runner verbatim
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --agents) AGENTS="$2"; shift 2 ;;
        --repos) REPOS="$2"; shift 2 ;;
        --tasks) TASKS="$2"; shift 2 ;;
        --limit) LIMIT="$2"; shift 2 ;;
        --smoke) REPOS="seaborn"; LIMIT=3; shift ;;
        --workers) WORKERS="$2"; shift 2 ;;
        --backend) BACKEND="$2"; shift 2 ;;
        --run-id) RUN_ID="$2"; shift 2 ;;
        --env) ENV_FILE="$2"; shift 2 ;;
        --skip-setup) DO_SETUP=0; shift ;;
        --skip-selfcheck) DO_SELFCHECK=0; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --) shift; EXTRA=("$@"); break ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; die "unknown option $1" ;;
    esac
done

[[ "$BACKEND" == "local" || "$BACKEND" == "docker" ]] || die "--backend must be local or docker"

IFS=',' read -r -a AGENT_LIST <<< "$AGENTS"
if [[ -n "$RUN_ID" && ${#AGENT_LIST[@]} -gt 1 ]]; then
    die "--run-id fixes one run; with several agents let the script name them"
fi

# ---- 1. credentials: the only thing a collaborator has to fill in
if [[ -f "$ENV_FILE" ]]; then
    say "configuration: $ENV_FILE"
    set -a; source "$ENV_FILE"; set +a
else
    warn "no $ENV_FILE; relying on variables already exported in this shell"
    [[ -f "$HERE/.env.example" ]] && warn "template: cp .env.example .env.local && \$EDITOR .env.local"
fi

if [[ "$DRY_RUN" == 0 ]]; then
    for v in EVAL_MODEL_NAME EVAL_API_BASE EVAL_API_KEY; do
        [[ -n "${!v:-}" ]] || die "$v is not set -- fill it in $ENV_FILE (see .env.example)"
    done
    case "$EVAL_API_BASE" in
        *chat/completions*|*responses) die "EVAL_API_BASE must stop at /v1; the clients append the endpoint themselves" ;;
    esac

    # The gateway answers now with this key, instead of failing halfway through a run.
    say "probing $EVAL_API_BASE/models"
    if models="$(curl -fsS --max-time 30 "$EVAL_API_BASE/models" -H "Authorization: Bearer $EVAL_API_KEY" 2>&1)"; then
        bare="${EVAL_MODEL_NAME#openai/}"
        if grep -q "\"$bare\"" <<< "$models"; then
            printf '    %s is served\n' "$bare"
        else
            warn "$bare is not in /models; the gateway may still route it, but a 404 later means this"
        fi
    else
        die "gateway unreachable or key rejected: $models"
    fi
else
    say "dry-run: skipping credentials and gateway probe"
fi

# ---- 2. host side: venv, deps, bench package
if [[ -x "$HERE/.venv/bin/python" ]]; then
    PY="$HERE/.venv/bin/python"
elif [[ "$DRY_RUN" == 1 ]]; then
    PY="$(command -v python3 || true)"
    [[ -n "$PY" ]] || die "python3 is required to inspect the benchmark"
else
    say "bootstrapping (venv + deps + unit tests)"
    bash "$HERE/server-setup.sh"
    PY="$HERE/.venv/bin/python"
fi
cd "$HERE"

BENCH="$("$PY" -c 'from evalkit import BENCH_ROOT; print(BENCH_ROOT)')"
[[ -d "$BENCH" ]] || die "no benchmark package at $BENCH; drop it there or set EVALKIT_BENCH"
RUNS_ROOT="$("$PY" -c 'from evalkit import RUNS_ROOT; print(RUNS_ROOT)')"

if [[ -n "$TASKS" ]]; then
    SELECT=(--tasks "$TASKS")
    REPO_LIST="$("$PY" - "$TASKS" <<'PY'
import sys
print(",".join(sorted({t.split("_", 1)[0] for t in sys.argv[1].split(",")})))
PY
)"
else
    SELECT=()
    [[ -n "$REPOS" ]] && SELECT=(--repos "$REPOS")
    REPO_LIST="$("$PY" - "${REPOS:-}" <<'PY'
import sys
from evalkit import bench
want = [r for r in sys.argv[1].split(",") if r]
print(",".join(sorted({t.repo for t in bench.iter_tasks(repos=want or None)})))
PY
)"
fi
[[ -n "$LIMIT" ]] && SELECT+=(--limit "$LIMIT")
[[ -n "$REPO_LIST" ]] || die "no tasks selected"

# ---- 4. the harnesses that are subprocesses must exist before we spend an hour
for a in "${AGENT_LIST[@]}"; do
    binary=""
    case "${a%%:*}" in
        opencode) binary="opencode" ;;
        mini-swe|gold|null|oracle) ;;
        *) die "unknown agent ${a}" ;;
    esac
    if [[ -n "$binary" ]] && ! command -v "$binary" >/dev/null; then
        [[ "$DRY_RUN" == 1 ]] && warn "$binary is not on PATH" \
            || die "$binary is not on PATH; install it before running this harness"
    fi
    if [[ "$BACKEND" == "docker" && "${a%%:*}" == "opencode" ]]; then
        die "opencode is a subprocess harness: it runs on --backend local only"
    fi
done

STAMP="$(date +%Y%m%dT%H%M%S)"
PLAN=()
for a in "${AGENT_LIST[@]}"; do
    PLAN+=("${a}|${RUN_ID:-full_${a%%:*}_${STAMP}}")
done

say "plan"
printf '    backend   %s\n    bench     %s\n    repos     %s\n    workers   %s\n' \
    "$BACKEND" "$BENCH" "$REPO_LIST" "$WORKERS"
for p in "${PLAN[@]}"; do
    IFS='|' read -r a rid <<< "$p"
    printf '    run       %-12s -> %s\n' "$a" "$rid"
done

run_cmd() {
    printf '    $ %s\n' "$*"
    [[ "$DRY_RUN" == 1 ]] || "$@"
}

# ---- 5. per-repo backend (idempotent; minutes the first time, seconds after)
if [[ "$DO_SETUP" == 1 ]]; then
    say "backend: $BACKEND"
    IFS=',' read -r -a REPO_ARR <<< "$REPO_LIST"
    if [[ "$BACKEND" == "local" ]]; then
        run_cmd "$PY" -m evalkit.local.setup "${REPO_ARR[@]}"
    else
        for r in "${REPO_ARR[@]}"; do run_cmd evalkit/images/build.sh "$r"; done
    fi
fi

# ---- 6. self-check: costs no API calls and separates "env broken" from "agent bad"
check_rounds() {   # <run_dir> pass|fail
    "$PY" - "$1" "$2" <<'PY'
import json, pathlib, sys
results = json.loads((pathlib.Path(sys.argv[1]) / "eval_results.json").read_text())
want = sys.argv[2] == "pass"
rounds = [r for task in results["tasks"].values() for mode in task.values() for r in mode.values()]
bad = [r for r in rounds if bool(r.get("pass")) is not want]
if not rounds:
    sys.exit("no rounds ran")
if bad:
    sys.exit(f"{len(bad)}/{len(rounds)} rounds did not {sys.argv[2]}: "
             + ", ".join(f"{r['task_id']} round{r['round']}" for r in bad[:5]))
print(f"    {len(rounds)} rounds, all {sys.argv[2]}")
PY
}

# The oracle reads exactly the ground-truth locations, so anything below 1.0 is
# the trajectory parser dropping events rather than the agent missing code --
# which is the failure this probe exists to catch, and which no pass rate shows.
check_recall_read() {   # <run_dir>
    "$PY" - "$1" <<'PY'
import json, pathlib, sys
metrics = json.loads((pathlib.Path(sys.argv[1]) / "metrics.json").read_text())
rounds = [r for task in metrics["per_task"].values() for mode in task.values() for r in mode]
bad = [r for r in rounds if (r["explorer"].get("recall_read") or 0.0) < 1.0]
if not rounds:
    sys.exit("no rounds scored")
if bad:
    sys.exit(f"{len(bad)}/{len(rounds)} rounds scored recall_read < 1.0: "
             + ", ".join(f"round{r['round']}={r['explorer'].get('recall_read')}" for r in bad[:5])
             + " -- the oracle read every ground-truth location, so this is the"
               " trajectory parser losing read events")
print(f"    {len(rounds)} rounds, all recall_read = 1.0")
PY
}

if [[ "$DO_SELFCHECK" == 1 ]]; then
    say "self-check (no API calls)"
    first_task="$("$PY" - "$REPO_LIST" <<'PY'
import sys
from evalkit import bench
print(next(iter(bench.iter_tasks(repos=sys.argv[1].split(",")))).task_id)
PY
)"
    PROBES=(gold:pass null:fail)
    # The oracle drives the real mini-swe-agent loop with a scripted model, so it
    # needs the package even though it spends no API call.
    if "$PY" -c 'import minisweagent' 2>/dev/null; then
        PROBES+=(oracle:pass)
    else
        warn "mini-swe-agent is not installed: skipping the oracle probe (the one that checks the trajectory parser)"
    fi
    for probe in "${PROBES[@]}"; do
        agent="${probe%%:*}"; want="${probe##*:}"
        rid="selfcheck_${agent}_${STAMP}"
        run_cmd "$PY" -m evalkit.runner --backend "$BACKEND" --agent "$agent" \
            --tasks "$first_task" --run-id "$rid"
        if [[ "$DRY_RUN" == 0 ]]; then
            check_rounds "$RUNS_ROOT/$rid" "$want" \
                || die "$agent self-check failed: gold must pass, null must fail and the oracle must read everything before a measured run means anything"
            if [[ "$agent" == "oracle" ]]; then
                run_cmd "$PY" -m evalkit.score --run-id "$rid" >/dev/null
                check_recall_read "$RUNS_ROOT/$rid" \
                    || die "oracle self-check failed: read events are being lost between the trajectory and the scorer"
            fi
        fi
    done
fi

# ---- 7. the measured runs
for p in "${PLAN[@]}"; do
    IFS='|' read -r a rid <<< "$p"
    say "run $rid  ($a)"
    run_cmd "$PY" -m evalkit.runner --backend "$BACKEND" --agent "$a" \
        --modes self_invoking --workers "$WORKERS" --run-id "$rid" \
        ${SELECT[@]+"${SELECT[@]}"} ${EXTRA[@]+"${EXTRA[@]}"}
done

# ---- 8. dependency trees (recall_repo needs them) + metrics
say "dependency trees"
IFS=',' read -r -a REPO_ARR <<< "$REPO_LIST"
run_cmd "$PY" -m evalkit.tree_cache "${REPO_ARR[@]}"

for p in "${PLAN[@]}"; do
    IFS='|' read -r a rid <<< "$p"
    say "score $rid"
    run_cmd "$PY" -m evalkit.score --run-id "$rid"
done

say "done"
for p in "${PLAN[@]}"; do
    IFS='|' read -r a rid <<< "$p"
    printf '    %s\n' "$RUNS_ROOT/$rid/metrics.json"
done
