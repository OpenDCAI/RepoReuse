#!/usr/bin/env bash
# Build the evaluation image for one repo (or `all`).
#
#   evalkit/images/build.sh seaborn
#   evalkit/images/build.sh all
#   SCRUB=0 evalkit/images/build.sh seaborn        # control image: reporeuse:seaborn-noscrub
#   PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple evalkit/images/build.sh seaborn
#
# Steps: fetch_repo.sh (host, uses http(s)_proxy) -> build context with the
# checkout (no .git in strict mode) + generated install.sh -> docker build.
# Full build output streams to evalkit/logs/build_<repo>.log.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$HERE/../.." && pwd)"          # repository root
LOGS="$PROJECT_ROOT/logs"; mkdir -p "$LOGS"
CACHE="$(PYTHONPATH="$PROJECT_ROOT" python3 -c 'from evalkit import CACHE_ROOT; print(CACHE_ROOT)')"

repo="${1:?usage: build.sh <repo|all>}"
SCRUB="${SCRUB:-1}"
PIP_INDEX_URL="${PIP_INDEX_URL:-}"
APT_MIRROR="${APT_MIRROR:-}"

build_one() {
    local r="$1" ctx tag src
    tag="reporeuse:$r"; [[ "$SCRUB" == "1" ]] || tag="reporeuse:$r-noscrub"
    echo "### building $tag"

    FULL=$([[ "$SCRUB" == "1" ]] && echo 0 || echo 1) "$HERE/fetch_repo.sh" "$r"
    src="$CACHE/src/$r"

    # Conda packages are system libraries or ABI-pinned builds (matplotlib's
    # freetype/qhull/pkg-config, scikit-learn's numpy/scipy/cython). There is no
    # faithful pip translation, so refuse rather than build an image that
    # silently disagrees with the pin table.
    local conda_pkgs
    conda_pkgs="$(python3 -c "
import sys; sys.argv=['x']
sys.path.insert(0, '$PROJECT_ROOT')
from evalkit.images.gen_install import conda_packages
print(conda_packages('$r'))
")"
    if [[ -n "${conda_pkgs// /}" ]]; then
        echo "### $r needs conda packages ($conda_pkgs); the docker backend cannot" >&2
        echo "### build it. Use the local backend: python -m evalkit.local.setup $r" >&2
        return 1
    fi

    ctx="$(mktemp -d)"
    local args=(--build-arg "SCRUB=$SCRUB")
    while IFS= read -r pair; do
        [[ -n "$pair" ]] && args+=(--build-arg "$pair")
    done < <(python3 "$HERE/gen_install.py" "$r" "$ctx")
    cp "$HERE/scrub.sh" "$HERE/Dockerfile" "$ctx/"
    mkdir -p "$ctx/repo"
    if [[ "$SCRUB" == "1" ]]; then
        rsync -a --exclude .git "$src/" "$ctx/repo/"
        args+=(--build-arg NEED_APT=0)
    else
        rsync -a "$src/" "$ctx/repo/"
        args+=(--build-arg NEED_APT=1 --build-arg "APT_MIRROR=$APT_MIRROR")
    fi
    [[ -n "$PIP_INDEX_URL" ]] && args+=(--build-arg "PIP_INDEX_URL=$PIP_INDEX_URL")

    local t0=$SECONDS log="$LOGS/build_${r}.log"
    echo "### context: $(du -sh "$ctx/repo" | cut -f1) repo; full log: $log"
    docker build --progress=plain "${args[@]}" -t "$tag" "$ctx" > "$log" 2>&1 || {
        echo "### BUILD FAILED ($tag); last lines:"; grep -E "^#[0-9]+ (ERROR|[0-9.]+ )" "$log" | tail -25; rm -rf "$ctx"; return 1; }
    rm -rf "$ctx"
    grep -E "^#[0-9]+ [0-9.]+ (scrub:|[0-9]+ passed)" "$log" | tail -3
    echo "### $tag built in $((SECONDS - t0))s  size=$(docker image inspect "$tag" --format '{{.Size}}' | awk '{printf "%.2f GB", $1/1e9}')"
}

if [[ "$repo" == "all" ]]; then
    # From the task package, not a literal list: the set of repositories changes
    # with the benchmark, and a stale list would skip new ones silently.
    mapfile -t ALL < <(PYTHONPATH="$PROJECT_ROOT" python3 -c '
from evalkit.bench import load_repos
print("\n".join(sorted(load_repos())))')
    [[ ${#ALL[@]} -gt 0 ]] || { echo "### no repositories in the task package" >&2; exit 1; }
    for r in "${ALL[@]}"; do build_one "$r" || true; done
else
    build_one "$repo"
fi
