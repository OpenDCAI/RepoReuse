#!/usr/bin/env bash
# Fetch one repo at its pinned commit into evalkit_cache/src/<repo> on the HOST.
#
#   evalkit/images/fetch_repo.sh seaborn            # depth-1 fetch of the exact commit
#   FULL=1 evalkit/images/fetch_repo.sh seaborn     # full clone (for --no-scrub control images)
#   EVALKIT_FETCH_DST=/path/to/checkout ...         # override the destination
#
# Done on the host rather than inside `docker build` because the container
# network here is throttled; the host can use the local proxy (honours
# http(s)_proxy). The checkout is COPYed into the image without .git.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$HERE/../.." && pwd)"          # repository root
repo="${1:?usage: fetch_repo.sh <repo>}"
FULL="${FULL:-0}"

read -r url commit cache < <(PYTHONPATH="$PROJECT_ROOT" python3 - "$repo" <<'PY'
import json, sys
from evalkit import BENCH_ROOT, CACHE_ROOT
c = json.load(open(BENCH_ROOT / "setup" / "repos.json"))[sys.argv[1]]
print(c["url"], c["commit"], CACHE_ROOT)
PY
)
# The conda backend keeps its checkout elsewhere (local/repos/<repo>), and the
# env's editable install points at that exact path, so the destination has to be
# overridable rather than derived from the cache root.
dst="${EVALKIT_FETCH_DST:-$cache/src/$repo}"
have=""
if [[ -d "$dst/.git" ]]; then have="$(git -C "$dst" rev-parse HEAD 2>/dev/null)"
elif [[ -f "$dst/.evalkit_commit" ]]; then have="$(cat "$dst/.evalkit_commit")"; fi
if [[ "$have" == "$commit" ]]; then
    if [[ "$FULL" == "1" && ! -d "$dst/.git" ]]; then
        echo "$repo: archive checkout present; FULL=1 needs a real clone -> refetching"
    elif [[ "$FULL" == "1" && "$(git -C "$dst" rev-list --count HEAD)" == "1" ]]; then
        echo "$repo: shallow checkout present; FULL=1 requested -> re-fetching full history"
        git -C "$dst" fetch -q --unshallow origin 2>/dev/null || git -C "$dst" fetch -q origin
        echo "$repo: already at ${commit:0:12} ($dst)"; exit 0
    else
        echo "$repo: already at ${commit:0:12} ($dst)"; exit 0
    fi
fi
rm -rf "$dst"; mkdir -p "$dst"
s=$SECONDS
if [[ "$FULL" == "1" ]]; then
    git init -q "$dst" && git -C "$dst" remote add origin "$url" && git -C "$dst" fetch -q origin
    git -C "$dst" checkout -q --detach "$commit"
elif git init -q "$dst" && git -C "$dst" remote add origin "$url" \
     && git -C "$dst" fetch -q --depth 1 origin "$commit" 2>/dev/null; then
    git -C "$dst" checkout -q --detach FETCH_HEAD
else
    # GitHub refuses depth-1 fetches of commits not reachable from a ref
    # ("not our ref"); the archive endpoint serves any commit as a tarball.
    echo "$repo: depth-1 fetch refused; downloading archive tarball"
    rm -rf "$dst"; mkdir -p "$dst"
    archive="${url%.git}/archive/${commit}.tar.gz"
    curl -fsSL --retry 3 "$archive" | tar -xz -C "$dst" --strip-components=1
    echo "$commit" > "$dst/.evalkit_commit"
fi
if [[ -d "$dst/.git" ]]; then
    [[ "$(git -C "$dst" rev-parse HEAD)" == "$commit" ]] || { echo "HEAD != $commit"; exit 1; }
fi
echo "$repo: fetched ${commit:0:12} in $((SECONDS - s))s -> $dst ($(du -sh "$dst" | cut -f1))"
