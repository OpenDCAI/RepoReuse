# One image per repository, built from the task package's setup/repos.json.
#
#   evalkit/images/build.sh seaborn          # strict (default): no git history, repo tests removed
#   SCRUB=0 evalkit/images/build.sh seaborn  # control image: full history + tests kept, git installed
#
# Network here is ~100 KB/s, so the build downloads as little as possible:
#   * the repo is fetched on the HOST (fetch_repo.sh) and COPYed in -- no git
#     clone, and in strict mode no git at all (the runner snapshots file changes
#     against a hash manifest instead of `git status`)
#   * no apt in strict mode; the full python image is used throughout, since it
#     already ships the compiler several repos need for their C/Cython extensions
#   * pip installs only the pinned packages from repos.json
#
# Layers: base -> COPY repo -> install.sh -> verify_cmd -> scrub.sh
ARG PY=3.9
ARG BASE_SUFFIX=-slim
FROM python:${PY}${BASE_SUFFIX}

ARG COMMIT
ARG SCRUB=1
ARG TESTS_PATH
ARG VERIFY_CMD
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG NEED_APT=0
ARG APT_MIRROR=""
ENV PIP_INDEX_URL=${PIP_INDEX_URL} \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PAGER=cat MANPAGER=cat LESS=-R TQDM_DISABLE=1 PIP_PROGRESS_BAR=off

# Control images only: git for `git log` realism. Strict images skip apt entirely.
RUN if [ "$NEED_APT" = "1" ]; then \
      if [ -n "$APT_MIRROR" ]; then \
        sed -i "s#deb.debian.org#$APT_MIRROR#g; s#security.debian.org#$APT_MIRROR#g" \
            /etc/apt/sources.list.d/debian.sources 2>/dev/null || true; fi; \
      apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
      && rm -rf /var/lib/apt/lists/*; \
    fi

WORKDIR /testbed
COPY repo/ /testbed/
COPY evalkit_repo.json /evalkit/repo.json

# requirements.txt is always present (empty unless this repo installs from one),
# because a COPY cannot be conditional.
COPY install.sh /tmp/install.sh
COPY requirements.txt /tmp/requirements.txt
RUN bash /tmp/install.sh && rm /tmp/install.sh /tmp/requirements.txt

# The repository's own smoke test, run BEFORE the tests directory is removed.
# A failure here is an environment problem, not a task problem.
RUN sh -c "$VERIFY_CMD" > /tmp/verify.log 2>&1 || true; \
    tail -3 /tmp/verify.log; \
    grep -qE "[0-9]+ passed" /tmp/verify.log \
      || { echo "verify_cmd failed:"; tail -30 /tmp/verify.log; exit 1; }

COPY scrub.sh /tmp/scrub.sh
RUN bash /tmp/scrub.sh "$TESTS_PATH" "$SCRUB" "$COMMIT"; rm -f /tmp/scrub.sh /tmp/verify.log

CMD ["bash"]
