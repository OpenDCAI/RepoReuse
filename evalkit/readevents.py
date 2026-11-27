"""Turn a bash-only agent's (command, output) pairs into ReadEvents.

ReadEvent = {"path": <repo-relative>, "start": int, "end": int,
             "channel": "view" | "search" | "list" | "passive" | "unparsed",
             "step": int, "cmd": str}

  view      lines the agent asked to see: cat / head / tail / sed -n / nl / awk
            NR ranges / python open().read() / less-style pagers
  search    grep / rg hits, one event per `file:line:` in the OUTPUT (plus a
            file-level event start=end=0 for every file that matched)
  list      ls / find / tree: file-level only (start=end=0)
  passive   traceback frames `File "...", line N` in the output of any command
            that is not itself a read -- information the agent got without
            asking for it (pytest failures, import errors)
  unparsed  a command we could not classify but whose output mentions repo
            paths: file-level, so HitFile is not silently understated

Line ranges are 1-based and inclusive. A whole-file read needs the file's
length; callers pass `line_counts` (path -> n_lines) obtained from the sandbox
after the run, otherwise the event carries end=None and the scorer resolves it.

Only paths under the repo workdir are kept, normalised to repo-relative form.
The parser is deliberately conservative: an event we emit should be one a
human reviewer would agree the agent saw. Compound commands are split on
`&&`, `;`, `||` and pipes are handled for the common `nl | sed -n` and
`cat | head` shapes.
"""
from __future__ import annotations

import json
import posixpath
import re
import shlex

WORKDIR = "/testbed"

_TRACEBACK_RE = re.compile(r'File "([^"]+)", line (\d+)')
_GREP_HIT_RE = re.compile(r"^([^\s:][^:\n]*?):(\d+)[:-]", re.M)
_SED_RANGE_RE = re.compile(r"^(\d+)(?:,(\d+|\$))?p$")
_AWK_RANGE_RE = re.compile(r"NR\s*>=?\s*(\d+)\s*&&\s*NR\s*<=?\s*(\d+)")
_PY_OPEN_RE = re.compile(r"open\(\s*['\"]([^'\"]+)['\"]")
# Absolute paths must match generally: under the conda backend the workspace
# root is a host path, not /testbed.
_PATHLIKE_RE = re.compile(r"(?<![\w])(/?[\w./-]+\.py)\b")

READ_TOOLS = {"cat", "head", "tail", "sed", "nl", "awk", "less", "more", "bat", "python", "python3"}
SEARCH_TOOLS = {"grep", "egrep", "fgrep", "rg", "ag", "ack"}
LIST_TOOLS = {"ls", "find", "tree", "fd", "wc"}


def norm_path(p: str, cwd: str = WORKDIR, root: str | None = None) -> str | None:
    """Repo-relative path, or None if outside the workspace / not a file path.

    `root` is the workspace root -- `/testbed` under the docker backend, a host
    checkout path under the conda one. It defaults to WORKDIR so trajectories
    recorded before the conda backend existed still parse unchanged.
    """
    root = (root or WORKDIR).rstrip("/")
    if not p or p.startswith("-"):
        return None
    p = p.strip("'\"")
    if not p.startswith("/"):
        p = posixpath.join(cwd, p)
    p = posixpath.normpath(p)
    if p == root or not p.startswith(root + "/"):
        return None
    return p[len(root) + 1:]


def _split_compound(command: str) -> list[str]:
    """Split on && ; || newlines (not inside quotes). Pipes stay together."""
    parts, buf, q = [], [], None
    i, n = 0, len(command)
    while i < n:
        c = command[i]
        if q:
            buf.append(c)
            if c == q:
                q = None
        elif c in "'\"":
            q = c
            buf.append(c)
        elif command.startswith("&&", i) or command.startswith("||", i):
            parts.append("".join(buf)); buf = []; i += 1
        elif c in ";\n":
            parts.append("".join(buf)); buf = []
        else:
            buf.append(c)
        i += 1
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def _argv(seg: str) -> list[str]:
    try:
        return shlex.split(seg)
    except ValueError:
        return seg.split()


def _unwrap_shell(command: str) -> str:
    argv = _argv(command)
    if not argv or posixpath.basename(argv[0]) not in {"sh", "bash", "dash", "zsh"}:
        return command
    for i, arg in enumerate(argv[1:-1], 1):
        if arg.startswith("-") and "c" in arg[1:]:
            return argv[i + 1]
    return command


_PATH_TOKEN_RE = re.compile(r"^[\w./~-]+$")
_SCRIPT_TOKEN_RE = re.compile(r"^\d+(,(\d+|\$))?[pd]?$")   # sed addresses, bare counts


def _looks_like_path(tok: str) -> bool:
    if not _PATH_TOKEN_RE.match(tok) or _SCRIPT_TOKEN_RE.match(tok) or tok.isdigit():
        return False
    return "/" in tok or "." in tok


def _strip_redirects(argv: list[str]) -> list[str]:
    """Drop `> file`, `>> file`, `2> file` and their targets: those are writes."""
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
            continue
        if a in (">", ">>", "2>", "&>", "<"):
            skip = True
            continue
        if re.match(r"^\d?>>?", a):
            continue
        out.append(a)
    return out


def _files_in(argv: list[str], cwd: str, root: str | None = None) -> list[str]:
    out = []
    for a in _strip_redirects(argv)[1:]:
        if a.startswith("-") or not _looks_like_path(a):
            continue
        rel = norm_path(a, cwd, root)
        if rel:
            out.append(rel)
    return out


def _short_flags(argv: list[str]) -> set[str]:
    """Letters in combined short flags: `-rln` -> {r,l,n}."""
    s = set()
    for a in argv[1:]:
        if a.startswith("-") and not a.startswith("--") and len(a) > 1:
            s |= set(a[1:])
    return s


def _int_opt(argv: list[str], flags: tuple[str, ...]) -> int | None:
    for i, a in enumerate(argv):
        for f in flags:
            if a == f and i + 1 < len(argv) and argv[i + 1].lstrip("-").isdigit():
                return int(argv[i + 1].lstrip("-"))
            if a.startswith(f) and a[len(f):].lstrip("-").isdigit():
                return int(a[len(f):].lstrip("-"))
    # `head -20` / `tail -20`
    for a in argv[1:]:
        if re.fullmatch(r"-\d+", a):
            return int(a[1:])
    return None


def _view_range(argv: list[str], n_lines: int | None) -> tuple[int, int | None]:
    tool = posixpath.basename(argv[0])
    if tool == "head":
        n = _int_opt(argv, ("-n",)) or 10
        return 1, n
    if tool == "tail":
        n = _int_opt(argv, ("-n",)) or 10
        if n_lines is None:
            return 1, None          # unknown length: scorer clamps
        return max(1, n_lines - n + 1), n_lines
    if tool == "sed":
        for a in argv[1:]:
            m = _SED_RANGE_RE.match(a.strip("'\""))
            if m:
                a0 = int(m.group(1))
                b0 = m.group(2)
                return a0, (n_lines if b0 == "$" else int(b0) if b0 else a0)
        return 1, n_lines
    if tool == "awk":
        for a in argv[1:]:
            m = _AWK_RANGE_RE.search(a)
            if m:
                return int(m.group(1)), int(m.group(2))
        return 1, n_lines
    return 1, n_lines


def _pipeline_ranges(segments: list[list[str]], n_lines: int | None) -> tuple[int, int | None]:
    """`nl -ba f | sed -n '10,20p'`, `cat f | head -50`, `cat f | tail -n 30`."""
    start, end = 1, n_lines
    for argv in segments[1:]:
        if not argv:
            continue
        tool = posixpath.basename(argv[0])
        if tool in ("sed", "head", "tail", "awk"):
            s2, e2 = _view_range(argv, end if end is not None else n_lines)
            if tool == "tail":
                if end is None:
                    return 1, None
                n = _int_opt(argv, ("-n",)) or 10
                start, end = max(start, end - n + 1), end
            else:
                start, end = max(start, s2), (min(end, e2) if (end and e2) else (e2 or end))
    return start, end


def parse_step(command: str, output: str, step: int, *, cwd: str = WORKDIR,
               root: str | None = None,
               line_counts: dict | None = None) -> list[dict]:
    """ReadEvents for one agent step."""
    command = _unwrap_shell(command)
    events: list[dict] = []
    line_counts = line_counts or {}
    is_read_cmd = False

    def emit(path, start, end, channel):
        events.append({"path": path, "start": start, "end": end,
                       "channel": channel, "step": step, "cmd": command[:200]})

    for seg in _split_compound(command):
        pipes = [_argv(s) for s in seg.split("|")]
        argv = pipes[0]
        if not argv:
            continue
        # strip env assignments / leading `cd x &&` handled by split; `cd` itself changes cwd
        while argv and "=" in argv[0] and not argv[0].startswith("/"):
            argv = argv[1:]
        if not argv:
            continue
        tool = posixpath.basename(argv[0])
        if tool == "cd" and len(argv) > 1:
            cwd = posixpath.normpath(posixpath.join(cwd, argv[1]))
            continue

        if tool in READ_TOOLS:
            if "<<" in seg:          # heredoc: the command writes, it does not read
                continue
            if tool in ("python", "python3"):
                for m in _PY_OPEN_RE.finditer(seg):
                    rel = norm_path(m.group(1), cwd, root)
                    if rel:
                        is_read_cmd = True
                        emit(rel, 1, line_counts.get(rel), "view")
                continue
            files = _files_in(argv, cwd, root)
            if tool == "sed" and "-n" not in argv and not any(a.endswith("p") for a in argv[1:]):
                continue  # sed used for editing, not viewing
            for rel in files:
                is_read_cmd = True
                n = line_counts.get(rel)
                if len(pipes) > 1:
                    s, e = _pipeline_ranges(pipes, n)
                else:
                    s, e = _view_range(argv, n)
                emit(rel, s, e, "view")
            continue

        if tool in SEARCH_TOOLS:
            is_read_cmd = True
            hit_files = set()
            for m in _GREP_HIT_RE.finditer(output):
                rel = norm_path(m.group(1), cwd, root)
                if rel:
                    ln = int(m.group(2))
                    hit_files.add(rel)
                    emit(rel, ln, ln, "search")
            # single-file grep prints no filename prefix
            files = _files_in(argv, cwd, root)
            if len(files) == 1 and not hit_files:
                for m in re.finditer(r"^(\d+)[:-]", output, re.M):
                    ln = int(m.group(1))
                    emit(files[0], ln, ln, "search")
                    hit_files.add(files[0])
            for rel in hit_files:
                emit(rel, 0, 0, "search")
            # `grep -l` / `-c` / `--files-with-matches`: filenames only
            if _short_flags(argv) & {"l", "c"} or "--files-with-matches" in argv:
                for line in output.splitlines():
                    tok = line.strip().split(":")[0]
                    rel = norm_path(tok, cwd, root) if tok and _looks_like_path(tok) else None
                    if rel and rel not in hit_files:
                        emit(rel, 0, 0, "search")
            continue

        if tool in LIST_TOOLS:
            is_read_cmd = True
            for m in _PATHLIKE_RE.finditer(output):
                rel = norm_path(m.group(1), cwd, root)
                if rel:
                    emit(rel, 0, 0, "list")
            continue

    # passive: tracebacks in the output of non-read commands (pytest, python script)
    if not is_read_cmd:
        for m in _TRACEBACK_RE.finditer(output):
            rel = norm_path(m.group(1), cwd, root)
            if rel:
                ln = int(m.group(2))
                emit(rel, ln, ln, "passive")
        if not events:
            seen = set()
            for m in _PATHLIKE_RE.finditer(output):
                rel = norm_path(m.group(1), cwd, root)
                if rel and rel not in seen:
                    seen.add(rel)
                    emit(rel, 0, 0, "unparsed")
    return events


def from_mini_swe_messages(messages: list[dict], *, line_counts: dict | None = None,
                           cwd: str = WORKDIR, root: str | None = None) -> list[dict]:
    """Walk mini-swe-agent's linear message list: an assistant message carries
    `extra.actions[]`, the following observation message(s) carry `extra.raw_output`.

    The observation role depends on which model class ran: the tool-call models
    (LitellmModel, the default) emit role "tool", the text-based ones emit role
    "user". Matching only "user" silently produced zero read events on a real
    94-step run, so both are accepted -- the reliable signal is `raw_output` in
    `extra`, not the role.
    """
    from .mini_swe_atif import to_atif
    return from_atif(to_atif(messages), line_counts=line_counts, cwd=cwd, root=root)


# --------------------------------------------------------------------------
# ATIF -> ReadEvent, dispatched on the TOOL, not on the harness
# --------------------------------------------------------------------------
#
# A harness contributes a set of tool names; two harnesses that both expose
# `bash` share one extractor. That is why adding a harness is usually free --
# only genuinely new tools need code here.

def _first_str(args: dict, *names: str) -> str:
    for n in names:
        v = args.get(n)
        if isinstance(v, str) and v:
            return v
    return ""


def _unwrap_observation(content: str) -> str:
    """Return the raw command output from an observation's content.

    ATIF says `ObservationResult.content` is the result content, and a harness may
    legitimately store the *rendered* observation rather than the raw bytes:
    Harbor's mini-swe-agent converter stores the rendered template, so content
    arrives as `{"returncode": 0, "output": "...\\n..."}` with the real output
    JSON-escaped inside. Parsing that as text is not slightly wrong but wholly
    wrong -- every `\\n` reads as a literal `n`, which glues onto the next path
    (`n./tests/__init__.py`) and destroys every `file:line:` grep hit.

    Unwrap only on the observation-envelope signature -- an object carrying a
    string `output` *and* a `returncode`/`exception_info` -- so a file the agent
    happened to `cat` that is itself JSON is left alone.
    """
    if not content or content.lstrip()[:1] != "{":
        return content
    try:
        d = json.loads(content)
    except (ValueError, TypeError):
        return content
    if not isinstance(d, dict) or not isinstance(d.get("output"), str):
        return content
    if "returncode" not in d and "exception_info" not in d:
        return content
    return d["output"]


def _joined(results) -> str:
    return "\n".join(_unwrap_observation(r.content) for r in results)


def _tool_bash(call, results, step, cwd, line_counts, root) -> list[dict]:
    """Any harness whose shell tool is named `bash` lands here.

    Dispatch is by tool name, not by harness, so a new harness that reuses the
    conventional name needs no new parser.
    """
    return parse_step(_first_str(call.arguments, "command", "cmd"),
                      _joined(results), step, cwd=cwd, root=root, line_counts=line_counts)


def _tool_read(call, results, step, cwd, line_counts, root) -> list[dict]:
    """A `read` tool reporting exact line ranges -- no command parsing needed.

    The result carries `file.{startLine,numLines,totalLines}`, authoritative even
    when the model passed no offset/limit: Read caps its output, so a "whole file"
    read is really a window.
    """
    args = call.arguments
    raw_path = _first_str(args, "file_path", "path")
    rel = norm_path(raw_path, cwd, root)
    for r in results:
        directory = (r.extra or {}).get("directory")
        if isinstance(directory, dict):
            paths = [norm_path(posixpath.join(raw_path, entry), cwd, root)
                     for entry in directory.get("entries", [])]
            return [{"path": path, "start": None, "end": None, "channel": "list",
                     "step": step, "cmd": f"Read({rel or raw_path})"} for path in paths if path]
    if not rel:
        return []
    start = end = None
    for r in results:
        f = (r.extra or {}).get("file") or {}
        if f.get("startLine") is not None and f.get("numLines") is not None:
            start = int(f["startLine"])
            end = start + int(f["numLines"]) - 1
            break
    if start is None:
        start = int(args.get("offset") or 1)
        limit = args.get("limit")
        end = start + int(limit) - 1 if limit else line_counts.get(rel)
    return [{"path": rel, "start": start, "end": end, "channel": "view", "step": step,
             "cmd": f"Read({rel}, offset={args.get('offset')}, limit={args.get('limit')})"}]


def _tool_grep(call, results, step, cwd, line_counts, root) -> list[dict]:
    """Output shape (`file:line:`) matches command-line grep, so reuse that parser."""
    args = call.arguments
    pattern = _first_str(args, "pattern", "query")
    path = _first_str(args, "path", "glob") or "."
    return parse_step(f"grep -rn {pattern!r} {path}", _joined(results), step,
                      cwd=cwd, line_counts=line_counts)


def _tool_glob(call, results, step, cwd, line_counts, root) -> list[dict]:
    return parse_step("find .", _joined(results), step, cwd=cwd, root=root, line_counts=line_counts)


def _tool_view_editor(call, results, step, cwd, line_counts, root) -> list[dict]:
    """OpenHands' str_replace_editor, `view` command. Other commands are writes."""
    args = call.arguments
    if str(args.get("command", "view")) != "view":
        return []
    rel = norm_path(_first_str(args, "path", "file_path"), cwd, root)
    if not rel:
        return []
    rng = args.get("view_range")
    if isinstance(rng, (list, tuple)) and len(rng) == 2:
        start = int(rng[0])
        end = None if int(rng[1]) == -1 else int(rng[1])
        end = end if end is not None else line_counts.get(rel)
    else:
        start, end = 1, line_counts.get(rel)
    return [{"path": rel, "start": start, "end": end, "channel": "view",
             "step": step, "cmd": f"view({rel}, {rng})"}]


TOOL_EXTRACTORS = {
    "bash": _tool_bash, "Bash": _tool_bash, "run_bash": _tool_bash,
    "execute_bash": _tool_bash, "shell": _tool_bash,
    "read": _tool_read, "Read": _tool_read, "read_file": _tool_read,
    "grep": _tool_grep, "Grep": _tool_grep, "search_files": _tool_grep,
    "glob": _tool_glob, "Glob": _tool_glob,
    "str_replace_editor": _tool_view_editor,
    "str_replace_based_edit_tool": _tool_view_editor,
}


def from_atif(trajectory, *, line_counts: dict | None = None, cwd: str = WORKDIR,
              root: str | None = None) -> list[dict]:
    """ReadEvents from an ATIF trajectory (or a bare list of Steps).

    Unknown tools are skipped rather than guessed at: a wrong event is worse than
    a missing one, and the oracle probe (`recall_read` must be 1.0) is what catches a
    tool we forgot to handle.
    """
    line_counts = line_counts or {}
    root = root or cwd
    steps = getattr(trajectory, "steps", trajectory)
    events: list[dict] = []
    action_no = 0                # ReadEvent.step counts AGENT ACTIONS, not ATIF
                                 # turns: ATIF's step_id includes system/user turns,
                                 # while "the Nth thing the agent did" is the axis
                                 # rediscovery and per-step analysis are read against.
    for s in steps:
        if not s.tool_calls:
            continue
        action_no += 1
        results = s.observation.results if s.observation else []
        by_id: dict[str, list] = {}
        for r in results:
            by_id.setdefault(r.source_call_id, []).append(r)
        unmatched = [r for r in results if not r.source_call_id]
        for call in s.tool_calls:
            fn = TOOL_EXTRACTORS.get(call.function_name)
            call_results = by_id.get(call.tool_call_id) or unmatched
            if fn is None or any(r.extra.get("interrupted") is True for r in call_results):
                continue
            events.extend(fn(call, call_results, action_no, cwd, line_counts, root))
    return events


def merge_ranges(events: list[dict], channels=("view", "search")) -> dict[str, list[tuple[int, int]]]:
    """path -> merged, sorted [start, end] ranges (line-level events only)."""
    by_path: dict[str, list[tuple[int, int]]] = {}
    for e in events:
        if e["channel"] not in channels or not e["start"] or not e["end"]:
            continue
        by_path.setdefault(e["path"], []).append((e["start"], e["end"]))
    out = {}
    for p, rs in by_path.items():
        rs.sort()
        merged = [list(rs[0])]
        for s, e in rs[1:]:
            if s <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        out[p] = [tuple(r) for r in merged]
    return out
