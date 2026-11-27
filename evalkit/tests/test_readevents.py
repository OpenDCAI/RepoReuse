"""Unit tests for the bash -> ReadEvent parser (evalkit/readevents.py)."""
from evalkit import readevents as re_


def ev(cmd, out="", step=1, counts=None):
    return re_.parse_step(cmd, out, step, line_counts=counts or {})


def only(events, channel):
    return [(e["path"], e["start"], e["end"]) for e in events if e["channel"] == channel]


def test_cat_whole_file_uses_line_count():
    e = ev("cat seaborn/_core/rules.py", counts={"seaborn/_core/rules.py": 160})
    assert only(e, "view") == [("seaborn/_core/rules.py", 1, 160)]


def test_cat_unknown_length_leaves_end_none():
    e = ev("cat seaborn/_core/rules.py")
    assert only(e, "view") == [("seaborn/_core/rules.py", 1, None)]


def test_sed_range():
    e = ev("sed -n '120,155p' seaborn/_core/rules.py")
    assert only(e, "view") == [("seaborn/_core/rules.py", 120, 155)]


def test_nl_pipe_sed():
    e = ev("nl -ba seaborn/_core/scales.py | sed -n '150,240p'", counts={"seaborn/_core/scales.py": 900})
    assert only(e, "view") == [("seaborn/_core/scales.py", 150, 240)]


def test_head_and_tail():
    assert only(ev("head -n 30 seaborn/_core/plot.py"), "view") == [("seaborn/_core/plot.py", 1, 30)]
    assert only(ev("head -30 seaborn/_core/plot.py"), "view") == [("seaborn/_core/plot.py", 1, 30)]
    e = ev("tail -n 20 seaborn/_core/plot.py", counts={"seaborn/_core/plot.py": 100})
    assert only(e, "view") == [("seaborn/_core/plot.py", 81, 100)]


def test_cat_pipe_head():
    e = ev("cat seaborn/_core/plot.py | head -50", counts={"seaborn/_core/plot.py": 900})
    assert only(e, "view") == [("seaborn/_core/plot.py", 1, 50)]


def test_absolute_and_cd_paths():
    e = ev("cat /testbed/seaborn/_core/rules.py")
    assert only(e, "view") == [("seaborn/_core/rules.py", 1, None)]
    e = ev("cd seaborn/_core && sed -n '1,5p' rules.py")
    assert only(e, "view") == [("seaborn/_core/rules.py", 1, 5)]


def test_codex_zsh_wrapper_is_unwrapped():
    e = ev("""/bin/zsh -lc 'sed -n "120,155p" seaborn/_core/rules.py'""")
    assert only(e, "view") == [("seaborn/_core/rules.py", 120, 155)]


def test_outside_repo_is_dropped():
    assert ev("cat /etc/passwd") == []
    assert ev("cat /usr/local/lib/python3.9/site-packages/pandas/core/frame.py") == []


def test_grep_multi_file_hits():
    out = ("seaborn/_core/rules.py:125:def categorical_order(vector, order=None):\n"
           "seaborn/_core/scales.py:210:        order = categorical_order(data, ...)\n")
    e = ev("grep -rn categorical_order seaborn/_core", out)
    lines = sorted(x for x in only(e, "search") if x[1])
    assert lines == [("seaborn/_core/rules.py", 125, 125), ("seaborn/_core/scales.py", 210, 210)]
    files = sorted(x[0] for x in only(e, "search") if x[1] == 0)
    assert files == ["seaborn/_core/rules.py", "seaborn/_core/scales.py"]


def test_grep_single_file_no_prefix():
    out = "125:def categorical_order(vector, order=None):\n"
    e = ev("grep -n 'def categorical_order' seaborn/_core/rules.py", out)
    assert ("seaborn/_core/rules.py", 125, 125) in only(e, "search")


def test_grep_dash_l_filenames():
    out = "seaborn/_core/rules.py\nseaborn/_core/scales.py\n"
    e = ev("grep -rl categorical_order seaborn/", out)
    assert sorted(x[0] for x in only(e, "search")) == ["seaborn/_core/rules.py", "seaborn/_core/scales.py"]


def test_ls_find_are_file_level():
    e = ev("find seaborn/_core -name '*.py'", "seaborn/_core/rules.py\nseaborn/_core/scales.py\n")
    assert sorted(x[0] for x in only(e, "list")) == ["seaborn/_core/rules.py", "seaborn/_core/scales.py"]
    assert all(x[1] == 0 for x in only(e, "list"))


def test_passive_traceback():
    out = ('Traceback (most recent call last):\n  File "/testbed/seaborn/_core/scales.py", line 200, in _setup\n'
           "    raise ValueError\n")
    e = ev("python -c 'from seaborn._core.scales import Nominal; Nominal()._setup(1,2)'", out)
    assert only(e, "passive") == [("seaborn/_core/scales.py", 200, 200)]


def test_python_open_read_is_view():
    e = ev("python -c \"print(open('seaborn/_core/rules.py').read())\"", counts={"seaborn/_core/rules.py": 160})
    assert only(e, "view") == [("seaborn/_core/rules.py", 1, 160)]


def test_sed_edit_is_not_a_read():
    assert ev("sed -i 's/a/b/' seaborn/_core/foo.py") == []


def test_heredoc_write_is_not_a_read():
    assert only(ev("cat <<'EOF' > seaborn/_core/new_mod.py\nprint(1)\nEOF"), "view") == []


def test_unparsed_command_records_paths_in_output():
    e = ev("python -m pytest /evalkit_grader/x.py", "FAILED seaborn/_core/category_mapping.py::test\n")
    assert [x[0] for x in only(e, "unparsed")] == ["seaborn/_core/category_mapping.py"]


def test_from_mini_swe_messages_toolcall_role():
    """LitellmModel (the default) emits observations with role 'tool', not 'user'."""
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"arguments": '{"command": "x"}'}}],
         "extra": {"actions": [{"command": "cd /testbed && nl -ba seaborn/_core/rules.py | sed -n '1,220p'"}]}},
        {"role": "tool", "tool_call_id": "c1", "content": "...",
         "extra": {"raw_output": "     1\tfrom __future__ import annotations", "returncode": 0}},
    ]
    events = re_.from_mini_swe_messages(msgs)
    assert only(events, "view") == [("seaborn/_core/rules.py", 1, 220)]


def test_from_mini_swe_messages_and_merge():
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "look", "extra": {"actions": [{"command": "sed -n '1,10p' a/b.py"}]}},
        {"role": "user", "content": "obs", "extra": {"raw_output": "...", "returncode": 0}},
        {"role": "assistant", "content": "more", "extra": {"actions": [{"command": "sed -n '8,20p' a/b.py"}]}},
        {"role": "user", "content": "obs", "extra": {"raw_output": "...", "returncode": 0}},
    ]
    events = re_.from_mini_swe_messages(msgs)
    assert [e["step"] for e in events] == [1, 2]
    assert re_.merge_ranges(events) == {"a/b.py": [(1, 20)]}
