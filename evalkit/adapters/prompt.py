"""The prompt handed to every harness that takes free text (opencode, and any
external CLI harness added later).

Kept verbatim-identical across harnesses on purpose: the bench measures
exploration and reuse, and prompt differences would swamp the signal the
comparison is after. mini-swe-agent is the exception -- its yaml template
follows its own action protocol -- but its wording mirrors this one.
"""

REQUIREMENT_PROMPT = """\
You are working in the repository checkout at {workdir} (your working directory).
The package is installed in editable mode, so `python -c "import ..."` picks up any
file you write there. The repository's own test suite is not available; write and
run your own checks if you need to.

# Requirement

{requirement}

# What you must deliver

A new Python module at exactly `{workdir}/{submit_to}` (importable as `{module}`),
defining exactly the functions the requirement lists, with those names and
signatures. The requirement may mention modules that already exist in the
repository -- find and reuse them where it makes sense; do not modify existing files.

Write the file, check that it imports and behaves as required, and fix what fails.
A round with no file at that path scores zero however much you learned.
"""
