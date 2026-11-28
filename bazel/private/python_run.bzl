"""chromatic-recall's own rule: the environment's interpreter run by `bazel run` in the checkout (`recall_run`, defs.bzl)."""

load("@fsla_devtools//bazel:defs.bzl", "VENV_ATTR", "environment", "venv_line")

_PYTHON_RUN = """\
#!/bin/bash
# the environment's interpreter, in the checkout (chromatic-recall's recall_run)
set -euo pipefail
checkout="${{BUILD_WORKSPACE_DIRECTORY:?run through bazel run}}"
{venv}cd "$checkout"
export PYTHONPATH="$checkout"
exec "$venv/bin/python" "$@"
"""

def _python_run_impl(ctx):
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    mark, env = environment(ctx)
    ctx.actions.write(script, _PYTHON_RUN.format(venv = venv_line(mark)), is_executable = True)
    return [DefaultInfo(executable = script, runfiles = ctx.runfiles(files = env))]

python_run = rule(
    implementation = _python_run_impl,
    executable = True,
    attrs = {"venv": VENV_ATTR},
    doc = "The environment's interpreter run by `bazel run` in the checkout, the checkout importable: its arguments " +
          "follow `--` (fsla-devtools' `tool_run` runs one tool or module, never the bare interpreter).",
)
