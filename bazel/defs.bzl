"""chromatic-recall's wrappers of fsla-devtools' generic rules: each handed this workspace's environment (`recall_env`) and
tracked tree."""

load("@recall_env//:flags.bzl", "VENV")
load("@recall_tree//:tree.bzl", "TRACKED")
load(
    "@fsla_devtools//bazel:rules.bzl",
    "VENV_ATTR",
    "environment",
    "venv_line",
    _tree_part = "tree_part",
    _tree_test = "tree_test",
)

def tree_test(**kwargs):
    """A check over the tree's tracked files, the environment's tools on PATH."""
    _tree_test(venv = VENV, **kwargs)

def tree_part(parts = {}):
    """This package's part of the tree: `tracked` and `tracked_python`."""
    _tree_part(TRACKED, parts)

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

_python_run = rule(
    implementation = _python_run_impl,
    executable = True,
    attrs = {"venv": VENV_ATTR},
    doc = "The environment's interpreter run by `bazel run` in the checkout, the checkout importable: its arguments " +
          "follow `--` (fsla-devtools' `tool_run` runs one tool or module, never the bare interpreter).",
)

def recall_run(**kwargs):
    """The environment's interpreter run by `bazel run` in the checkout: its arguments follow `--`."""
    _python_run(venv = VENV, **kwargs)
