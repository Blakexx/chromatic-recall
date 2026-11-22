"""chromatic-recall's wrappers of fsla-devtools' generic rules: each handed this workspace's environment (`recall_env`) and
tracked tree."""

load("@recall_env//:flags.bzl", "VENV")
load("@recall_tree//:tree.bzl", "TRACKED")
load("@fsla_devtools//bazel:rules.bzl", _tool_run = "tool_run", _tree_part = "tree_part", _tree_test = "tree_test")

def tree_test(**kwargs):
    """A check over the tree's tracked files, the environment's tools on PATH."""
    _tree_test(venv = VENV, **kwargs)

def tree_part(parts = {}):
    """This package's part of the tree: `tracked` and `tracked_python`."""
    _tree_part(TRACKED, parts)

def recall_run(**kwargs):
    """A module of the checkout run by `bazel run` in it, on the environment's interpreter: its arguments follow `--`."""
    _tool_run(venv = VENV, environment = True, **kwargs)
