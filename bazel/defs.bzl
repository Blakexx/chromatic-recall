"""chromatic-recall's wrappers of fsla-devtools' generic rules and of its own (`private/python_run.bzl`): each handed this
workspace's environment (`recall_env`) and tracked tree. This file defines no rule (fsla-devtools' layout lint)."""

load("@recall_env//:flags.bzl", "VENV")
load("@recall_tree//:tree.bzl", "TRACKED")
load("@fsla_devtools//bazel:defs.bzl", _tree_part = "tree_part", _tree_test = "tree_test")
load(":private/python_run.bzl", "python_run")

def tree_test(**kwargs):
    """A check over the tree's tracked files, the environment's tools on PATH."""
    _tree_test(venv = VENV, **kwargs)

def tree_part(parts = {}):
    """This package's part of the tree: `tracked` and `tracked_python`."""
    _tree_part(TRACKED, parts)

def recall_run(**kwargs):
    """The environment's interpreter run by `bazel run` in the checkout: its arguments follow `--`."""
    python_run(venv = VENV, **kwargs)
