# chromatic-recall

Recall tasks whose difficulty is a number you can certify. A task is a **distribution** over sequences plus a
**contract** (which keys must be recalled, and what counts as the answer). Every pair of keys the contract forces
the model to tell apart gets an edge; the **union conflict graph** over the whole distribution has a chromatic
number chi, and chi is the least number of addressable states per head that any recall mechanism needs. Each task
here builds the graph it realizes, solves chi, and certifies it (an explicit colouring above, a verified clique
below, both checked against the closed form of the construction), so a capacity curve is read against chi, not
against a guess.

**Presence recall is the canonical instance.** A sequence is key tokens `x_0, x_1, ...`; the label at each key is one
bit: does `pi(x_t)` already appear before `t`? (`pi` is a frozen map, drawn per cell.) The conflict group of a
sequence is its drawn key set, the union graph is the complete graph on the key pool, and chi = K, the pool size.
One-bit answers remove the value-retrieval confound of multiquery associative recall; reads and writes are asymmetric
by construction; supervision is dense.

## Contents

| module | role |
|---|---|
| `chromatic_recall.data.presence_recall` | the canonical task, `PresenceRecallConfig` |
| `chromatic_recall.data.graph_recall` | the multi-family conflict-graph grid (complete, clustered, overlap, reuse), `GraphRecallConfig` |
| `chromatic_recall.data.cue_consistency` | cue/slot consistency variants of associative recall, `CueConsistencyConfig` |
| `chromatic_recall.data.graph_chi` | the chi solver and construction verifier |
| `chromatic_recall.mixers.sse` | the Sparse State Expansion baseline mixer (arXiv 2507.16577) |
| `chromatic_recall.best_checkpoint` | best-by-validation checkpoint hook, for a trainer subclass |
| `chromatic_recall.analysis` | plotting helpers carried from zoology |

## Use with zoology

chromatic-recall imports upstream [zoology](https://github.com/HazyResearch/zoology) as a library (its
`DataSegmentConfig` and `DataSegment`), so a zoology config names a task by import path:

```python
from zoology.config import DataConfig
from chromatic_recall.data.presence_recall import PresenceRecallConfig

data = DataConfig(
    train_configs=[PresenceRecallConfig(num_examples=10_000, input_seq_len=128, demand=16)],
    test_configs=[PresenceRecallConfig(num_examples=1_000, input_seq_len=128, demand=16, split="eval")],
)
```

or, standalone, `PresenceRecallConfig(...).build(seed=0)` returns a zoology `DataSegment`.

## Build and test (Bazel first)

The environment (CPU torch, numpy, upstream zoology pinned by commit) and every check are graph targets, on
[fsla-devtools](https://github.com/Blakexx/fsla-devtools)' module; run Bazel through the pinned `bazelisk`:

```
bazel test //:gate                                   # ruff, the task generation checks, the declarations, the hermetic check
bazel run //:recall_python -- -m chromatic_recall.test_tasks
git config core.hooksPath .githooks                  # pre-commit: tripwire + gate; pre-push: tripwire over the range
```

`requirements.lock` is compiled with `uv pip compile requirements.in --python-version 3.11 --generate-hashes`;
`MODULE.bazel` and `pyproject.toml` pin the same zoology commit: the clean fork's `fsla-pins` (upstream main plus the
topic branches our runs need; upstream's `setup.py` alone installs only the top-level package).
`chromatic_recall.launch` is zoology's launcher with our additions as code around it: the best-by-validation checkpoint
(`BEST_CKPT_PATH`) and the `MODEL_STATS_JSON` / `FLOPS_JSON` stdout lines.

`experiments/` configs from the June 2026 RoLA work live in the git history only (they target mixers that have been
removed); the June result files are not in this repository.
