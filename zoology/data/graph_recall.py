"""GRAPH RECALL — associative recall over a sequence distribution with a CHOSEN co-occurrence graph.

Built 2026-08-02. This is the data instrument for the claim that recall capacity is governed not by
the raw item count of a sequence but by the CHROMATIC NUMBER of the co-occurrence graph the task
realizes: nodes are key items, an edge joins two keys that some sequence forces to be separately
retrievable at the same time, and the quantity that must be paid for is the number of colors that
graph needs. `multiquery_ar` can only move the item count, and its graph is a clique by construction
at every setting, so it cannot separate the two.

SYMBOLS, defined at first use.
  `chi`  -- the DEMAND: the chromatic number of the realized union graph. The swept quantity.
  `|V|`  -- realized node count, i.e. distinct key tokens the dataset ever writes.
  `k`    -- `demand`, keys a single sequence forces apart (`complete`, `clustered`, `reuse`).
  `m`    -- `keys_per_class`, keys per cluster (`clustered`) or per birth slot (`overlap`).
  `w`    -- `demand` for `overlap`: the maximum number of simultaneously LIVE keys.
  `B`    -- `births`, key lifetimes started per sequence (`overlap`).
  `Lg`   -- `long_lived`, birth slots that are written once at the start and queried at the very end.
  `L`    -- `input_seq_len`. `N` -- addressable states per head of the model under test (not a knob
            here; the grid crosses it against `chi`).

THE FOUR CONSTRUCTIONS, and the graph each one realizes.

  `complete(k)`        -- the key pool IS `k` keys and every sequence writes and queries all of them.
                          The union graph is the complete graph K_k, so chi = k and |V| = k. This is
                          the standard MQAR regime with its graph made explicit. NOTE the deliberate
                          reading of "fresh keys": what is fresh per sequence is the key->VALUE
                          BINDING and the write/query order, NOT the key identities. Drawing fresh
                          key identities from a large pool (what `multiquery_ar` does) makes the
                          UNION graph complete on the whole pool, i.e. chi ~ |pool| and uncontrolled
                          -- which is exactly the coverage hazard this module verifies against.
  `clustered(k, m)`    -- `k` clusters of `m` keys each; a sequence draws a random transversal, one
                          key per cluster. The union graph is the complete k-partite graph
                          K_{m,...,m}: chi = k independent of m, while |V| = k*m. Run against
                          `complete(k)` this DECOUPLES the demand from the node count and from the
                          key-vocabulary size.
  `overlap(w, B, ...)` -- keys are born and expire; the live set is a sliding window, so the graph is
                          (a blow-up of) an interval graph and chi = w = the maximum number of keys
                          alive at one moment, however many keys the sequence writes in total. With
                          `long_lived = Lg > 0` the profile is MIXED: `Lg` slots are written once at
                          the start and queried at the very end while the rest churn through a window
                          of width `w - Lg`. Max simultaneous liveness is still exactly w. That cell
                          is the one that separates a WRITE-MASS clock from a TIME clock: a time
                          decay erodes the long-lived items (nothing re-touches them), a write-mass
                          decay does not (their slots receive no further mass).
  `reuse(pool, k, a)`  -- a fixed key pool reused across sequences with Zipf-like sharing
                          (`P(rank r) ~ r^-a`), the natural-distribution proxy. Its chi is NOT known
                          by construction; it is reported as an interval (see COVERAGE below) and the
                          cell is stamped with the bounds, never with a nominal number.

TOKEN LAYOUT. One uniform stride-2 EVENT grid of `L / 2` slots, two tokens per slot:

    WRITE(key, value) -> [key, value]        QUERY(key) -> [key, filler], label at the KEY position

    events (complete(3), L = 16, `.` = filler, `^` = a labelled position)

      slot   0     1     2     3     4     5     6     7
      tok  k1 v1 k2 v2 k3 v3 k2  .  .  .  k1  .  .  .  k3  .
      lab        .        .     ^v2        ^v1           ^v3

The value is never emitted in the query region, exactly as in `multiquery_ar` (there the same effect
is produced by building length L+1 arrays and slicing `[:-1]`/`[1:]`; constructing the aligned arrays
directly is the same contract with the shift written out). ONE renderer serves all four
constructions, including the interleaved `overlap` schedule that MQAR's context-block-then-query-
block layout cannot express.

EVERY WRITTEN KEY IS QUERIED. This is what makes the evaluation exercise REALIZED EDGES: an edge
exists between two keys precisely because some sequence had both live at once, and both are then
queried in that same sequence, so the contract is tested on the pairs the graph says conflict.
Recall measured on never-conflicting pairs would test nothing, and there is no such measurement here.

COVERAGE VERIFICATION, and why the nominal knob is not trusted. A model experiences the UNION of the
sampled sequences' co-occurrence patches, which is a SUBGRAPH of the construction's target graph --
`clustered` only realizes a cross-cluster edge when some sequence happens to draw both endpoints, so
a small `num_examples` can silently realize a smaller graph than the knob names. Every segment
therefore MEASURES its own realized graph and stamps it into `DataSegment.slices`:
`graph_nodes`, `graph_edges`, `graph_demand_lower`, `graph_demand_upper`, `graph_demand_exact`,
`graph_demand_nominal`, `graph_construction`. Cells trust `graph_demand_*`, never the knob.

The stamp is a property of the SEGMENT, not of the knob set: `reuse`'s realized demand grows with
`num_examples` (more sequences realize more of the Zipf tail's co-occurrences), so a 20k-example
train segment and a 1k-example test segment of one cell legitimately carry different demands. Both
are stamped and both are true; averaging them or quoting the train one for the test slice would not
be.

The demand is always an INTERVAL and exactness is derived, never assumed:
  * lower  = the largest clique found. Each conflict group (below) IS a clique, so `max |group|` is
             a valid bound with no search at all; it is then refined by greedy clique growth from the
             highest-degree vertices, which is what makes `reuse`'s lower bound informative.
  * upper  = greedy coloring, best of three vertex orderings (insertion, degree-descending,
             degeneracy / smallest-last).
  * exact  = the two agree. They do for constructions 1-3 -- greedy colors disjoint cliques and
             complete multipartite graphs optimally in ANY order, and the overlap family's graph is a
             blow-up of an interval graph (chordal), colored optimally by greedy on the insertion
             order, which here IS the left-endpoint order. `reuse` generally reports a genuine
             interval.

CONFLICT GROUPS are the one primitive behind all of this. An episode emits sets of keys that some
moment of it forces apart: one group (all the episode's keys) for complete/clustered/reuse, one group
per live window for overlap. The union graph is the union of those cliques. Four constructions, one
verification path, and the clique lower bound is exact by construction rather than by search.

DETERMINISM. Every draw comes from an `np.random.default_rng(seed)` stream local to the call -- never
`np.random.seed` (global numpy) and never an unseeded `torch.randint` (global torch). Both of those
were live bugs in `multiquery_ar` until 2026-08-02; see its "DETERMINISM" docstring section and
`rola_bench/test_mqar_determinism.py`. `gen_version` is a plain pydantic field, so it participates in
`model_dump()` and therefore in the on-disk cache key (`zoology/data/utils.py`) -- bumping it
invalidates stale caches without deleting anyone's files.
"""
import json
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch

from zoology.config import DataSegmentConfig
from zoology.data.utils import DataSegment

#: Bump when the DRAW SEQUENCE or the token layout changes. Participates in the on-disk cache key.
GRAPH_RECALL_GEN_VERSION = 1

#: Reserved token ids. PAD is the build-time placeholder (zoology's convention) and is fully
#: overwritten before the segment is returned.
PAD_TOKEN = 0
FIRST_FREE_TOKEN = 1

CONSTRUCTIONS = ("complete", "clustered", "overlap", "reuse")

#: Stamped fields, in the order they are printed. `graph_demand_lower/upper` are the coordinate a
#: cell is read at; `graph_demand_nominal` is the knob, kept only so the two can be compared.
STAMP_FIELDS = ("graph_construction", "graph_nodes", "graph_edges", "graph_demand_lower",
                "graph_demand_upper", "graph_demand_exact", "graph_demand_nominal")


class GraphRecallConfig(DataSegmentConfig):
    name: str = "graph_recall"
    construction: Literal["complete", "clustered", "overlap", "reuse"] = "complete"
    demand: int = 16                 # k (complete/clustered/reuse) or w (overlap)
    keys_per_class: int = 1          # m: keys per cluster (clustered) / per birth slot (overlap)
    births: int = 0                  # B (overlap); 0 -> the default 2 * demand
    long_lived: int = 0              # Lg (overlap); > 0 is the MIXED-lifetime cell
    pool_size: int = 0               # reuse: key-pool size; 0 -> 8 * demand
    zipf_a: float = 1.0              # reuse: P(rank r) ~ r^-zipf_a
    power_a: float = 0.01            # query-gap power law, `multiquery_ar` semantics
    include_slices: bool = True
    gen_version: int = GRAPH_RECALL_GEN_VERSION

    def build(self, seed: int) -> DataSegment:
        return graph_recall(**self.model_dump(), seed=seed)


@dataclass
class GraphEpisodes:
    """The episode ground truth, before tokenization.

    Exposed so the gates measure the ACTUAL arrays the renderer consumes rather than a
    re-derivation of them ([[matching-the-naive-antipattern]]): a second implementation of the
    schedule would only ever prove itself self-consistent.
    """

    write_key: np.ndarray       # [n, W]  key token, in write order
    write_value: np.ndarray     # [n, W]  its value token
    write_slot: np.ndarray      # [n, W]  event slot of the write
    query_key: np.ndarray       # [n, Q]  key token queried
    query_value: np.ndarray     # [n, Q]  the value the contract names
    query_slot: np.ndarray      # [n, Q]  event slot of the query
    groups: np.ndarray          # [n, G, gmax] conflict groups, key tokens, -1 padded
    key_pool: np.ndarray        # [|pool|] every key token the construction may ever use
    meta: dict = field(default_factory=dict)


# --- sampling primitives (shared with cue_consistency / multiquery_ar, same identities) -----------
def _distinct_per_row(rng, n_rows, universe, k, chunk=8192):
    """`[n_rows, k]` integers in `[0, universe)`, distinct WITHIN a row, uniform.

    The argsort-of-random-keys identity for a per-row `np.random.choice(replace=False)`, chunked so
    the transient key matrix stays bounded. Byte-identical in form to
    `zoology.data.cue_consistency._distinct_per_row`."""
    if k > universe:
        raise ValueError(f"cannot draw {k} distinct values from a universe of {universe}")
    out = np.empty((n_rows, k), dtype=np.int64)
    for lo in range(0, n_rows, chunk):
        hi = min(lo + chunk, n_rows)
        out[lo:hi] = np.argsort(rng.random((hi - lo, universe)), axis=1)[:, :k]
    return out


def _weighted_distinct(rng, n_rows, weights, k):
    """Weighted sampling WITHOUT replacement, `k` per row, over `len(weights)` positions.

    The Gumbel-top-k identity, which reproduces `np.random.choice(p=weights, replace=False)`
    exactly, vectorized over rows."""
    g = -np.log(-np.log(rng.random((n_rows, len(weights)))))
    return np.argsort(-(np.log(weights)[None, :] + g), axis=1)[:, :k]


# =================================================================== the realized graph
def realized_graph(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`(nodes, adjacency)` for the union of the cliques induced by `groups` ([n, G, gmax], -1 pad).

    `nodes` are the distinct key tokens in construction order (ascending token id, which for every
    construction here is also the pool order -- birth order for `overlap`, which is what makes the
    insertion-order greedy coloring optimal there). `adjacency` is a dense boolean `[|V|, |V|]`
    matrix: the pools are 16-1024 keys wide, so a dense matrix is both smaller and faster than an
    edge list of the tens of millions of (mostly duplicate) pairs the groups induce, and it makes the
    coloring below a pure numpy walk.
    """
    flat = groups.reshape(-1, groups.shape[-1])
    nodes = np.unique(flat[flat >= 0])
    index = {int(t): i for i, t in enumerate(nodes)}
    v = len(nodes)
    adj = np.zeros((v, v), dtype=bool)
    lut = np.full(int(nodes.max()) + 2 if v else 2, -1, dtype=np.int64)
    for tok, i in index.items():
        lut[tok] = i
    # Chunked so the transient pair arrays stay bounded on a 100k-example segment.
    for lo in range(0, len(flat), 4096):
        blk = flat[lo:lo + 4096]
        idx = np.where(blk >= 0, lut[np.clip(blk, 0, None)], -1)
        for a in range(blk.shape[1]):
            for b in range(a + 1, blk.shape[1]):
                ia, ib = idx[:, a], idx[:, b]
                ok = (ia >= 0) & (ib >= 0) & (ia != ib)
                adj[ia[ok], ib[ok]] = True
                adj[ib[ok], ia[ok]] = True
    return nodes, adj


def _greedy_coloring(adj: np.ndarray, order: np.ndarray) -> int:
    """Colors used by first-fit greedy over `order`. Upper bound on chi for that ordering."""
    v = adj.shape[0]
    color = np.full(v, -1, dtype=np.int64)
    used = 0
    for node in order:
        taken = color[adj[node] & (color >= 0)]
        c = 0
        if taken.size:
            seen = np.zeros(taken.max() + 2, dtype=bool)
            seen[taken] = True
            c = int(np.argmin(seen))
        color[node] = c
        used = max(used, c + 1)
    return used


def _degeneracy_order(adj: np.ndarray) -> np.ndarray:
    """Smallest-last ordering: repeatedly strip a minimum-degree vertex, then reverse.

    Greedy over this order is optimal on chordal graphs, which is the `overlap` family's case
    (an interval graph, blown up by `keys_per_class`)."""
    deg = adj.sum(1).astype(np.int64)
    alive = np.ones(adj.shape[0], dtype=bool)
    out = []
    for _ in range(adj.shape[0]):
        cand = np.where(alive, deg, np.iinfo(np.int64).max)
        node = int(np.argmin(cand))
        out.append(node)
        alive[node] = False
        deg[adj[node] & alive] -= 1
    return np.array(out[::-1], dtype=np.int64)


def _greedy_clique(adj: np.ndarray, seeds: np.ndarray) -> int:
    """Largest clique found by greedy growth from each seed vertex (highest-degree candidate first).

    A heuristic LOWER bound. It exists for `reuse`, whose planted structure gives no formula; for the
    other three the conflict groups already supply the exact clique and this can only agree."""
    best = 0
    for s in seeds:
        cand = adj[s].copy()
        size = 1
        while cand.any():
            deg = (adj & cand[None, :]).sum(1)
            nxt = int(np.argmax(np.where(cand, deg, -1)))
            size += 1
            cand &= adj[nxt]
            cand[nxt] = False
        best = max(best, size)
    return best


def demand_bounds(groups: np.ndarray) -> dict:
    """Measure the realized union graph's demand. See the module docstring, COVERAGE VERIFICATION.

    Returns `{nodes, edges, lower, upper, exact}` where `lower <= chi <= upper` and `exact` says the
    interval collapsed. Computing chi exactly is NP-hard in general, so the interval is the honest
    object and exactness is a derived FACT about a particular realized graph -- not a claim the
    construction is allowed to make about itself.
    """
    nodes, adj = realized_graph(groups)
    v = len(nodes)
    if v == 0:
        return dict(nodes=0, edges=0, lower=0, upper=0, exact=True)
    sizes = (groups >= 0).sum(-1)
    lower = int(sizes.max())
    deg = adj.sum(1)
    seeds = np.argsort(-deg)[:min(8, v)]
    lower = max(lower, _greedy_clique(adj, seeds))
    orders = (np.arange(v), np.argsort(-deg), _degeneracy_order(adj))
    upper = min(_greedy_coloring(adj, o) for o in orders)
    return dict(nodes=int(v), edges=int(adj.sum() // 2), lower=int(lower), upper=int(upper),
                exact=bool(lower == upper))


# =================================================================== the constructions
def _validate(*, vocab_size, input_seq_len, construction, demand, keys_per_class, births,
              long_lived, pool_size, zipf_a):
    if construction not in CONSTRUCTIONS:
        raise ValueError(f"construction={construction!r} not in {CONSTRUCTIONS}.")
    if input_seq_len % 2:
        raise ValueError(f"input_seq_len={input_seq_len} must be even (the event grid is stride 2).")
    if demand < 1:
        raise ValueError(f"demand={demand} must be >= 1.")
    if keys_per_class < 1:
        raise ValueError(f"keys_per_class={keys_per_class} must be >= 1.")
    slots = input_seq_len // 2
    if construction == "overlap":
        b = births or 2 * demand
        if long_lived >= demand:
            raise ValueError(
                f"long_lived={long_lived} must be < demand={demand}: the churn window is "
                f"demand - long_lived and a width-0 window has no keys to churn, which would make "
                "the realized demand long_lived, not demand.")
        if b < demand:
            raise ValueError(
                f"births={b} < demand={demand}: fewer lifetimes are started than the window is wide, "
                f"so at most {b} keys are ever simultaneously live and the realized demand would be "
                f"{b}. Raise births or lower demand rather than shipping a cell whose nominal knob "
                "the coverage stamp will contradict.")
        events, n_keys = 2 * b, b * keys_per_class
    elif construction == "clustered":
        b, events, n_keys = 0, 2 * demand, demand * keys_per_class
    elif construction == "reuse":
        b, events = 0, 2 * demand
        n_keys = pool_size or 8 * demand
        if n_keys < demand:
            raise ValueError(f"pool_size={n_keys} < demand={demand}: a sequence cannot draw "
                             f"{demand} distinct keys from a pool of {n_keys}.")
        if zipf_a < 0:
            raise ValueError(f"zipf_a={zipf_a} must be >= 0.")
    else:
        b, events, n_keys = 0, 2 * demand, demand
    if events > slots:
        raise ValueError(
            f"the episode needs {events} event slots of 2 tokens each = {2 * events} tokens, but "
            f"input_seq_len={input_seq_len} provides {slots}. Structural: raise L or lower the "
            "construction's size, rather than letting the build assert deep inside the schedule.")
    key_region = vocab_size // 2 - FIRST_FREE_TOKEN
    if n_keys > key_region:
        raise ValueError(
            f"the construction needs a key pool of {n_keys}, but the key half of the vocabulary "
            f"holds {key_region} tokens. Raise vocab_size.")
    if vocab_size <= input_seq_len:
        raise ValueError(f"vocab_size={vocab_size} must exceed input_seq_len={input_seq_len}.")
    return slots, events, n_keys, b


def _block_episode(rng, n, keys_row, value_pool, slots, power_a):
    """The shared layout for `complete` / `clustered` / `reuse`: a write block, then power-law-placed
    queries. `keys_row` is `[n, k]`, the keys THIS sequence forces apart.

    Query placement reuses `multiquery_ar`'s power-law gap distribution verbatim (same `power_a`
    semantics), so the gap statistics of a graph-recall sequence and an MQAR sequence of the same
    (L, k) are the same distribution and any difference between the two tasks is the GRAPH.
    """
    k = keys_row.shape[1]
    order = _distinct_per_row(rng, n, k, k)                       # write order: a permutation
    rows = np.arange(n)[:, None]
    write_key = keys_row[rows, order]
    write_value = value_pool[_distinct_per_row(rng, n, len(value_pool), k)]
    write_slot = np.broadcast_to(np.arange(k), (n, k)).copy()

    space = slots - k
    p = power_a * np.arange(1, space + 1) ** (power_a - 1)
    gaps = _weighted_distinct(rng, n, p / p.sum(), k)
    q_order = _distinct_per_row(rng, n, k, k)                     # query order: another permutation
    query_key = write_key[rows, q_order]
    query_value = write_value[rows, q_order]
    query_slot = k + gaps
    groups = keys_row[:, None, :]                                 # ONE group: every key of the episode
    return write_key, write_value, write_slot, query_key, query_value, query_slot, groups


def _overlap_schedule(demand, births, long_lived):
    """The event schedule for `overlap`, as index arrays over the `2 * births` events.

    Returns `(write_of_event, query_of_event, groups_idx)` where the first two map an event index to
    a birth-slot index (or -1), and `groups_idx` is `[G, demand]` (-1 padded) listing the slot
    indices simultaneously live at each moment.

    The schedule: `Lg` long-lived slots are written first and queried last; the remaining
    `Bc = births - Lg` churn slots stream through a window of width `wc = demand - Lg` -- write slot
    `i`, and once `i >= wc` also query slot `i - wc`, so exactly `wc` churn slots are live from then
    on. Maximum simultaneous liveness is `Lg + wc = demand`, exactly, at every setting.
    """
    lg, wc = long_lived, demand - long_lived
    bc = births - lg
    writes, queries = [], []
    for i in range(lg):                                # the long-lived block, written up front
        writes.append(i)
        queries.append(-1)
    for i in range(bc):                                # the churn stream
        writes.append(lg + i)
        queries.append(lg + i - wc if i >= wc else -1)
    for j in range(max(bc - wc, 0), bc):               # flush the window still open at the end
        writes.append(-1)
        queries.append(lg + j)
    for i in range(lg):                                # ... and the long-lived queries, at the very end
        writes.append(-1)
        queries.append(i)
    groups = []
    for i in range(bc):
        live = list(range(lg)) + [lg + j for j in range(max(0, i - wc + 1), i + 1)]
        groups.append(live + [-1] * (demand - len(live)))
    if not groups:                                     # wc == demand and bc == 0 cannot happen
        groups = [list(range(lg)) + [-1] * (demand - lg)]
    return (np.array(writes, dtype=np.int64), np.array(queries, dtype=np.int64),
            np.array(groups, dtype=np.int64))


def build_episodes(
    vocab_size: int,
    num_examples: int,
    input_seq_len: int,
    seed: int,
    *,
    construction: str = "complete",
    demand: int = 16,
    keys_per_class: int = 1,
    births: int = 0,
    long_lived: int = 0,
    pool_size: int = 0,
    zipf_a: float = 1.0,
    power_a: float = 0.01,
) -> GraphEpisodes:
    """Episode ground truth for one segment. Separated from `graph_recall` so the gates can measure
    the realized graph, the liveness schedule and the write/query pairing directly."""
    slots, events, n_keys, b = _validate(
        vocab_size=vocab_size, input_seq_len=input_seq_len, construction=construction,
        demand=demand, keys_per_class=keys_per_class, births=births, long_lived=long_lived,
        pool_size=pool_size, zipf_a=zipf_a)
    rng = np.random.default_rng(seed)
    n, k = num_examples, demand
    rows = np.arange(n)[:, None]
    key_pool = FIRST_FREE_TOKEN + np.arange(n_keys, dtype=np.int64)
    value_pool = np.arange(vocab_size // 2, vocab_size, dtype=np.int64)

    if construction == "complete":
        keys_row = np.broadcast_to(key_pool, (n, k)).copy()
        parts = _block_episode(rng, n, keys_row, value_pool, slots, power_a)
    elif construction == "clustered":
        # one key per cluster: cluster c owns pool[c*m : (c+1)*m]
        pick = rng.integers(0, keys_per_class, size=(n, k))
        keys_row = key_pool[np.arange(k)[None, :] * keys_per_class + pick]
        parts = _block_episode(rng, n, keys_row, value_pool, slots, power_a)
    elif construction == "reuse":
        w = (np.arange(1, n_keys + 1, dtype=np.float64)) ** (-zipf_a)
        keys_row = key_pool[_weighted_distinct(rng, n, w / w.sum(), k)]
        parts = _block_episode(rng, n, keys_row, value_pool, slots, power_a)
    else:
        parts = None

    if parts is not None:
        write_key, write_value, write_slot, query_key, query_value, query_slot, groups = parts
    else:
        # --- overlap: an interleaved lifetime schedule -------------------------------------------
        w_of_e, q_of_e, grp_idx = _overlap_schedule(k, b, long_lived)
        # one key per birth slot, drawn from that slot's own disjoint sub-pool (the blow-up: it
        # widens |V| by `keys_per_class` and leaves chi untouched, since blowing up a vertex of a
        # perfect graph cannot raise its chromatic number)
        pick = rng.integers(0, keys_per_class, size=(n, b))
        slot_key = key_pool[np.arange(b)[None, :] * keys_per_class + pick]        # [n, B]
        slot_value = value_pool[_distinct_per_row(rng, n, len(value_pool), b)]    # [n, B]
        # the 2B events are placed on a random INCREASING injection into the slot grid, so the
        # schedule's order (and therefore the liveness structure) is preserved while the gaps vary
        place = np.sort(_distinct_per_row(rng, n, slots, len(w_of_e)), axis=1)    # [n, 2B]
        wmask, qmask = w_of_e >= 0, q_of_e >= 0
        write_key = slot_key[rows, w_of_e[wmask][None, :]]
        write_value = slot_value[rows, w_of_e[wmask][None, :]]
        write_slot = place[:, wmask]
        query_key = slot_key[rows, q_of_e[qmask][None, :]]
        query_value = slot_value[rows, q_of_e[qmask][None, :]]
        query_slot = place[:, qmask]
        groups = np.where(grp_idx[None, :, :] >= 0,
                          slot_key[:, np.clip(grp_idx, 0, None)], -1)

    meta = dict(construction=construction, demand=demand, keys_per_class=keys_per_class,
                births=b, long_lived=long_lived, pool_size=n_keys if construction == "reuse" else 0,
                zipf_a=zipf_a, power_a=power_a, input_seq_len=input_seq_len, vocab_size=vocab_size,
                event_slots=slots, events=events, key_pool_size=n_keys)
    return GraphEpisodes(write_key=write_key, write_value=write_value, write_slot=write_slot,
                         query_key=query_key, query_value=query_value, query_slot=query_slot,
                         groups=groups, key_pool=key_pool, meta=meta)


def stamp(ep: GraphEpisodes) -> dict:
    """The coverage stamp for one segment's episodes -- the measured realized graph.

    `graph_demand_nominal` is the demand the CONSTRUCTION claims, and is `0` for `reuse`, which
    claims none: its `demand` knob is keys-per-sequence, and the realized chi of a Zipf-reuse pool is
    an emergent property an order of magnitude above it (measured: k = 16 over a 512-key pool at
    zipf_a = 1.5 realizes chi in [124, 126]). Stamping the knob there would invite a cell to be read
    at a demand it does not have -- the exact substitution this field exists to make impossible.
    """
    d = demand_bounds(ep.groups)
    return {"graph_construction": ep.meta["construction"], "graph_nodes": d["nodes"],
            "graph_edges": d["edges"], "graph_demand_lower": d["lower"],
            "graph_demand_upper": d["upper"], "graph_demand_exact": d["exact"],
            "graph_demand_nominal": 0 if ep.meta["construction"] == "reuse" else ep.meta["demand"]}


def graph_recall(
    vocab_size: int,
    num_examples: int,
    input_seq_len: int,
    seed: int,
    construction: str = "complete",
    demand: int = 16,
    keys_per_class: int = 1,
    births: int = 0,
    long_lived: int = 0,
    pool_size: int = 0,
    zipf_a: float = 1.0,
    power_a: float = 0.01,
    include_slices: bool = True,
    **kwargs,
) -> DataSegment:
    """Render `build_episodes` into `(inputs, labels)` and stamp the realized graph into `slices`."""
    ep = build_episodes(
        vocab_size=vocab_size, num_examples=num_examples, input_seq_len=input_seq_len, seed=seed,
        construction=construction, demand=demand, keys_per_class=keys_per_class, births=births,
        long_lived=long_lived, pool_size=pool_size, zipf_a=zipf_a, power_a=power_a)
    n = num_examples
    rng = np.random.default_rng(seed + 1_000_003)     # rendering noise, disjoint from the episode draw

    inputs = np.full((n, input_seq_len), PAD_TOKEN, dtype=np.int64)
    labels = np.full((n, input_seq_len), -100, dtype=np.int64)
    np.put_along_axis(inputs, 2 * ep.write_slot, ep.write_key, axis=1)
    np.put_along_axis(inputs, 2 * ep.write_slot + 1, ep.write_value, axis=1)
    np.put_along_axis(inputs, 2 * ep.query_slot, ep.query_key, axis=1)
    # The label sits on the QUERY KEY position: the model reads the key and must emit the value next.
    np.put_along_axis(labels, 2 * ep.query_slot, ep.query_value, axis=1)

    # Filler EXCLUDES the key pool. `multiquery_ar` fills from the whole vocabulary, so a filler
    # token can coincide with a live key and act as an uninstructed query; the pool here is a few
    # dozen tokens out of `vocab_size`, so excluding it costs nothing and removes the ambiguity.
    holes = inputs == PAD_TOKEN
    n_holes = int(holes.sum())
    if n_holes:
        allowed = np.setdiff1d(np.arange(FIRST_FREE_TOKEN, vocab_size), ep.key_pool)
        inputs[holes] = allowed[rng.integers(0, len(allowed), size=n_holes)]

    slices = {}
    if include_slices:
        slices = {"input_seq_len": input_seq_len, "num_kv_pairs": int(ep.write_key.shape[1]),
                  **stamp(ep)}
    # Informational only. The AUTHORITATIVE copy is the one in `slices`, which the on-disk segment
    # cache stores and replays; this line is absent on a cache hit, so nothing downstream may key
    # off it (see the module docstring, COVERAGE VERIFICATION).
    print("GRAPH_RECALL_STAMP_JSON " + json.dumps(stamp(ep)), flush=True)
    return DataSegment(torch.tensor(inputs), torch.tensor(labels), slices=slices)
