"""Frontier enumeration: minimal sets of bidirected edges whose removal identifies Q.

Adm(G,Q) = { A subseteq bidirected(G) : Q identifiable in G - A }.
F(G,Q)   = the subseteq-minimal elements of Adm.

Three algorithms, kept separate so each rests on different assumptions:

  frontier_exhaustive  all 2^k subsets. Minimality is checked against every
                       proper subset rather than only the (k-1)-subsets, so it
                       does not presuppose Corollary 2.
  frontier_pruned      by increasing cardinality, skipping supersets of known
                       frontier elements. Correct given Corollary 2.
  randomised_greedy    greedy deletion under independently shuffled orders.
                       Minimal by Lemma 4 for any order; different orders reach
                       different elements. A lower bound on |F| when k is too
                       large for exhaustive. Uses only is_identifiable.

Subsets are bitmasks over the canonical (sorted) bidirected edge list.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field

from graphs import ADMG
from oracle import Oracle

MAX_EXHAUSTIVE_K = 15


@dataclass
class FrontierResult:
    frontier: tuple[int, ...]              # bitmasks, sorted
    k: int                                 # |bidirected(G)|
    oracle_queries: int = 0                # subsets actually sent to the oracle
    subsets_closed: int = 0                # subsets resolved by upward closure
    subsets_total: int = 0                 # 2^k
    minimality_violations: list = field(default_factory=list)

    @property
    def sizes(self) -> list[int]:
        return sorted(bin(m).count("1") for m in self.frontier)

    def to_dict(self, edges: tuple[tuple[str, str], ...]) -> dict:
        return {
            "k": self.k,
            "n_frontier": len(self.frontier),
            "sizes": self.sizes,
            "all_same_size": len(set(self.sizes)) <= 1,
            "elements": [
                [list(edges[b]) for b in range(self.k) if m >> b & 1]
                for m in self.frontier
            ],
            "oracle_queries": self.oracle_queries,
            "subsets_closed": self.subsets_closed,
            "subsets_total": self.subsets_total,
        }


def _mask_edges(g: ADMG, mask: int):
    return [g.bidirected[b] for b in range(len(g.bidirected)) if mask >> b & 1]


def _by_cardinality(k: int):
    """All masks over k bits, increasing popcount then increasing value."""
    return sorted(range(1 << k), key=lambda m: (bin(m).count("1"), m))


# ------------------------------------------------------------------ exhaustive


def frontier_exhaustive(g: ADMG, x, y, oracle: Oracle) -> FrontierResult:
    """Ground truth. Tests every subset; verifies minimality against all proper subsets."""
    k = len(g.bidirected)
    if k > MAX_EXHAUSTIVE_K:
        raise ValueError(f"|bidirected| = {k} > {MAX_EXHAUSTIVE_K}; exhaustive refused")

    adm = set()
    for mask in range(1 << k):
        if oracle.is_identifiable(g.remove_bidirected(_mask_edges(g, mask)), x, y):
            adm.add(mask)

    # no proper subset admissible; enumerated directly rather than via
    # upward closure
    frontier = []
    for m in sorted(adm):
        bits = [b for b in range(k) if m >> b & 1]
        minimal = True
        for r in range(len(bits)):
            for combo in itertools.combinations(bits, r):
                sub = 0
                for b in combo:
                    sub |= 1 << b
                if sub in adm:
                    minimal = False
                    break
            if not minimal:
                break
        if minimal:
            frontier.append(m)

    return FrontierResult(
        frontier=tuple(sorted(frontier)),
        k=k,
        oracle_queries=1 << k,
        subsets_closed=0,
        subsets_total=1 << k,
    )


# ---------------------------------------------------------------------- pruned


class FrontierBudgetExceeded(RuntimeError):
    """Pruned enumeration hit its query budget. The instance is skipped, not guessed."""


def frontier_pruned(
    g: ADMG,
    x,
    y,
    oracle: Oracle,
    max_k: int | None = MAX_EXHAUSTIVE_K,
    query_budget: int | None = None,
) -> FrontierResult:
    """Same frontier, far fewer oracle calls, using upward closure (Corollary 2).

    `max_k` is a safety rail, not a correctness condition: cost here is adaptive
    rather than 2^k. Pass a larger value or None to go above 15.

    `query_budget` raises rather than running away on a pathological instance, so
    callers record a skip instead of a wrong frontier.
    """
    k = len(g.bidirected)
    if max_k is not None and k > max_k:
        raise ValueError(f"|bidirected| = {k} > {max_k}; refused")

    frontier: list[int] = []
    queries = closed = 0
    for mask in _by_cardinality(k):
        if any(f & mask == f for f in frontier):
            # contains a known minimal element -> admissible, not minimal
            closed += 1
            continue
        queries += 1
        if query_budget is not None and queries > query_budget:
            raise FrontierBudgetExceeded(
                f"exceeded {query_budget} oracle queries at k={k}"
            )
        if oracle.is_identifiable(g.remove_bidirected(_mask_edges(g, mask)), x, y):
            # every proper subset has smaller popcount and was already ruled out,
            # so this one is minimal
            frontier.append(mask)

    return FrontierResult(
        frontier=tuple(sorted(frontier)),
        k=k,
        oracle_queries=queries,
        subsets_closed=closed,
        subsets_total=1 << k,
    )


# ------------------------------------------------------------ randomised greedy


def greedy_minimise(
    g: ADMG, x, y, oracle: Oracle, order: list[int], start: int | None = None
) -> int:
    """Greedy deletion from an admissible start set, putting edges back where possible.

    Default start is A = bidirected(G), admissible by Lemma 3. A smaller `start`
    is allowed: run_phase3 minimises from the spurious-edge set so the result
    contains no real edge.

    `order` is walked once, restoring an edge whenever the smaller A stays
    admissible. The result is subseteq-minimal for any order (Lemma 4): for each
    bit still set, removing it was rejected at the time, and Adm is upward
    closed, so it stays rejected as A shrinks.

    Only bits in `start` are considered, which keeps a spurious-only start
    spurious-only.
    """
    k = len(g.bidirected)
    cur = (1 << k) - 1 if start is None else start
    for b in order:
        trial = cur & ~(1 << b)
        if trial == cur:
            continue
        if oracle.is_identifiable(g.remove_bidirected(_mask_edges(g, trial)), x, y):
            cur = trial
    return cur


def randomised_greedy(
    g: ADMG,
    x,
    y,
    oracle: Oracle,
    n_restarts: int,
    rng: random.Random,
    start: int | None = None,
) -> tuple[set[int], int]:
    """Distinct minimal elements from independently shuffled orders.

    Returns (masks, oracle queries used). A lower bound on |F|; measured recall
    per restart count is in results/02_greedy_recall.json. Every mask is minimal
    by Lemma 4, so precision is 1 by construction.
    """
    k = len(g.bidirected)
    bits = list(range(k)) if start is None else [b for b in range(k) if start >> b & 1]
    before = oracle.queries
    found = set()
    for _ in range(n_restarts):
        order = list(bits)
        rng.shuffle(order)
        found.add(greedy_minimise(g, x, y, oracle, order, start=start))
    return found, oracle.queries - before


def verify_minimal(g: ADMG, x, y, oracle: Oracle, mask: int) -> list[str]:
    """Explicit check that `mask` is in Adm and that no single deletion stays in Adm."""
    problems = []
    k = len(g.bidirected)
    if not oracle.is_identifiable(g.remove_bidirected(_mask_edges(g, mask)), x, y):
        problems.append("claimed frontier element is NOT admissible")
    for b in range(k):
        if not (mask >> b & 1):
            continue
        sub = mask & ~(1 << b)
        if oracle.is_identifiable(g.remove_bidirected(_mask_edges(g, sub)), x, y):
            problems.append(f"proper subset dropping bit {b} is still admissible")
    return problems
