"""Random ADMG instance generation.

Erdos-Renyi over a sampled topological order: directed edge with probability
p_dir, bidirected with probability p_bi, both only forward in the order (so the
directed part is acyclic by construction).

`sample_nonidentifiable_instance` additionally requires X to be a strict ancestor
of Y and the query to be NOT identifiable, and reports the acceptance rate.

All randomness comes from an explicitly passed `random.Random`; no global state.
Sets are never iterated where order could affect output.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from graphs import ADMG


@dataclass
class Instance:
    graph: ADMG
    x: str
    y: str

    def to_dict(self) -> dict:
        return {"graph": self.graph.to_dict(), "x": self.x, "y": self.y}


@dataclass
class AcceptanceStats:
    drawn: int = 0
    rejected_no_ancestor_pair: int = 0
    rejected_no_bidirected: int = 0
    rejected_too_many_bidirected: int = 0
    rejected_identifiable: int = 0
    accepted: int = 0
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = {
            "drawn": self.drawn,
            "rejected_no_ancestor_pair": self.rejected_no_ancestor_pair,
            "rejected_no_bidirected": self.rejected_no_bidirected,
            "rejected_too_many_bidirected": self.rejected_too_many_bidirected,
            "rejected_identifiable": self.rejected_identifiable,
            "accepted": self.accepted,
            "acceptance_rate": (self.accepted / self.drawn) if self.drawn else None,
            # what fraction of otherwise-valid draws the k cap threw away; this is
            # the truncation bias on every |F| number computed from this cell
            "truncation_rate_given_valid": (
                self.rejected_too_many_bidirected
                / (self.rejected_too_many_bidirected + self.accepted
                   + self.rejected_identifiable)
                if (self.rejected_too_many_bidirected + self.accepted
                    + self.rejected_identifiable)
                else None
            ),
        }
        d.update(self.extra)
        return d


def random_admg(rng: random.Random, n: int, p_dir: float, p_bi: float) -> ADMG:
    order = [f"V{i}" for i in range(n)]
    rng.shuffle(order)
    directed, bidirected = [], []
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p_dir:
                directed.append((order[i], order[j]))
            if rng.random() < p_bi:
                bidirected.append((order[i], order[j]))
    return ADMG.create(order, directed, bidirected)


def ancestor_pairs(g: ADMG) -> list[tuple[str, str]]:
    """All (x, y) with x a strict ancestor of y. Deterministic order."""
    return [
        (a, b)
        for a in g.vertices
        for b in g.vertices
        if a != b and b in g.descendants([a])
    ]


def sample_instance(
    rng: random.Random, n: int, p_dir: float, p_bi: float
) -> Instance | None:
    """One draw. Returns None if no valid (X, Y) pair exists."""
    g = random_admg(rng, n, p_dir, p_bi)
    pairs = ancestor_pairs(g)
    if not pairs:
        return None
    x, y = pairs[rng.randrange(len(pairs))]
    return Instance(g, x, y)


def sample_nonidentifiable_instance(
    rng: random.Random,
    oracle,
    n: int,
    p_dir: float,
    p_bi: float,
    stats: AcceptanceStats,
    max_bidirected: int | None = None,
    min_bidirected: int | None = None,
    max_tries: int = 10_000,
) -> Instance | None:
    """Draw until the query is NOT identifiable. Records why draws were rejected."""
    for _ in range(max_tries):
        stats.drawn += 1
        inst = sample_instance(rng, n, p_dir, p_bi)
        if inst is None:
            stats.rejected_no_ancestor_pair += 1
            continue
        k = len(inst.graph.bidirected)
        if k == 0:
            stats.rejected_no_bidirected += 1
            continue
        if max_bidirected is not None and k > max_bidirected:
            stats.rejected_too_many_bidirected += 1
            continue
        if min_bidirected is not None and k < min_bidirected:
            stats.rejected_no_bidirected += 1
            continue
        if oracle.is_identifiable(inst.graph, [inst.x], [inst.y]):
            stats.rejected_identifiable += 1
            continue
        stats.accepted += 1
        return inst
    return None
