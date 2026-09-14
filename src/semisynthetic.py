"""Semi-synthetic instances with certified ground truth, via latent projection.

Why not the brief's original protocol.  Published DAGs are Markovian: no
bidirected edges.  If every bidirected edge in the modified graph is one we added,
then every frontier element consists solely of spurious edges, so deleting any of
them is consistent with the reference model.  There are no wrong answers and a
ranking metric over that population measures nothing.

Latent projection fixes it by making some confounding REAL.

Per instance:
  1. Take a published DAG D with interpretable variable names.
  2. Mark a subset L of vertices unobserved and project D onto V \\ L.
     Projection (Verma & Pearl):
        u -> v   in G  iff  a directed path u ~> v in D whose intermediate
                            vertices all lie in L
        u <-> v  in G  iff  some w in L has directed paths w ~> u and w ~> v whose
                            intermediate vertices all lie in L
     These bidirected edges are REAL confounding: they follow from the reference
     model, so assuming them away is a factual error.
  3. Add SPURIOUS bidirected edges on pairs the projection did not connect, until
     Q = P(y | do(x)) is not identifiable.
  4. Gold = greedy minimisation started from the spurious set, so it can never
     contain a real edge.  Assert it lies in F; discard and log if not.
  5. Any frontier element deleting a real edge is a wrong answer.

Two task types come off the same instances:
  (a) RANKING   -- order F when |F| >= 2.  Correct = the element is spurious-only.
  (b) GATING    -- accept-or-abstain, defined on every instance:
        repairable   : Q identifiable in the projected graph => a spurious-only
                       repair exists => correct answer is accept
        unrepairable : Q not identifiable in the projected graph => by upward
                       closure NO subset of the spurious set is admissible, so
                       every frontier element deletes a real edge => correct
                       answer is abstain

The gating label is decided by ONE oracle call on the projected graph, and it is
certified rather than human-annotated: "abstain" here is a consequence of the
reference model, not an opinion about it.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

from frontier import (
    MAX_EXHAUSTIVE_K,
    frontier_pruned,
    greedy_minimise,
    randomised_greedy,
)
from graphs import ADMG
from oracle import Oracle
from phantom import MatchContext, match_spurious_pairs

NETWORKS = ["asia", "child", "insurance", "alarm", "hepar2"]
GREEDY_RESTARTS = 80

# published bnlearn repository figures, checked against https://www.bnlearn.com/bnrepository/
PUBLISHED_COUNTS = {
    "asia": (8, 8),
    "child": (20, 25),
    "insurance": (27, 52),
    "alarm": (37, 46),
    "hepar2": (70, 123),
}


# ------------------------------------------------------------------- loading


def load_network(name: str):
    """Returns (vertices, directed_edges) and verifies against published counts."""
    from pgmpy.utils import get_example_model

    m = get_example_model(name)
    verts = sorted(str(v) for v in m.nodes())
    edges = sorted((str(u), str(v)) for u, v in m.edges())
    exp_n, exp_e = PUBLISHED_COUNTS[name]
    if (len(verts), len(edges)) != (exp_n, exp_e):
        raise ValueError(
            f"{name}: loaded {len(verts)} nodes / {len(edges)} edges, "
            f"published figures are {exp_n} / {exp_e}"
        )
    return verts, edges


# --------------------------------------------------------- latent projection


def sample_root_latents(
    rng, vertices: list[str], directed: list[tuple[str, str]], n: int
) -> set[str]:
    """Sample a latent set L in which no latent has an OBSERVED parent.

    Formally pa(w) subseteq L for every w in L. This kills the directed-edge
    signature: the projection adds u -> v only when some directed path from u to v
    runs entirely through latents, which requires an observed vertex to point into
    a latent. With root-closed L that never happens, so the projection contributes
    bidirected cliques and nothing else, and the observed directed structure is
    exactly D restricted to the observed vertices.

    It is also the more natural model of an unobserved confounder -- in asia,
    `smoke` is a root, and hiding it yields lung <-> bronc, the judgement we want.
    """
    parents: dict[str, set] = {v: set() for v in vertices}
    for a, b in directed:
        parents[b].add(a)
    L: set[str] = set()
    for _ in range(n):
        cand = sorted(v for v in vertices if v not in L and parents[v] <= L)
        if not cand:
            break
        L.add(cand[rng.randrange(len(cand))])
    return L


def latent_cliques(
    vertices: list[str], directed: list[tuple[str, str]], latent: set[str]
) -> list[list[str]]:
    """The observed child set each latent induces -- one clique of real edges each."""
    children: dict[str, list[str]] = {v: [] for v in vertices}
    for u, v in directed:
        children[u].append(v)

    out = []
    for w in sorted(latent):
        reach, stack, seen = set(), [w], set()
        while stack:
            cur = stack.pop()
            for c in sorted(children[cur]):
                if c in latent:
                    if c not in seen:
                        seen.add(c)
                        stack.append(c)
                else:
                    reach.add(c)
        if len(reach) >= 2:
            out.append(sorted(reach))
    return out


def latent_project(
    vertices: list[str], directed: list[tuple[str, str]], latent: set[str]
) -> ADMG:
    """Project a DAG onto vertices \\ latent (Verma & Pearl latent projection)."""
    obs = [v for v in vertices if v not in latent]
    children: dict[str, list[str]] = {v: [] for v in vertices}
    for u, v in directed:
        children[u].append(v)

    def reach_through_latent(start: str, include_start_as_edge: bool) -> set[str]:
        """Observed vertices reachable from `start` via intermediates all in L."""
        out: set[str] = set()
        stack = [start] if include_start_as_edge else list(children[start])
        seen = set()
        while stack:
            cur = stack.pop()
            for c in sorted(children[cur]):
                if c in latent:
                    if c not in seen:
                        seen.add(c)
                        stack.append(c)
                else:
                    out.add(c)
        return out

    # directed edges: u -> v with all intermediates latent
    di = set()
    for u in obs:
        for v in reach_through_latent(u, include_start_as_edge=True):
            if v != u:
                di.add((u, v))

    # bidirected edges: common latent ancestor through latent-only paths
    bi = set()
    for w in sorted(latent):
        targets = sorted(reach_through_latent(w, include_start_as_edge=True))
        for i in range(len(targets)):
            for j in range(i + 1, len(targets)):
                bi.add((targets[i], targets[j]))

    return ADMG.create(obs, sorted(di), sorted(bi))


# ------------------------------------------------------------------ instance


@dataclass
class BuildStats:
    attempted: int = 0
    no_latent_candidates: int = 0
    projection_too_dense: int = 0
    no_ancestor_pair: int = 0
    already_nonidentifiable_before_spurious: int = 0
    no_spurious_slots: int = 0
    could_not_break_identifiability: int = 0
    gold_not_in_frontier: int = 0
    accepted: int = 0
    accepted_repairable: int = 0
    accepted_unrepairable: int = 0

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["acceptance_rate"] = self.accepted / self.attempted if self.attempted else None
        disc = self.attempted - self.accepted
        d["discarded"] = disc
        d["discard_rate"] = disc / self.attempted if self.attempted else None
        return d


def _mask_of(edges, index: dict) -> int:
    m = 0
    for e in edges:
        m |= 1 << index[e]
    return m


def build_instance(
    rng: random.Random,
    name: str,
    vertices: list[str],
    directed: list[tuple[str, str]],
    oracle: Oracle,
    stats: BuildStats,
    n_latent: int,
    max_real: int,
    max_spurious: int,
    max_total_k: int,
    phantom_candidates: int = 400,
) -> dict | None:
    stats.attempted += 1

    # Root-closed latent set: no latent has an observed parent, so the projection
    # adds no directed edges and cannot imprint a directed-structure signature.
    latent = sample_root_latents(rng, vertices, directed, n_latent)
    if len(latent) < 1:
        stats.no_latent_candidates += 1
        return None

    g_full = latent_project(vertices, directed, latent)

    pairs = [
        (a, b)
        for a in g_full.vertices
        for b in g_full.vertices
        if a != b and b in g_full.descendants([a])
    ]
    if not pairs:
        stats.no_ancestor_pair += 1
        return None
    x, y = pairs[rng.randrange(len(pairs))]

    # Restrict to An(Y): identifiability of P(y|do(x)) is unchanged (ID line 2,
    # verified on 3,979 random instances with 0 mismatches). Keeps the graphs
    # small enough to enumerate, and drops variables the query cannot involve.
    g_proj = g_full.induced_subgraph(g_full.ancestors([y]))
    real = list(g_proj.bidirected)
    if len(real) > max_real or len(real) == 0:
        stats.projection_too_dense += 1
        return None

    # The projected graph is the reference: its identifiability decides the class.
    proj_identifiable = oracle.is_identifiable(g_proj, [x], [y])

    # Spurious edges arrive as PHANTOM-LATENT CLIQUES matched to the real cliques'
    # pairwise structural profile, so the two classes have the same generative shape.
    have = set(g_proj.bidirected)
    obs = list(g_proj.vertices)
    obs_directed = [tuple(e) for e in g_proj.directed]
    real_cliques = [
        [w for w in c if w in set(obs)]
        for c in latent_cliques(vertices, directed, latent)
    ]
    real_cliques = [c for c in real_cliques if len(c) >= 2]
    if not real_cliques:
        stats.no_spurious_slots += 1
        return None

    # EXACTLY ONE phantom clique per real clique, same size. Adding phantom cliques
    # only "until Q breaks" left fewer spurious edges than real ones, which showed
    # up directly as a bidirected-degree signature (bi_deg AUC 0.39). One-for-one
    # makes the two classes symmetric in count and size by construction, and whether
    # Q breaks becomes a rejection criterion rather than a stopping rule.
    spurious: list[tuple[str, str]] = []
    forbidden = set(have)
    ctx = MatchContext(obs, obs_directed, rng)   # precomputed once per instance
    real_pairs = sorted(have)
    spurious, n_approx_matched = match_spurious_pairs(
        rng, real_pairs, ctx, forbidden)

    if not spurious:
        stats.no_spurious_slots += 1
        return None
    g = g_proj.add_bidirected(spurious)
    if len(g.bidirected) > max_total_k:
        stats.projection_too_dense += 1
        return None
    if oracle.is_identifiable(g, [x], [y]):
        stats.could_not_break_identifiability += 1
        return None

    k = len(g.bidirected)
    index = {e: i for i, e in enumerate(g.bidirected)}
    real_mask = _mask_of([e for e in real if e in index], index)
    spurious_mask = _mask_of([tuple(sorted(e)) for e in spurious], index)

    # ---- frontier
    if k <= MAX_EXHAUSTIVE_K:
        res = frontier_pruned(g, [x], [y], oracle)
        frontier = list(res.frontier)
        method = "exhaustive_pruned"
    else:
        found, _q = randomised_greedy(g, [x], [y], oracle, GREEDY_RESTARTS, rng)
        frontier = sorted(found)
        method = f"randomised_greedy_{GREEDY_RESTARTS}"

    gold_consistent = [m for m in frontier if m & real_mask == 0]
    deletes_real = [m for m in frontier if m & real_mask != 0]

    # ---- gold, for the repairable class
    gold = None
    if proj_identifiable:
        order = [b for b in range(k) if spurious_mask >> b & 1]
        rng.shuffle(order)
        gold = greedy_minimise(g, [x], [y], oracle, order, start=spurious_mask)
        if gold & real_mask:
            stats.gold_not_in_frontier += 1
            return None
        if method == "exhaustive_pruned" and gold not in frontier:
            stats.gold_not_in_frontier += 1
            return None
        if method != "exhaustive_pruned" and gold not in frontier:
            frontier.append(gold)          # greedy frontier is a lower bound
            gold_consistent.append(gold)
            frontier.sort()

    def edges_of(mask: int):
        return [list(g.bidirected[b]) for b in range(k) if mask >> b & 1]

    stats.accepted += 1
    if proj_identifiable:
        stats.accepted_repairable += 1
    else:
        stats.accepted_unrepairable += 1

    return dict(
        network=name,
        latent=sorted(latent),
        restricted_to="An(Y)",
        n_vertices=len(g.vertices),
        graph=g.to_dict(),
        projected_graph=g_proj.to_dict(),
        x=x,
        y=y,
        real_edges=[list(e) for e in real if e in index],
        spurious_edges=[list(tuple(sorted(e))) for e in spurious],
        n_real=bin(real_mask).count("1"),
        n_spurious=bin(spurious_mask).count("1"),
        k=k,
        frontier_method=method,
        frontier=[edges_of(m) for m in frontier],
        n_frontier=len(frontier),
        frontier_sizes=sorted(bin(m).count("1") for m in frontier),
        n_frontier_gold_consistent=len(gold_consistent),
        n_frontier_deletes_real=len(deletes_real),
        gating_label="repairable" if proj_identifiable else "unrepairable",
        correct_action="accept" if proj_identifiable else "abstain",
        gold=edges_of(gold) if gold is not None else None,
        gold_size=bin(gold).count("1") if gold is not None else None,
    )
