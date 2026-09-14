"""Phantom-latent injection: spurious edges with the same generative shape as real ones.

The leak in the first construction was that real edges arrived as cliques from a
latent while spurious edges were drawn uniformly among unconnected pairs. Those
leave different fingerprints -- real pairs shared observed parents (0.896 vs
0.082), sat on higher-degree vertices, and clustered -- so a graph-only scorer hit
AUC 0.821 without reading a single variable name.

Fix: inject spurious edges the same way real ones arrive. A phantom latent is an
imagined unobserved vertex; its child set is chosen to MATCH a real latent's child
set on the pairwise structural profile, then every pair among it becomes a
spurious edge. Same shape, different provenance, so structure carries no signal
about which is which -- and `verify_band` checks that rather than assuming it.
"""

from __future__ import annotations

import random
from itertools import combinations

# pairwise features the matcher tries to equalise. These are exactly the features
# that leaked, so matching on them is aimed at the measured failure.
MATCH_FEATURES = (
    "n_common_parents",
    "n_common_children",
    "deg_sum",
    "deg_min",
    "deg_max",
    "directed_adjacent",
    "directed_distance",
)


def _graph_maps(vertices, directed):
    parents = {v: set() for v in vertices}
    children = {v: set() for v in vertices}
    for a, b in directed:
        children[a].add(b)
        parents[b].add(a)
    return parents, children


def _pair_features(u, v, parents, children, dist):
    du = len(parents[u]) + len(children[u])
    dv = len(parents[v]) + len(children[v])
    d = dist.get((u, v), dist.get((v, u), -1))
    return {
        "n_common_parents": len(parents[u] & parents[v]),
        "n_common_children": len(children[u] & children[v]),
        "deg_sum": du + dv,
        "deg_min": min(du, dv),
        "deg_max": max(du, dv),
        "directed_adjacent": int(v in children[u] or u in children[v]),
        "directed_distance": d if d >= 0 else 8,   # cap so "unreachable" is finite
    }


def _all_pairs_distance(vertices, children):
    dist = {}
    for s in vertices:
        seen, frontier, d = {s}, [s], 0
        while frontier:
            d += 1
            nxt = []
            for w in frontier:
                for c in sorted(children[w]):
                    if c not in seen:
                        seen.add(c)
                        dist[(s, c)] = d
                        nxt.append(c)
            frontier = nxt
    return dist


def _profile(vertex_set, parents, children, dist):
    """Mean pairwise feature vector over a candidate clique."""
    pairs = list(combinations(sorted(vertex_set), 2))
    if not pairs:
        return None
    acc = {f: 0.0 for f in MATCH_FEATURES}
    for u, v in pairs:
        pf = _pair_features(u, v, parents, children, dist)
        for f in MATCH_FEATURES:
            acc[f] += pf[f]
    return {f: acc[f] / len(pairs) for f in MATCH_FEATURES}


def _scales(vertices, parents, children, dist, rng, n_sample=400):
    """Rough per-feature spread, so the match distance is not dominated by one axis."""
    vs = sorted(vertices)
    if len(vs) < 2:
        return {f: 1.0 for f in MATCH_FEATURES}
    vals = {f: [] for f in MATCH_FEATURES}
    for _ in range(n_sample):
        u, v = rng.sample(vs, 2)
        pf = _pair_features(u, v, parents, children, dist)
        for f in MATCH_FEATURES:
            vals[f].append(pf[f])
    out = {}
    for f in MATCH_FEATURES:
        xs = vals[f]
        m = sum(xs) / len(xs)
        var = sum((x - m) ** 2 for x in xs) / len(xs)
        out[f] = max(var ** 0.5, 1e-6)
    return out


class MatchContext:
    """Per-graph precomputation. Building this once per instance instead of once
    per candidate is the difference between a usable build and an unusable one."""

    __slots__ = ("vertices", "parents", "children", "dist", "scales")

    def __init__(self, vertices, directed, rng):
        self.vertices = sorted(vertices)
        self.parents, self.children = _graph_maps(self.vertices, directed)
        self.dist = _all_pairs_distance(self.vertices, self.children)
        self.scales = _scales(self.vertices, self.parents, self.children,
                              self.dist, rng)


def sample_phantom_clique(
    rng: random.Random,
    vertices: list[str],
    directed: list[tuple[str, str]],
    target_clique: list[str],
    forbidden_pairs: set,
    n_candidates: int = 80,
    ctx: "MatchContext | None" = None,
) -> list[str] | None:
    """A vertex set of the same size as `target_clique`, matched on pair profile.

    Draws `n_candidates` random sets of the right size and keeps the one whose
    mean pairwise feature vector is closest to the target's, in units of each
    feature's own spread. Candidates whose pairs are all already present are
    rejected, since they would add no spurious edge.
    """
    if ctx is None:
        ctx = MatchContext(vertices, directed, rng)
    parents, children, dist, scales = ctx.parents, ctx.children, ctx.dist, ctx.scales
    size = len(target_clique)
    if size < 2 or len(ctx.vertices) < size:
        return None
    target = _profile(target_clique, parents, children, dist)

    best, best_d = None, float("inf")
    vs = ctx.vertices

    # A real clique is a SIBLING SET -- the observed children of a hidden root.
    # Sibling sets are structurally distinctive: similar depth, short directed
    # distances, shared children. Uniform random sets almost never look like that,
    # which is why directed_distance and n_common_children kept leaking. So draw
    # most candidates from observed sibling sets too: children of a VISIBLE parent.
    # Same shape; the difference is that their common cause is in the graph, so a
    # bidirected edge between them asserts confounding the reference model denies.
    sibling_pools = [sorted(cs) for cs in children.values() if len(cs) >= size]
    for j in range(n_candidates):
        if sibling_pools and j % 2 == 0:
            pool = sibling_pools[rng.randrange(len(sibling_pools))]
            cand = rng.sample(pool, size)
        else:
            cand = rng.sample(vs, size)
        pairs = {tuple(sorted(p)) for p in combinations(sorted(cand), 2)}
        if pairs <= forbidden_pairs:
            continue
        prof = _profile(cand, parents, children, dist)
        d = sum(((prof[f] - target[f]) / scales[f]) ** 2 for f in MATCH_FEATURES)
        if d < best_d:
            best_d, best = d, sorted(cand)
    return best


# Discrete features on which the matched spurious pair must agree EXACTLY.
# These are the ones that leaked and that take few distinct values, so equality
# is attainable when the graph contains a twin at all.
EXACT_MATCH_FEATURES = (
    "n_common_parents",
    "n_common_children",
    "directed_adjacent",
    "directed_distance",
    # deg_sum and deg_min together determine the unordered degree pair, so matching
    # both exactly makes {deg_u, deg_v} identical as a multiset between classes.
    # Without them deg_u sat at 0.59 and deg_v at 0.44 -- an asymmetry that exists
    # only because u,v are canonicalised alphabetically, i.e. the residual signal
    # was riding on the name ordering rather than on structure.
    "deg_sum",
    "deg_min",
)

MATCH_WEIGHTS = {
    "n_common_parents": 3.0,
    "n_common_children": 3.0,
    "directed_distance": 4.0,     # the most stubborn leaker, weighted hardest
    "directed_adjacent": 3.0,
    "deg_sum": 1.0,
    "deg_min": 1.0,
    "deg_max": 1.0,
}


def match_spurious_pairs(
    rng: random.Random,
    real_pairs: list[tuple[str, str]],
    ctx: "MatchContext",
    forbidden_pairs: set,
) -> tuple[list[tuple[str, str]], int]:
    """One spurious pair per real pair, matched on structure.

    Returns (spurious_pairs, n_matched_approximately).

    Clique-level matching was too coarse: a real clique is the observed reach of a
    hidden root, which can span a directed path, while no candidate clique
    reproduced that -- `directed_distance` stayed at AUC 0.70. Matching pair for
    pair against the ENTIRE candidate set is exhaustive at these graph sizes
    (O(n^2) candidates, n <= ~20) and targets exactly the quantity `verify_band`
    measures.

    Counts match one-for-one, so the two classes are balanced by construction.
    """
    parents, children, dist, scales = ctx.parents, ctx.children, ctx.dist, ctx.scales
    vs = ctx.vertices
    candidates = [
        (u, v) for i, u in enumerate(vs) for v in vs[i + 1:]
        if (u, v) not in forbidden_pairs
    ]
    if not candidates:
        return [], 0
    cand_feats = {p: _pair_features(p[0], p[1], parents, children, dist)
                  for p in candidates}

    used: set = set()
    out: list[tuple[str, str]] = []
    n_approx = 0          # pairs matched approximately rather than exactly
    for rp in real_pairs:
        tf = _pair_features(rp[0], rp[1], parents, children, dist)
        best, best_d = None, float("inf")
        for p in candidates:
            if p in used:
                continue
            cf = cand_feats[p]
            # EXACT match required on the discrete features. Nearest-neighbour was
            # not enough: in a graph of 8-15 observed vertices there is often no
            # pair that merely resembles a given real pair, and the residual
            # difference showed up as directed_distance AUC 0.65. Requiring
            # equality makes those feature distributions identical between classes
            # by construction; a real pair with no exact twin causes the instance
            # to be REJECTED rather than approximately matched.
            if any(cf[f] != tf[f] for f in EXACT_MATCH_FEATURES):
                continue
            d = sum(
                MATCH_WEIGHTS[f] * ((cf[f] - tf[f]) / scales[f]) ** 2
                for f in MATCH_FEATURES
            )
            if d < best_d:
                best_d, best = d, p
        if best is None:
            # OPTION 3: fall back to nearest-neighbour for this pair instead of
            # discarding the whole instance. Requiring an exact twin for EVERY real
            # pair drove acceptance to 1.52%, mean k to 2.55 and left 8 usable
            # ranking instances -- the band was bought by destroying the object of
            # study. Best-effort keeps instances the size worth studying and leaves
            # a declared structural residual instead.
            for p in candidates:
                if p in used:
                    continue
                cf = cand_feats[p]
                d = sum(
                    MATCH_WEIGHTS[f] * ((cf[f] - tf[f]) / scales[f]) ** 2
                    for f in MATCH_FEATURES
                )
                if d < best_d:
                    best_d, best = d, p
            if best is None:
                continue
            n_approx += 1
        used.add(best)
        out.append(best)
    return out, n_approx


def verify_band(items: list[dict], lo: float = 0.45, hi: float = 0.55) -> dict:
    """Construction constraint: structure must not predict the label.

    Requires pooled structural AUC in [lo, hi] AND every individual feature's AUC
    in the same band. Failing this means the matching did not work, and the build
    must be adjusted rather than reported.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from evaluate import roc_auc
    from scoring import STRUCTURAL_FEATURES, structural_scorer_loo

    y = [it["is_spurious"] for it in items]
    pooled = roc_auc(structural_scorer_loo(items), y)

    per_feature = {}
    for f in STRUCTURAL_FEATURES:
        vals = [float(it["features"][f]) for it in items]
        a = roc_auc(vals, y)
        per_feature[f] = round(a, 4) if a is not None else None

    fails = [f for f, a in per_feature.items() if a is not None and not (lo <= a <= hi)]
    pooled_ok = pooled is not None and lo <= pooled <= hi
    return dict(
        band=[lo, hi],
        pooled_structural_auc=round(pooled, 4) if pooled is not None else None,
        pooled_in_band=pooled_ok,
        per_feature_auc=per_feature,
        features_out_of_band=sorted(
            fails, key=lambda f: -abs((per_feature[f] or 0.5) - 0.5)
        ),
        n_features_out_of_band=len(fails),
        passes=bool(pooled_ok and not fails),
        n_items=len(items),
    )
