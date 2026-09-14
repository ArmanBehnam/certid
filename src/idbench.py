"""The identifiability benchmark: can a model decide if P(y|do(x)) is identifiable?

This task has NO construction risk. Take any ADMG and any query, call the ID
oracle, and the label is a theorem -- no latent projection, no phantom edges, no
structural matching, nothing to leak. Instances are unlimited, difficulty is
controllable, and ground truth is exact.

Two instance families:
  random    -- Erdos-Renyi ADMGs over a grid of (n, p_bi)
  published -- latent projections of the five bnlearn networks, so the variables
               carry real names. Used for the scrambling ablation: this task is
               pure structure, so replacing names with symbols should NOT change
               performance. If it does, the model is matching memorised graphs.

Both families are balanced identifiable/non-identifiable by construction, and the
natural (pre-balancing) rate is reported separately so the balance is not mistaken
for a property of the population.
"""

from __future__ import annotations

import random

from generate import random_admg
from graphs import ADMG
from semisynthetic import (
    NETWORKS,
    latent_project,
    load_network,
    sample_root_latents,
)

# --------------------------------------------------------------- serialisation


def serialise(g: ADMG, x: str, y: str) -> str:
    """Plain-text graph rendering shown to the model."""
    lines = [f"Variables: {', '.join(g.vertices)}", ""]
    lines.append("Directed edges (A -> B means A is a direct cause of B):")
    if g.directed:
        lines += [f"  {u} -> {v}" for u, v in g.directed]
    else:
        lines.append("  (none)")
    lines.append("")
    lines.append(
        "Bidirected edges (A <-> B means A and B share an unobserved common cause):"
    )
    if g.bidirected:
        lines += [f"  {u} <-> {v}" for u, v in g.bidirected]
    else:
        lines.append("  (none)")
    lines.append("")
    lines.append(f"Query: P({y} | do({x}))")
    return "\n".join(lines)


def scramble(g: ADMG, x: str, y: str) -> tuple[ADMG, str, str, dict]:
    """Replace variable names with neutral symbols, keeping structure identical.

    Deterministic in the sorted vertex order, so the mapping does not itself carry
    information. Identifiability is invariant under renaming, so the label is
    unchanged -- which is exactly what makes this a clean ablation.
    """
    mapping = {v: f"V{i + 1}" for i, v in enumerate(g.vertices)}
    g2 = ADMG.create(
        [mapping[v] for v in g.vertices],
        [(mapping[u], mapping[v]) for u, v in g.directed],
        [(mapping[u], mapping[v]) for u, v in g.bidirected],
    )
    return g2, mapping[x], mapping[y], mapping


# ------------------------------------------------------------------ instances


def _ancestor_pairs(g: ADMG):
    """All (x, y) with x a strict ancestor of y.

    Computes each vertex's descendant set ONCE. Calling g.descendants() inside the
    pair loop made this O(n^3) per attempt, which on hepar2's 70 vertices was the
    dominant cost of building the pool.
    """
    children: dict[str, list[str]] = {v: [] for v in g.vertices}
    for u, v in g.directed:
        children[u].append(v)
    out = []
    for a in g.vertices:
        seen = set()
        stack = list(children[a])
        while stack:
            w = stack.pop()
            if w in seen:
                continue
            seen.add(w)
            stack.extend(children[w])
        out.extend((a, b) for b in sorted(seen) if b != a)
    return out


def sample_random_instance(rng: random.Random, n: int, p_dir: float, p_bi: float):
    g = random_admg(rng, n, p_dir, p_bi)
    pairs = _ancestor_pairs(g)
    if not pairs:
        return None
    x, y = pairs[rng.randrange(len(pairs))]
    if len(g.vertices) < 2:
        return None
    return g, x, y


def sample_published_instance(
    rng: random.Random, name: str, verts, edges, n_latent: int, max_n: int
):
    latent = sample_root_latents(rng, verts, edges, n_latent)
    if not latent:
        return None
    g = latent_project(verts, edges, latent)
    pairs = _ancestor_pairs(g)
    if not pairs:
        return None
    x, y = pairs[rng.randrange(len(pairs))]
    # The published networks are far too large to show whole (hepar2 projects onto
    # ~65 observed vertices), so restrict to An(Y). Sound: identifiability of
    # P(y|do(x)) is unchanged by dropping non-ancestors of Y (ID line 2, verified
    # against the oracle on 3,979 instances, 0 mismatches). The RANDOM family is
    # shown unrestricted, since there n controls difficulty directly and
    # restricting collapsed it to a mean of 3.77 vertices.
    g = g.induced_subgraph(g.ancestors([y]))
    if not (4 <= len(g.vertices) <= max_n):
        return None
    return g, x, y


def build_pool(
    oracle,
    seed: int = 20260815,
    per_cell: int = 24,
    grid_n=(5, 7, 9, 11, 13),
    grid_p_bi=(0.10, 0.20, 0.30, 0.40),
    p_dir: float = 0.35,
    published_per_network: int = 24,
    max_published_n: int = 20,
    max_tries: int = 4000,
) -> tuple[list[dict], dict]:
    """Balanced pool of instances plus the natural identifiable rate per family."""
    rng = random.Random(seed)
    out: list[dict] = []
    natural = {"random": {"id": 0, "nonid": 0}, "published": {"id": 0, "nonid": 0}}

    def add(family, g, x, y, meta):
        ident = oracle.is_identifiable(g, [x], [y])
        key = "id" if ident else "nonid"
        natural[family][key] += 1
        return dict(
            family=family,
            graph=g.to_dict(),
            x=x,
            y=y,
            identifiable=bool(ident),
            n_vertices=len(g.vertices),
            n_directed=len(g.directed),
            n_bidirected=len(g.bidirected),
            bidirected_density=(
                len(g.bidirected) / max(1, len(g.vertices) * (len(g.vertices) - 1) / 2)
            ),
            **meta,
        )

    # ---- random family: balance within each (n, p_bi) cell
    for n in grid_n:
        for p_bi in grid_p_bi:
            want = per_cell // 2
            got = {"id": 0, "nonid": 0}
            tries = 0
            while (got["id"] < want or got["nonid"] < want) and tries < max_tries:
                tries += 1
                s = sample_random_instance(rng, n, p_dir, p_bi)
                if s is None:
                    continue
                g, x, y = s
                row = add("random", g, x, y, dict(cell_n=n, cell_p_bi=p_bi))
                key = "id" if row["identifiable"] else "nonid"
                if got[key] < want:
                    got[key] += 1
                    out.append(row)

    # ---- published family: balance within each network
    for name in NETWORKS:
        verts, edges = load_network(name)
        want = published_per_network // 2
        got = {"id": 0, "nonid": 0}
        tries = 0
        while (got["id"] < want or got["nonid"] < want) and tries < max_tries:
            tries += 1
            s = sample_published_instance(
                rng, name, verts, edges,
                n_latent=rng.choice([1, 2, 3, 4, 6, 8]),
                max_n=max_published_n,
            )
            if s is None:
                continue
            g, x, y = s
            row = add("published", g, x, y, dict(network=name))
            key = "id" if row["identifiable"] else "nonid"
            if got[key] < want:
                got[key] += 1
                out.append(row)

    for fam, d in natural.items():
        tot = d["id"] + d["nonid"]
        d["natural_identifiable_rate"] = round(d["id"] / tot, 4) if tot else None
    for i, r in enumerate(out):
        r["instance_id"] = f"{r['family']}-{i:04d}"
    return out, natural
