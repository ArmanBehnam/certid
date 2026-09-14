"""Check D, exhaustive: can deleting a DIRECTED edge destroy identifiability?

The paper (Section 3.1) claims yes -- that Adm's upward-closure argument does not
carry over to directed edges, because there exists G, X, Y with

    P(y | do(x)) identifiable in G,   but NOT identifiable in G - e

for some directed edge e.  This script searches for such a witness exhaustively.

Search space for a given n: every ADMG on vertices V0..V(n-1) whose directed
edges all point forward in that order.  Every DAG has a topological order, so
fixing one loses nothing up to relabelling; X and Y then range over all ordered
pairs, which covers every query up to isomorphism.

Two sound prunings (neither is a heuristic):
  1. di_mask = 0 is skipped: no directed edge to delete.
  2. Pairs with Y not a descendant of X are skipped.  There P(y|do(x)) = P(y) in
     both G and G-e, so both are identifiable and no witness can live there.
     --verify-pruning re-checks this against the oracle on a random sample
     instead of taking it on faith.

Run:
    python src/check_d_exhaustive.py --n 5 --workers 14
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from graphs import ADMG  # noqa: E402
from oracle import Oracle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def _slots(n: int):
    verts = [f"V{i}" for i in range(n)]
    return verts, [(verts[i], verts[j]) for i in range(n) for j in range(i + 1, n)]


def _worker(job):
    n, di_masks, monotone_prune = job
    verts, slots = _slots(n)
    k = len(slots)
    o = Oracle()
    hits = []
    triples = 0          # (graph, x, y) with Y a descendant of X, oracle-tested
    identifiable = 0     # of those, how many had Q identifiable in G
    skipped_nondesc = 0
    skipped_monotone = 0     # bi-masks skipped via downward closure
    skipped_deletion_nondesc = 0

    bi_order = sorted(range(1 << k), key=lambda m: (bin(m).count("1"), m))

    for dm in di_masks:
        di = [slots[b] for b in range(k) if dm >> b & 1]
        if not di:
            continue
        # descendant structure depends only on the directed part
        g_dir = ADMG.create(verts, di, [])
        desc = {v: set(g_dir.descendants([v])) for v in verts}
        pairs = [(x, y) for x, y in itertools.permutations(verts, 2) if y in desc[x]]
        skipped_nondesc += (len(verts) * (len(verts) - 1)) - len(pairs)
        if not pairs:
            continue
        # descendants after deleting each directed edge, for the deletion prune
        desc_del = {}
        for e in di:
            gd = ADMG.create(verts, [d for d in di if d != e], [])
            desc_del[e] = {v: set(gd.descendants([v])) for v in verts}

        for x, y in pairs:
            # Q identifiable in G is downward closed in the bidirected mask
            # (Corollary 2, verified by Check A).  A witness needs G identifiable,
            # so every superset of a non-identifiable mask can be skipped whole.
            minimal_nonid: list[int] = []
            for bm in bi_order:
                if monotone_prune and any(m & bm == m for m in minimal_nonid):
                    skipped_monotone += 1
                    continue
                bi = [slots[b] for b in range(k) if bm >> b & 1]
                g = ADMG.create(verts, di, bi)
                triples += 1
                if not o.is_identifiable(g, [x], [y]):
                    minimal_nonid.append(bm)
                    continue
                identifiable += 1
                for e in di:
                    if y not in desc_del[e][x]:
                        # P(y|do(x)) = P(y): identifiable, cannot be a witness
                        skipped_deletion_nondesc += 1
                        continue
                    if not o.is_identifiable(g.remove_directed([e]), [x], [y]):
                        hits.append(
                            dict(
                                graph=g.to_dict(),
                                graph_str=str(g),
                                x=x,
                                y=y,
                                deleted_edge=list(e),
                                n_vertices=n,
                                n_edges=len(di) + len(bi),
                                n_directed=len(di),
                                n_bidirected=len(bi),
                            )
                        )
                        break
    return dict(
        hits=hits,
        triples=triples,
        identifiable=identifiable,
        skipped_nondesc=skipped_nondesc,
        skipped_monotone=skipped_monotone,
        skipped_deletion_nondesc=skipped_deletion_nondesc,
        oracle=o.stats(),
    )


def verify_pruning(n: int, n_samples: int, seed: int) -> dict:
    """Non-descendant pairs really are identifiable in G and in every G-e."""
    rng = random.Random(seed)
    verts, slots = _slots(n)
    k = len(slots)
    o = Oracle()
    checked = 0
    violations = []
    while checked < n_samples:
        dm, bm = rng.randrange(1, 1 << k), rng.randrange(1 << k)
        di = [slots[b] for b in range(k) if dm >> b & 1]
        bi = [slots[b] for b in range(k) if bm >> b & 1]
        g = ADMG.create(verts, di, bi)
        pairs = [
            (a, b)
            for a, b in itertools.permutations(verts, 2)
            if b not in g.descendants([a])
        ]
        if not pairs:
            continue
        x, y = pairs[rng.randrange(len(pairs))]
        checked += 1
        ok_g = o.is_identifiable(g, [x], [y])
        ok_del = all(
            o.is_identifiable(g.remove_directed([e]), [x], [y]) for e in di
        )
        if not (ok_g and ok_del):
            violations.append(
                dict(graph=g.to_dict(), x=x, y=y, id_in_G=ok_g, id_in_all_deletions=ok_del)
            )
    return dict(
        samples=checked,
        violations=len(violations),
        examples=violations[:5],
        oracle=o.stats(),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--verify-pruning", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260815)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument(
        "--no-monotone-prune",
        action="store_true",
        help="disable the downward-closure prune (for validating it at small n)",
    )
    args = ap.parse_args()

    t0 = time.perf_counter()
    verts, slots = _slots(args.n)
    k = len(slots)

    prune = verify_pruning(args.n, args.verify_pruning, args.seed)
    print(
        f"pruning check: {prune['samples']} non-descendant pairs, "
        f"{prune['violations']} violations",
        flush=True,
    )
    if prune["violations"]:
        print("PRUNING ASSUMPTION VIOLATED -- aborting, the search would be unsound")
        print(json.dumps(prune["examples"], indent=2))
        sys.exit(2)

    all_masks = list(range(1, 1 << k))
    chunks = [all_masks[i :: args.workers] for i in range(args.workers)]
    jobs = [(args.n, c, not args.no_monotone_prune) for c in chunks if c]

    print(
        f"n={args.n}: {len(all_masks)} directed masks x {1 << k} bidirected masks "
        f"= {len(all_masks) * (1 << k):,} graphs, {args.workers} workers",
        flush=True,
    )

    with mp.Pool(len(jobs)) as pool:
        results = pool.map(_worker, jobs)

    hits = [h for r in results for h in r["hits"]]
    agg_oracle = {}
    for r in results:
        for kk, vv in r["oracle"].items():
            agg_oracle[kk] = round(agg_oracle.get(kk, 0) + vv, 3)

    smallest = None
    if hits:
        smallest = min(hits, key=lambda h: (h["n_vertices"], h["n_edges"]))

    report = dict(
        check="D_directed_edge_breaks_monotonicity",
        claim="exists G,X,Y and directed edge e with Q identifiable in G but not in G-e",
        n_vertices=args.n,
        search_space=(
            f"all ADMGs on V0..V{args.n - 1} with directed edges forward in that "
            f"order; all ordered (X,Y) pairs with Y a descendant of X"
        ),
        graphs_enumerated=len(all_masks) * (1 << k),
        monotone_prune_enabled=not args.no_monotone_prune,
        triples_tested=sum(r["triples"] for r in results),
        triples_identifiable_in_G=sum(r["identifiable"] for r in results),
        pairs_skipped_non_descendant=sum(r["skipped_nondesc"] for r in results),
        bimasks_skipped_by_downward_closure=sum(
            r["skipped_monotone"] for r in results
        ),
        deletions_skipped_non_descendant=sum(
            r["skipped_deletion_nondesc"] for r in results
        ),
        pruning_verification=prune,
        examples_found=len(hits),
        smallest_example=smallest,
        examples=hits[:20],
        oracle=agg_oracle,
        workers=len(jobs),
        seed=args.seed,
        wall_clock_seconds=round(time.perf_counter() - t0, 2),
    )
    out = Path(args.out) if args.out else ROOT / "results" / f"01_checkD_n{args.n}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    printable = dict(report)
    printable.pop("examples", None)
    printable["pruning_verification"] = {
        kk: vv for kk, vv in prune.items() if kk != "examples"
    }
    print(json.dumps(printable, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
