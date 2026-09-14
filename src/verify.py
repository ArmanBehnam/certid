"""Phase 1 theorem checks (A-D).

Adm(G,Q) = { A subset of bidirected(G) : Q identifiable in G - A }.

  Check A (Corollary 2, upward closure)
      A subset A' subset bidirected(G)  and  identifiable(G-A)
      =>  identifiable(G-A')
  Check B (Lemma 3, nonemptiness)
      identifiable(G - bidirected(G))  always
  Check C (Lemma 4, greedy minimisation)
      greedy deletion from bidirected(G) lands in Adm, and no single-element
      deletion from the result stays in Adm
  Check D (Section 3.1, directed edges break monotonicity)
      exists G, Q with Q identifiable in G but NOT identifiable in G minus one
      directed edge. Searched systematically over all small graphs.

A violation of A, B or C means a theorem in the paper is wrong. This script does
not try to work around one; it records the counterexample and reports it.

Writes results/01_verification.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from generate import AcceptanceStats, sample_nonidentifiable_instance  # noqa: E402
from graphs import ADMG  # noqa: E402
from oracle import Oracle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 20260815


# --------------------------------------------------------------------- helpers


def subsets_of(edges, rng: random.Random, k: int):
    """A random subset of `edges` of size k, as a canonical sorted tuple."""
    return tuple(sorted(rng.sample(list(edges), k)))


def greedy_minimise(oracle: Oracle, g: ADMG, x: str, y: str) -> tuple:
    """Lemma 4: start from deleting everything, put edges back while staying in Adm.

    Returns the resulting deletion set A (a sorted tuple of bidirected edges).
    Edges are considered in a fixed (sorted) order so the result is deterministic.
    """
    A = list(g.bidirected)
    for e in sorted(g.bidirected):
        if e not in A:
            continue
        candidate = [f for f in A if f != e]
        if oracle.is_identifiable(g.remove_bidirected(candidate), [x], [y]):
            A = candidate
    return tuple(sorted(A))


# --------------------------------------------------------------------- checks


def check_ABC(args) -> dict:
    rng = random.Random(SEED)
    oracle = Oracle()
    stats = AcceptanceStats()
    t0 = time.perf_counter()

    violations_A, violations_B, violations_C = [], [], []
    n_instances = 0
    n_A_tests = 0
    frontier_sizes = []
    per_n = {}

    sizes = list(range(args.nmin, args.nmax + 1))
    per_size = args.instances // len(sizes)
    for n in sizes:
        got = 0
        while got < per_size:
            inst = sample_nonidentifiable_instance(
                rng, oracle, n, args.p_dir, args.p_bi, stats,
                max_bidirected=args.max_bidirected,
            )
            if inst is None:
                break
            g, x, y = inst.graph, inst.x, inst.y
            got += 1
            n_instances += 1
            bid = list(g.bidirected)

            # ---- Check B: deleting all bidirected edges must be identifiable
            all_gone = g.remove_bidirected(bid)
            if not oracle.is_identifiable(all_gone, [x], [y]):
                violations_B.append({"graph": g.to_dict(), "x": x, "y": y})

            # ---- Check A: sample nested pairs A subset A'
            for _ in range(args.a_samples):
                ka = rng.randint(0, len(bid))
                A = subsets_of(bid, rng, ka)
                rest = [e for e in bid if e not in set(A)]
                kextra = rng.randint(0, len(rest))
                Aprime = tuple(sorted(set(A) | set(rng.sample(rest, kextra))))
                n_A_tests += 1
                id_A = oracle.is_identifiable(g.remove_bidirected(A), [x], [y])
                if not id_A:
                    continue
                id_Ap = oracle.is_identifiable(g.remove_bidirected(Aprime), [x], [y])
                if not id_Ap:
                    violations_A.append({
                        "graph": g.to_dict(), "x": x, "y": y,
                        "A": [list(e) for e in A], "A_prime": [list(e) for e in Aprime],
                    })

            # ---- Check C: greedy minimisation
            A = greedy_minimise(oracle, g, x, y)
            in_adm = oracle.is_identifiable(g.remove_bidirected(A), [x], [y])
            minimal = True
            offender = None
            for e in A:
                smaller = tuple(f for f in A if f != e)
                if oracle.is_identifiable(g.remove_bidirected(smaller), [x], [y]):
                    minimal = False
                    offender = list(e)
                    break
            if not (in_adm and minimal):
                violations_C.append({
                    "graph": g.to_dict(), "x": x, "y": y,
                    "greedy_result": [list(e) for e in A],
                    "in_adm": in_adm, "minimal": minimal, "removable_element": offender,
                })
            frontier_sizes.append(len(A))
        per_n[n] = got

    return {
        "config": {
            "seed": SEED, "instances_requested": args.instances,
            "n_range": [args.nmin, args.nmax], "p_dir": args.p_dir, "p_bi": args.p_bi,
            "a_samples_per_instance": args.a_samples,
            "max_bidirected": args.max_bidirected,
        },
        "instances_used": n_instances,
        "instances_per_n": per_n,
        "generation": stats.as_dict(),
        "check_A_upward_closure": {
            "nested_pairs_tested": n_A_tests,
            "violations": len(violations_A),
            "examples": violations_A[:5],
        },
        "check_B_nonemptiness": {
            "instances_tested": n_instances,
            "violations": len(violations_B),
            "examples": violations_B[:5],
        },
        "check_C_greedy_minimisation": {
            "instances_tested": n_instances,
            "violations": len(violations_C),
            "examples": violations_C[:5],
            "greedy_result_size_mean": (
                sum(frontier_sizes) / len(frontier_sizes) if frontier_sizes else None
            ),
            "greedy_result_size_hist": {
                str(s): frontier_sizes.count(s) for s in sorted(set(frontier_sizes))
            },
        },
        "oracle": oracle.stats(),
        "wall_clock_seconds": round(time.perf_counter() - t0, 2),
    }


def check_D(max_n: int = 4) -> dict:
    """Systematic search: Q identifiable in G, NOT identifiable in G minus a directed edge.

    Exhaustive over all ADMGs on a fixed topological order V0 < ... < V(n-1) --
    every DAG is isomorphic to one with this order, so fixing it loses nothing for
    the purpose of finding a minimal example -- crossed with all ordered (X, Y).
    Reports the smallest example by (n, total edge count).
    """
    oracle = Oracle()
    t0 = time.perf_counter()
    found: list[dict] = []
    searched = 0
    stopped_at_n = None

    for n in range(2, max_n + 1):
        verts = [f"V{i}" for i in range(n)]
        slots = [(verts[i], verts[j]) for i in range(n) for j in range(i + 1, n)]
        for di_mask in range(1 << len(slots)):
            directed = [slots[b] for b in range(len(slots)) if di_mask >> b & 1]
            if not directed:
                continue
            for bi_mask in range(1 << len(slots)):
                bidirected = [slots[b] for b in range(len(slots)) if bi_mask >> b & 1]
                g = ADMG.create(verts, directed, bidirected)
                for x, y in itertools.permutations(verts, 2):
                    searched += 1
                    if not oracle.is_identifiable(g, [x], [y]):
                        continue
                    for e in directed:
                        g2 = g.remove_directed([e])
                        if not oracle.is_identifiable(g2, [x], [y]):
                            found.append({
                                "n": n,
                                "total_edges": len(directed) + len(bidirected),
                                "graph": g.to_dict(),
                                "graph_str": str(g),
                                "x": x, "y": y,
                                "deleted_directed_edge": list(e),
                                "graph_after_deletion": g2.to_dict(),
                                "graph_after_deletion_str": str(g2),
                            })
        if found:
            stopped_at_n = n
            break

    found.sort(key=lambda d: (d["n"], d["total_edges"]))
    smallest = found[0] if found else None
    minimal_set = [
        f for f in found
        if smallest and (f["n"], f["total_edges"]) == (smallest["n"], smallest["total_edges"])
    ]
    return {
        "search_space": f"all ADMGs on fixed topological order, n = 2..{max_n}, "
                        f"all ordered (X,Y) pairs; stopped at first n with a hit",
        "queries_searched": searched,
        "stopped_at_n": stopped_at_n,
        "examples_found": len(found),
        "smallest_example": smallest,
        "n_examples_of_minimal_size": len(minimal_set),
        "all_minimal_size_examples": minimal_set[:20],
        "oracle": oracle.stats(),
        "wall_clock_seconds": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=1000)
    ap.add_argument("--nmin", type=int, default=6)
    ap.add_argument("--nmax", type=int, default=12)
    ap.add_argument("--p-dir", type=float, default=0.35)
    ap.add_argument("--p-bi", type=float, default=0.25)
    ap.add_argument("--a-samples", type=int, default=5)
    ap.add_argument("--max-bidirected", type=int, default=15)
    ap.add_argument("--d-max-n", type=int, default=4)
    ap.add_argument("--skip-d", action="store_true")
    args = ap.parse_args()

    report = {"abc": check_ABC(args)}
    print(json.dumps({k: v for k, v in report["abc"].items()
                      if k != "generation"}, indent=2)[:3000])

    if not args.skip_d:
        print("\n--- Check D: systematic search ---")
        report["check_D_directed_edge_breaks_monotonicity"] = check_D(args.d_max_n)
        d = report["check_D_directed_edge_breaks_monotonicity"]
        print(json.dumps({k: v for k, v in d.items()
                          if k != "all_minimal_size_examples"}, indent=2))

    out = ROOT / "results" / "01_verification.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
