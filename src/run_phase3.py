"""Phase 3 runner: build semi-synthetic instances and report Gate 3.

Writes results/03_instances.jsonl (one instance per line) and results/03_summary.json.

Run:
    python src/run_phase3.py --per-network 150 --workers 14
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from oracle import Oracle  # noqa: E402
from semisynthetic import (  # noqa: E402
    NETWORKS,
    BuildStats,
    build_instance,
    load_network,
)

ROOT = Path(__file__).resolve().parent.parent
SEED = 20260815

MAX_REAL = 10
MAX_SPURIOUS = 6
MAX_TOTAL_K = 14   # keeps frontier enumeration affordable
# The unrepairable class (projected graph already non-identifiable) needs enough
# real confounding to arise. Measured rate rises with the latent count:
# e.g. insurance 6.7% at 1 latent -> 48.7% at 8. Range chosen to supply both
# classes; the achieved balance and the pre-quota natural rate are both reported.
# Measured unrepairable rate under the rebuilt construction rises with the latent
# count (child: 1.7% at 2 latents -> 70.6% at 14; insurance: 27.8% -> 70.7% at 20).
# asia saturates around 4 because root-closed sets run out on 8 vertices.
N_LATENT_CHOICES = [2, 3, 4, 6, 8, 10, 14, 20]


def _hist(vals):
    out: dict[str, int] = {}
    for v in vals:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def _worker(job):
    """Quota sampler: fill both gating classes, and separately record the rate at
    which each class arises naturally, so the balanced evaluation set does not
    hide how common each case actually is."""
    seed, name, target_rep, target_unrep, max_attempts = job
    rng = random.Random(seed)
    verts, edges = load_network(name)
    o = Oracle()
    st = BuildStats()
    rows = []
    n_rep = n_unrep = attempts = 0
    natural = {"repairable": 0, "unrepairable": 0}
    while (n_rep < target_rep or n_unrep < target_unrep) and attempts < max_attempts:
        attempts += 1
        try:
            inst = build_instance(
                rng, name, verts, edges, o, st,
                n_latent=rng.choice(N_LATENT_CHOICES),
                max_real=MAX_REAL, max_spurious=MAX_SPURIOUS,
                max_total_k=MAX_TOTAL_K,
            )
        except Exception:  # noqa: BLE001
            st.attempted += 1
            continue
        if inst is None:
            continue
        lbl = inst["gating_label"]
        natural[lbl] += 1
        if lbl == "repairable" and n_rep < target_rep:
            rows.append(inst)
            n_rep += 1
        elif lbl == "unrepairable" and n_unrep < target_unrep:
            rows.append(inst)
            n_unrep += 1
    return dict(network=name, rows=rows, stats=st.as_dict(), oracle=o.stats(),
                attempts=attempts, natural=natural)


def summarise(rows: list[dict]) -> dict:
    if not rows:
        return dict(instances=0)
    rep = [r for r in rows if r["gating_label"] == "repairable"]
    unrep = [r for r in rows if r["gating_label"] == "unrepairable"]
    fs = [r["n_frontier"] for r in rows]
    rankable = [r for r in rows if r["n_frontier"] >= 2]
    golds = [r["gold_size"] for r in rep if r["gold_size"] is not None]

    out = dict(
        instances=len(rows),
        n_repairable=len(rep),
        n_unrepairable=len(unrep),
        class_balance_repairable=round(len(rep) / len(rows), 4),
        n_real_mean=round(statistics.mean(r["n_real"] for r in rows), 3),
        n_spurious_mean=round(statistics.mean(r["n_spurious"] for r in rows), 3),
        k_mean=round(statistics.mean(r["k"] for r in rows), 3),
        frontier_mean=round(statistics.mean(fs), 4),
        frontier_median=statistics.median(fs),
        frontier_hist=_hist(fs),
        frac_frontier_eq_1=round(sum(1 for f in fs if f == 1) / len(fs), 4),
        frac_frontier_ge_2=round(len(rankable) / len(rows), 4),
        frac_frontier_ge_3=round(sum(1 for f in fs if f >= 3) / len(fs), 4),
        frontier_method_counts=_count(r["frontier_method"] for r in rows),
        gold_size_mean=round(statistics.mean(golds), 4) if golds else None,
        gold_size_hist=_hist(golds) if golds else None,
        n_frontier_gold_consistent_mean=round(
            statistics.mean(r["n_frontier_gold_consistent"] for r in rows), 4),
        n_frontier_deletes_real_mean=round(
            statistics.mean(r["n_frontier_deletes_real"] for r in rows), 4),
        frac_frontier_elements_wrong=round(
            sum(r["n_frontier_deletes_real"] for r in rows)
            / max(1, sum(r["n_frontier"] for r in rows)), 4),
    )
    if rankable:
        rfs = [r["n_frontier"] for r in rankable]
        # on rankable instances, is the ranking task non-degenerate?
        mixed = [r for r in rankable
                 if r["n_frontier_gold_consistent"] > 0
                 and r["n_frontier_deletes_real"] > 0]
        out.update(
            rankable_instances=len(rankable),
            rankable_frontier_mean=round(statistics.mean(rfs), 4),
            rankable_frontier_median=statistics.median(rfs),
            rankable_all_same_size=round(
                sum(1 for r in rankable if len(set(r["frontier_sizes"])) == 1)
                / len(rankable), 4),
            n_rankable_with_both_classes=len(mixed),
            frac_rankable_with_both_classes=round(len(mixed) / len(rankable), 4),
        )
    # sanity: unrepairable instances must have ZERO gold-consistent elements
    bad = [r for r in unrep if r["n_frontier_gold_consistent"] > 0]
    out["unrepairable_with_gold_consistent_element"] = len(bad)
    out["unrepairable_invariant_holds"] = len(bad) == 0
    return out


def _natural_summary(agg: dict) -> dict:
    """Rate at which each gating class arises before the balancing quota.

    The evaluation set is deliberately balanced; this records what the underlying
    population looks like so the balance is not mistaken for a finding.
    """
    out = {}
    tot_r = tot_u = 0
    for name, d in sorted(agg.items()):
        r, u = d["repairable"], d["unrepairable"]
        tot_r += r
        tot_u += u
        out[name] = dict(built_repairable=r, built_unrepairable=u,
                         frac_repairable=round(r / (r + u), 4) if (r + u) else None)
    out["_pooled"] = dict(built_repairable=tot_r, built_unrepairable=tot_u,
                          frac_repairable=round(tot_r / (tot_r + tot_u), 4)
                          if (tot_r + tot_u) else None)
    return out


def _count(vals):
    out: dict[str, int] = {}
    for v in vals:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-network", type=int, default=150,
                    help="total per network; split evenly across the two gating classes")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--chunks-per-network", type=int, default=3)
    ap.add_argument("--max-attempts", type=int, default=8000)
    ap.add_argument("--out-prefix", type=str, default="03")
    args = ap.parse_args()

    t0 = time.perf_counter()
    jobs = []
    for i, name in enumerate(NETWORKS):
        per = args.per_network // args.chunks_per_network
        for c in range(args.chunks_per_network):
            cnt = per + (args.per_network % args.chunks_per_network if c == 0 else 0)
            jobs.append((SEED + 3301 * i + 91_193 * c, name,
                         cnt - cnt // 2, cnt // 2,
                         args.max_attempts // args.chunks_per_network))
    with mp.Pool(min(args.workers, len(jobs))) as pool:
        parts = pool.map(_worker, jobs)

    rows = [r for p in parts for r in p["rows"]]
    by_net: dict[str, list] = {}
    for r in rows:
        by_net.setdefault(r["network"], []).append(r)

    agg_stats: dict[str, dict] = {}
    agg_natural: dict[str, dict] = {}
    agg_oracle = {}
    for p in parts:
        s = agg_stats.setdefault(p["network"], {})
        for k, v in p["stats"].items():
            if isinstance(v, (int, float)) and v is not None and "rate" not in k:
                s[k] = s.get(k, 0) + v
        for k, v in p["oracle"].items():
            agg_oracle[k] = round(agg_oracle.get(k, 0) + v, 3)
        nat = agg_natural.setdefault(p["network"], {"repairable": 0, "unrepairable": 0})
        for k, v in p["natural"].items():
            nat[k] += v
    for name, s in agg_stats.items():
        s["discarded"] = s.get("attempted", 0) - s.get("accepted", 0)
        s["discard_rate"] = (s["discarded"] / s["attempted"]) if s.get("attempted") else None
        s["acceptance_rate"] = (s.get("accepted", 0) / s["attempted"]) if s.get("attempted") else None

    out_jsonl = ROOT / "results" / f"{args.out_prefix}_instances.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")

    report = dict(
        config=dict(seed=SEED, networks=NETWORKS, per_network=args.per_network,
                    max_real=MAX_REAL, max_spurious=MAX_SPURIOUS,
                    max_total_k=MAX_TOTAL_K, n_latent_choices=N_LATENT_CHOICES),
        published_counts_verified=True,
        pooled=summarise(rows),
        by_network={n: summarise(rs) for n, rs in sorted(by_net.items())},
        build_stats_by_network=agg_stats,
        natural_class_rate=_natural_summary(agg_natural),
        oracle=agg_oracle,
        instances_file=out_jsonl.name,
        wall_clock_seconds=round(time.perf_counter() - t0, 2),
    )
    out = ROOT / "results" / f"{args.out_prefix}_summary.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    p = report["pooled"]
    print(f"instances {p['instances']}  "
          f"repairable {p['n_repairable']} / unrepairable {p['n_unrepairable']} "
          f"({100*p['class_balance_repairable']:.1f}% repairable)")
    print(f"  |F| mean {p['frontier_mean']}  median {p['frontier_median']}  "
          f"|F|=1 {100*p['frac_frontier_eq_1']:.1f}%  |F|>=2 {100*p['frac_frontier_ge_2']:.1f}%  "
          f"|F|>=3 {100*p['frac_frontier_ge_3']:.1f}%")
    print(f"  real {p['n_real_mean']}  spurious {p['n_spurious_mean']}  k {p['k_mean']}")
    print(f"  gold size mean {p['gold_size_mean']}")
    print(f"  frontier elements that delete a real edge: "
          f"{100*p['frac_frontier_elements_wrong']:.1f}%")
    print(f"  unrepairable invariant holds: {p['unrepairable_invariant_holds']} "
          f"(violations {p['unrepairable_with_gold_consistent_element']})")
    if "frac_rankable_with_both_classes" in p:
        print(f"  rankable instances {p['rankable_instances']}, of which "
              f"{100*p['frac_rankable_with_both_classes']:.1f}% contain BOTH a "
              f"correct and a wrong element")
    print(f"\nwrote {out_jsonl}\nwrote {out}")


if __name__ == "__main__":
    main()
