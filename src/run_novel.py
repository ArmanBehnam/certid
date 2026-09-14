"""Build instances in the hand-authored novel domains.

Identical construction to Phase 3 -- same latent projection, same An(Y) restriction,
same spurious injection, same certified gating label -- but over DAGs authored in
`novel_domains.py` rather than the five published networks.

Results from these are reported SEPARATELY and never pooled with the published set.

Run:  python src/run_novel.py --per-domain 20 --workers 6
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from novel_domains import DOMAINS, load_domain  # noqa: E402
from oracle import Oracle  # noqa: E402
from run_phase3 import (  # noqa: E402
    MAX_REAL,
    MAX_SPURIOUS,
    MAX_TOTAL_K,
    N_LATENT_CHOICES,
    summarise,
)
from semisynthetic import BuildStats, build_instance  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 20260815


def _worker(job):
    seed, name, target_rep, target_unrep, max_attempts = job
    rng = random.Random(seed)
    verts, edges = load_domain(name)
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
    return dict(domain=name, rows=rows, stats=st.as_dict(), oracle=o.stats(),
                attempts=attempts, natural=natural)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-domain", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-attempts", type=int, default=20000)
    args = ap.parse_args()

    t0 = time.perf_counter()
    names = sorted(DOMAINS)
    jobs = [
        (SEED + 5077 * i, name,
         args.per_domain - args.per_domain // 2, args.per_domain // 2,
         args.max_attempts)
        for i, name in enumerate(names)
    ]
    with mp.Pool(min(args.workers, len(jobs))) as pool:
        parts = pool.map(_worker, jobs)

    rows = [r for p in parts for r in p["rows"]]
    by_dom = {}
    for r in rows:
        by_dom.setdefault(r["network"], []).append(r)

    natural = {p["domain"]: p["natural"] for p in parts}
    tot_r = sum(v["repairable"] for v in natural.values())
    tot_u = sum(v["unrepairable"] for v in natural.values())

    out_jsonl = ROOT / "results" / "05_novel_instances.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")

    report = dict(
        config=dict(seed=SEED, domains=names, per_domain=args.per_domain,
                    max_real=MAX_REAL, max_spurious=MAX_SPURIOUS,
                    max_total_k=MAX_TOTAL_K, n_latent_choices=N_LATENT_CHOICES),
        note=("Hand-authored domains, not drawn from the five published networks. "
              "Reported separately; never pooled with the published-network results."),
        pooled=summarise(rows),
        by_domain={d: summarise(rs) for d, rs in sorted(by_dom.items())},
        natural_class_rate=dict(
            per_domain=natural,
            pooled=dict(built_repairable=tot_r, built_unrepairable=tot_u,
                        frac_repairable=round(tot_r / (tot_r + tot_u), 4)
                        if (tot_r + tot_u) else None),
        ),
        build_stats={p["domain"]: p["stats"] for p in parts},
        instances_file=out_jsonl.name,
        wall_clock_seconds=round(time.perf_counter() - t0, 2),
    )
    out = ROOT / "results" / "05_novel_summary.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    p = report["pooled"]
    print(f"instances {p['instances']}  repairable {p['n_repairable']} / "
          f"unrepairable {p['n_unrepairable']}")
    print(f"  |F| mean {p['frontier_mean']} median {p['frontier_median']}  "
          f"|F|>=2 {100*p['frac_frontier_ge_2']:.1f}%")
    print(f"  real {p['n_real_mean']} spurious {p['n_spurious_mean']} k {p['k_mean']}")
    print(f"  elements deleting a real edge: {100*p['frac_frontier_elements_wrong']:.1f}%")
    print(f"  unrepairable invariant holds: {p['unrepairable_invariant_holds']}")
    for d, s in report["by_domain"].items():
        print(f"    {d:22s} N={s['instances']:3d} rep={s['n_repairable']:3d} "
              f"unrep={s['n_unrepairable']:3d} mean|F|={s['frontier_mean']}")
    print(f"\nwrote {out_jsonl}\nwrote {out}")


if __name__ == "__main__":
    main()
