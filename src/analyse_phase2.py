"""Derived Phase 2 statistics, computed from the per-instance rows.

Two of the headline questions need conditioning that the raw cell summaries do
not do:

  * "all frontier elements share a size" is trivially true when |F| = 1, which
    inflates it. The decision-relevant version conditions on |F| >= 2 -- those are
    the instances where a ranking actually has to happen.
  * "the cardinality baseline cannot separate the elements" is exactly
    |F| >= 2 AND all elements the same size. Reported separately, and split out
    for the all-singletons case (every frontier element is one bidirected edge),
    which is the shape the Gate 1 greedy histogram predicted.

Reads results/02_frontier_stats.json, writes results/02_frontier_derived.json.
Recomputes nothing from the oracle.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _hist(vals):
    out: dict[str, int] = {}
    for v in vals:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def _block(rows: list[dict]) -> dict:
    if not rows:
        return dict(instances=0)
    fs = [r["n_frontier"] for r in rows]
    rankable = [r for r in rows if r["n_frontier"] >= 2]
    sizes_all = [s for r in rows for s in r["sizes"]]

    blind = [r for r in rankable if len(set(r["sizes"])) == 1]
    blind_singletons = [r for r in blind if r["sizes"][0] == 1]

    out = dict(
        instances=len(rows),
        frontier_median=statistics.median(fs),
        frontier_mean=round(statistics.mean(fs), 4),
        frontier_hist=_hist(fs),
        n_frontier_eq_1=sum(1 for f in fs if f == 1),
        frac_frontier_eq_1=round(sum(1 for f in fs if f == 1) / len(fs), 4),
        n_frontier_ge_2=len(rankable),
        frac_frontier_ge_2=round(len(rankable) / len(rows), 4),
        n_frontier_ge_3=sum(1 for f in fs if f >= 3),
        frac_frontier_ge_3=round(sum(1 for f in fs if f >= 3) / len(fs), 4),
        element_size_hist=_hist(sizes_all),
        element_size_mean=round(statistics.mean(sizes_all), 4),
        k_mean=round(statistics.mean(r["k"] for r in rows), 3),
    )
    if rankable:
        rfs = [r["n_frontier"] for r in rankable]
        out.update(
            rankable_frontier_median=statistics.median(rfs),
            rankable_frontier_mean=round(statistics.mean(rfs), 4),
            # among instances that actually need ranking:
            n_all_same_size_given_ge_2=len(blind),
            frac_all_same_size_given_ge_2=round(len(blind) / len(rankable), 4),
            n_all_singletons_given_ge_2=len(blind_singletons),
            frac_all_singletons_given_ge_2=round(
                len(blind_singletons) / len(rankable), 4),
            distinct_sizes_hist_given_ge_2=_hist(
                len(set(r["sizes"])) for r in rankable),
        )
    else:
        out.update(n_all_same_size_given_ge_2=0, frac_all_same_size_given_ge_2=None)
    return out


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "02_frontier_stats.json"
    if not src.exists():
        sys.exit(f"missing {src}")
    d = json.loads(src.read_text(encoding="utf-8"))
    rows = d["per_instance"]

    by_cell: dict[tuple, list] = {}
    for r in rows:
        by_cell.setdefault((r["n"], r["p_bi"]), []).append(r)

    cells = []
    for (n, p), rs in sorted(by_cell.items()):
        blk = _block(rs)
        blk["n"], blk["p_bi"] = n, p
        cells.append(blk)

    report = dict(
        source=str(src.name),
        config=d["config"],
        pooled=_block(rows),
        cells=cells,
        oracle_cost=dict(
            true_oracle_calls=sum(r["oracle_queries"] for r in rows),
            subsets_resolved_by_closure=sum(r["subsets_closed"] for r in rows),
            subsets_total_if_exhaustive=sum(
                r.get("subsets_total", 1 << r["k"]) for r in rows),
        ),
    )
    oc = report["oracle_cost"]
    denom = oc["true_oracle_calls"] + oc["subsets_resolved_by_closure"]
    oc["closure_ratio"] = round(oc["subsets_resolved_by_closure"] / denom, 4) if denom else None
    oc["speedup_vs_exhaustive"] = (
        round(oc["subsets_total_if_exhaustive"] / oc["true_oracle_calls"], 3)
        if oc["true_oracle_calls"] else None)

    out = ROOT / "results" / "02_frontier_derived.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    p = report["pooled"]
    print(f"pooled N = {p['instances']:,}")
    print(f"  |F| median {p['frontier_median']:g}  mean {p['frontier_mean']}")
    print(f"  |F| = 1   : {p['n_frontier_eq_1']:,}  ({100*p['frac_frontier_eq_1']:.1f}%)")
    print(f"  |F| >= 2  : {p['n_frontier_ge_2']:,}  ({100*p['frac_frontier_ge_2']:.1f}%)")
    print(f"  |F| >= 3  : {p['n_frontier_ge_3']:,}  ({100*p['frac_frontier_ge_3']:.1f}%)")
    print(f"  among |F| >= 2: median |F| = {p.get('rankable_frontier_median')}, "
          f"mean {p.get('rankable_frontier_mean')}")
    print(f"  among |F| >= 2: all elements same size  "
          f"{100*(p.get('frac_all_same_size_given_ge_2') or 0):.1f}%")
    print(f"  among |F| >= 2: all elements SINGLETONS  "
          f"{100*(p.get('frac_all_singletons_given_ge_2') or 0):.1f}%")
    print(f"  element size mean {p['element_size_mean']}  hist {p['element_size_hist']}")
    print(f"  closure ratio {oc['closure_ratio']}  speedup vs exhaustive "
          f"{oc['speedup_vs_exhaustive']}x")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
