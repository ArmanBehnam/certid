"""Phase 2: frontier structure.

Two jobs.

1. VALIDATION. Run the pruned enumeration against genuine exhaustive (all 2^k
   subsets sent to the oracle) at the largest k that is feasible -- k in {12,13},
   i.e. 4096-8192 subsets per instance -- and require EXACT SET EQUALITY of the
   frontier, not matching cardinality. Small k barely exercises the pruning, so
   agreement there would prove little.

2. GRID. Over cells of (n, p_bi), enumerate the frontier of >=500 non-identifiable
   instances per cell and record, per instance: |bidirected(G)|, |F|, the size of
   every frontier element, whether all elements share a size, and the oracle cost
   split into true calls vs subsets resolved by upward closure.

Instances with k > 15 cannot be done exhaustively and are rejected; the rejection
rate is reported per cell because it truncates every |F| number in that cell.
Those instances are covered separately by randomised greedy, which needs no cap.

Run:
    python src/run_phase2.py --stage validate --instances 300
    python src/run_phase2.py --stage grid --per-cell 500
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

from frontier import (  # noqa: E402
    MAX_EXHAUSTIVE_K,
    FrontierBudgetExceeded,
    frontier_exhaustive,
    frontier_pruned,
    randomised_greedy,
    verify_minimal,
)
from generate import AcceptanceStats, sample_nonidentifiable_instance  # noqa: E402
from oracle import Oracle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 20260815
P_DIR = 0.35

GRID_N = [6, 8, 10, 12]
GRID_P_BI = [0.10, 0.20, 0.30]


# ------------------------------------------------------------------ validation


def _validate_worker(job):
    seed, n_instances, k_lo, k_hi = job
    rng = random.Random(seed)
    rows, mismatches = [], []
    for _ in range(n_instances):
        o = Oracle()
        st = AcceptanceStats()
        # aim at k in [k_lo, k_hi]: pick n and p_bi that make that likely
        n = rng.choice([7, 8, 9])
        p_bi = k_hi / (n * (n - 1) / 2)
        inst = sample_nonidentifiable_instance(
            rng, o, n, P_DIR, p_bi, st,
            max_bidirected=k_hi, min_bidirected=k_lo, max_tries=4000,
        )
        if inst is None:
            continue
        g, x, y = inst.graph, [inst.x], [inst.y]

        o_ex = Oracle()
        ex = frontier_exhaustive(g, x, y, o_ex)
        o_pr = Oracle()
        pr = frontier_pruned(g, x, y, o_pr)

        equal = set(ex.frontier) == set(pr.frontier)
        # independently re-verify minimality of every exhaustive element
        o_vf = Oracle()
        viol = []
        for m in ex.frontier:
            viol += [f"mask {m}: {p}" for p in verify_minimal(g, x, y, o_vf, m)]

        rows.append(dict(
            k=ex.k, n=n,
            n_frontier=len(ex.frontier),
            equal=equal,
            exhaustive_queries=ex.oracle_queries,
            pruned_queries=pr.oracle_queries,
            pruned_closed=pr.subsets_closed,
            minimality_violations=len(viol),
        ))
        if not equal or viol:
            mismatches.append(dict(
                graph=g.to_dict(), x=inst.x, y=inst.y,
                exhaustive=sorted(ex.frontier), pruned=sorted(pr.frontier),
                only_in_exhaustive=sorted(set(ex.frontier) - set(pr.frontier)),
                only_in_pruned=sorted(set(pr.frontier) - set(ex.frontier)),
                minimality_violations=viol[:10],
            ))
    return rows, mismatches


def stage_validate(n_instances: int, workers: int, k_lo: int, k_hi: int) -> dict:
    t0 = time.perf_counter()
    per = max(1, n_instances // workers)
    jobs = [(SEED + 7919 * i, per, k_lo, k_hi) for i in range(workers)]
    with mp.Pool(len(jobs)) as pool:
        out = pool.map(_validate_worker, jobs)
    rows = [r for rs, _ in out for r in rs]
    mismatches = [m for _, ms in out for m in ms]

    ex_q = sum(r["exhaustive_queries"] for r in rows)
    pr_q = sum(r["pruned_queries"] for r in rows)
    pr_c = sum(r["pruned_closed"] for r in rows)
    return dict(
        instances=len(rows),
        k_range=[k_lo, k_hi],
        k_histogram=_hist(r["k"] for r in rows),
        exact_set_equality_holds=all(r["equal"] for r in rows),
        n_frontier_mismatches=sum(1 for r in rows if not r["equal"]),
        n_minimality_violations=sum(r["minimality_violations"] for r in rows),
        mismatches=mismatches[:10],
        exhaustive_oracle_calls=ex_q,
        pruned_oracle_calls=pr_q,
        subsets_resolved_by_closure=pr_c,
        closure_ratio=(pr_c / (pr_c + pr_q)) if (pr_c + pr_q) else None,
        speedup_vs_exhaustive=(ex_q / pr_q) if pr_q else None,
        wall_clock_seconds=round(time.perf_counter() - t0, 2),
    )


# ------------------------------------------------------------------------ grid


def _grid_worker(job):
    seed, n, p_bi, count, do_big_k = job
    rng = random.Random(seed)
    st = AcceptanceStats()
    o_gen = Oracle()
    rows = []
    big_k = []          # instances rejected for k > 15, handled by randomised greedy
    for _ in range(count):
        inst = sample_nonidentifiable_instance(
            rng, o_gen, n, P_DIR, p_bi, st, max_bidirected=MAX_EXHAUSTIVE_K,
            max_tries=20_000,
        )
        if inst is None:
            continue
        o = Oracle()
        res = frontier_pruned(inst.graph, [inst.x], [inst.y], o)
        rows.append(dict(
            n=n, p_bi=p_bi,
            k=res.k,
            n_frontier=len(res.frontier),
            sizes=res.sizes,
            all_same_size=len(set(res.sizes)) <= 1,
            min_size=min(res.sizes) if res.sizes else None,
            max_size=max(res.sizes) if res.sizes else None,
            oracle_queries=res.oracle_queries,
            subsets_closed=res.subsets_closed,
            subsets_total=res.subsets_total,
        ))

    # Separately: instances the k cap excluded, via randomised greedy (no cap).
    # Only attempted where k > MAX_EXHAUSTIVE_K is actually reachable -- for n=6
    # the maximum possible k is 15, so there is nothing to sample.
    st_big = AcceptanceStats()
    max_possible_k = n * (n - 1) // 2
    big_k_status = "ok"
    if not do_big_k:
        big_k_status = "skipped (handled by another chunk of this cell)"
    elif max_possible_k <= MAX_EXHAUSTIVE_K:
        big_k_status = f"impossible: max k = {max_possible_k} <= {MAX_EXHAUSTIVE_K}"
    else:
        o_big = Oracle()
        target = min(40, max(5, count // 10))
        consecutive_failures = 0
        for _ in range(target):
            if consecutive_failures >= 3:
                big_k_status = "abandoned: 3 consecutive sampling failures"
                break
            inst = sample_nonidentifiable_instance(
                rng, o_big, n, P_DIR, p_bi, st_big,
                min_bidirected=MAX_EXHAUSTIVE_K + 1, max_tries=400,
            )
            if inst is None:
                consecutive_failures += 1
                continue
            consecutive_failures = 0
            o = Oracle()
            found, q = randomised_greedy(inst.graph, [inst.x], [inst.y], o, 40, rng)
            big_k.append(dict(
                k=len(inst.graph.bidirected),
                n_distinct_minimal_found=len(found),
                sizes=sorted(bin(m).count("1") for m in found),
                oracle_queries=q,
            ))

    return dict(
        n=n, p_bi=p_bi, rows=rows, acceptance=st.as_dict(),
        big_k=big_k, big_k_acceptance=st_big.as_dict(), big_k_status=big_k_status,
    )


def _hist(vals):
    out = {}
    for v in vals:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def _summarise_cell(cell: dict) -> dict:
    rows = cell["rows"]
    if not rows:
        return dict(n=cell["n"], p_bi=cell["p_bi"], instances=0)
    fs = [r["n_frontier"] for r in rows]
    all_sizes = [s for r in rows for s in r["sizes"]]
    return dict(
        n=cell["n"], p_bi=cell["p_bi"], instances=len(rows),
        k_mean=round(statistics.mean(r["k"] for r in rows), 2),
        frontier_median=statistics.median(fs),
        frontier_mean=round(statistics.mean(fs), 3),
        frontier_min=min(fs), frontier_max=max(fs),
        frontier_hist=_hist(fs),
        n_frontier_eq_1=sum(1 for f in fs if f == 1),
        frac_frontier_eq_1=round(sum(1 for f in fs if f == 1) / len(fs), 4),
        n_all_same_size=sum(1 for r in rows if r["all_same_size"]),
        frac_all_same_size=round(sum(1 for r in rows if r["all_same_size"]) / len(rows), 4),
        element_size_hist=_hist(all_sizes),
        element_size_mean=round(statistics.mean(all_sizes), 3),
        oracle_calls_mean=round(statistics.mean(r["oracle_queries"] for r in rows), 1),
        subsets_closed_mean=round(statistics.mean(r["subsets_closed"] for r in rows), 1),
        closure_ratio=round(
            sum(r["subsets_closed"] for r in rows)
            / max(1, sum(r["subsets_closed"] + r["oracle_queries"] for r in rows)), 4),
        acceptance=cell["acceptance"],
        big_k_status=cell["big_k_status"],
        big_k_instances=len(cell["big_k"]),
        big_k_distinct_minimal_median=(
            statistics.median(b["n_distinct_minimal_found"] for b in cell["big_k"])
            if cell["big_k"] else None),
        big_k_mean=(round(statistics.mean(b["k"] for b in cell["big_k"]), 1)
                    if cell["big_k"] else None),
    )


def stage_grid(per_cell: int, workers: int, chunks_per_cell: int = 4) -> dict:
    t0 = time.perf_counter()
    # Chunk each cell across several jobs. One worker per cell would leave the
    # slow cells (large n, large p_bi, so k near the cap) serialised while the
    # cheap cells finish immediately.
    jobs = []
    for i, n in enumerate(GRID_N):
        for j, p_bi in enumerate(GRID_P_BI):
            base = per_cell // chunks_per_cell
            for c in range(chunks_per_cell):
                cnt = base + (per_cell % chunks_per_cell if c == 0 else 0)
                jobs.append(
                    (SEED + 1000 * i + 17 * j + 999_983 * c, n, p_bi, cnt, c == 0)
                )
    with mp.Pool(min(workers, len(jobs))) as pool:
        parts = pool.map(_grid_worker, jobs)

    # merge chunks back into cells
    merged: dict[tuple, dict] = {}
    for p in parts:
        key = (p["n"], p["p_bi"])
        if key not in merged:
            merged[key] = dict(n=p["n"], p_bi=p["p_bi"], rows=[], big_k=[],
                               acceptance=None, big_k_status=p["big_k_status"],
                               _accs=[])
        merged[key]["rows"] += p["rows"]
        merged[key]["big_k"] += p["big_k"]
        merged[key]["_accs"].append(p["acceptance"])
        if p["big_k_status"] != "skipped (handled by another chunk of this cell)":
            merged[key]["big_k_status"] = p["big_k_status"]
    for cell in merged.values():
        accs = cell.pop("_accs")
        agg = {}
        for a in accs:
            for kk, vv in a.items():
                if isinstance(vv, (int, float)) and vv is not None and "rate" not in kk:
                    agg[kk] = agg.get(kk, 0) + vv
        tot_valid = (agg.get("rejected_too_many_bidirected", 0)
                     + agg.get("accepted", 0) + agg.get("rejected_identifiable", 0))
        agg["acceptance_rate"] = (agg.get("accepted", 0) / agg["drawn"]) if agg.get("drawn") else None
        agg["truncation_rate_given_valid"] = (
            agg.get("rejected_too_many_bidirected", 0) / tot_valid if tot_valid else None)
        cell["acceptance"] = agg
    cells = list(merged.values())

    all_rows = [r for c in cells for r in c["rows"]]
    fs = [r["n_frontier"] for r in all_rows]
    all_sizes = [s for r in all_rows for s in r["sizes"]]
    pooled = dict(
        instances=len(all_rows),
        frontier_median=statistics.median(fs) if fs else None,
        frontier_mean=round(statistics.mean(fs), 3) if fs else None,
        frontier_hist=_hist(fs),
        n_frontier_eq_1=sum(1 for f in fs if f == 1),
        frac_frontier_eq_1=round(sum(1 for f in fs if f == 1) / len(fs), 4) if fs else None,
        frac_all_same_size=round(
            sum(1 for r in all_rows if r["all_same_size"]) / len(all_rows), 4)
        if all_rows else None,
        element_size_hist=_hist(all_sizes),
        element_size_mean=round(statistics.mean(all_sizes), 3) if all_sizes else None,
        total_oracle_calls=sum(r["oracle_queries"] for r in all_rows),
        total_subsets_closed=sum(r["subsets_closed"] for r in all_rows),
    )
    pooled["closure_ratio"] = round(
        pooled["total_subsets_closed"]
        / max(1, pooled["total_subsets_closed"] + pooled["total_oracle_calls"]), 4)

    return dict(
        config=dict(seed=SEED, p_dir=P_DIR, grid_n=GRID_N, grid_p_bi=GRID_P_BI,
                    per_cell=per_cell, max_exhaustive_k=MAX_EXHAUSTIVE_K),
        cells=[_summarise_cell(c) for c in cells],
        pooled=pooled,
        per_instance=all_rows,
        wall_clock_seconds=round(time.perf_counter() - t0, 2),
    )


# ------------------------------------------------------------- greedy recall


RESTART_LEVELS = [1, 5, 10, 20, 40, 80]


def _greedy_recall_worker(job):
    seed, count, k_lo, k_hi = job
    rng = random.Random(seed)
    rows = []
    budget_skips = 0
    for _ in range(count):
        o_gen = Oracle()
        st = AcceptanceStats()
        if k_hi <= MAX_EXHAUSTIVE_K:
            n = rng.choice([8, 10, 12])
            p_bi = rng.choice([0.15, 0.20, 0.25])
        else:
            # aim the draw at the requested k band
            n = rng.choice([11, 12, 13])
            p_bi = min(0.45, (k_lo + k_hi) / 2 / (n * (n - 1) / 2))
        inst = sample_nonidentifiable_instance(
            rng, o_gen, n, P_DIR, p_bi, st,
            max_bidirected=k_hi, min_bidirected=k_lo, max_tries=8000,
        )
        if inst is None:
            continue
        g, x, y = inst.graph, [inst.x], [inst.y]
        # Ground truth: the pruned enumeration, which was shown set-equal to
        # genuine exhaustive on 294 instances at k=12,13 (0 mismatches). Its
        # correctness argument does not depend on k, so it is usable above 15
        # where full exhaustive would cost 2^k oracle calls.
        try:
            truth = set(frontier_pruned(g, x, y, Oracle(), max_k=None,
                                        query_budget=400_000).frontier)
        except FrontierBudgetExceeded:
            budget_skips += 1
            continue
        if not truth:
            continue
        row = dict(n=n, p_bi=p_bi, k=len(g.bidirected), true_frontier=len(truth))
        # one rng stream, reused across levels by taking prefixes: level R uses
        # the first R restarts, so levels are nested and comparable
        o = Oracle()
        rg = random.Random(seed * 31 + len(rows))
        found: set[int] = set()
        done = 0
        for level in RESTART_LEVELS:
            extra, _q = randomised_greedy(g, x, y, o, level - done, rg)
            found |= extra
            done = level
            row[f"recall_{level}"] = len(found & truth) / len(truth)
            row[f"found_{level}"] = len(found)
            row[f"outside_truth_{level}"] = len(found - truth)
        row["oracle_queries"] = o.queries
        rows.append(row)
    return dict(rows=rows, budget_skips=budget_skips)


def stage_greedy_recall(n_instances: int, workers: int,
                        k_lo: int = 1, k_hi: int = MAX_EXHAUSTIVE_K) -> dict:
    t0 = time.perf_counter()
    per = max(1, n_instances // workers)
    jobs = [(SEED + 4271 * i, per, k_lo, k_hi) for i in range(workers)]
    with mp.Pool(len(jobs)) as pool:
        out = pool.map(_greedy_recall_worker, jobs)
    rows = [r for part in out for r in part["rows"]]
    budget_skips = sum(part["budget_skips"] for part in out)
    if not rows:
        return dict(instances=0)
    levels = {}
    for lv in RESTART_LEVELS:
        rec = [r[f"recall_{lv}"] for r in rows]
        levels[str(lv)] = dict(
            mean_recall=round(statistics.mean(rec), 4),
            median_recall=round(statistics.median(rec), 4),
            frac_complete=round(sum(1 for v in rec if v >= 1.0) / len(rec), 4),
            mean_found=round(statistics.mean(r[f"found_{lv}"] for r in rows), 3),
            total_outside_truth=sum(r[f"outside_truth_{lv}"] for r in rows),
        )
    return dict(
        instances=len(rows),
        instances_skipped_over_budget=budget_skips,
        k_band=[k_lo, k_hi],
        k_hist=_hist(r["k"] for r in rows),
        restart_levels=RESTART_LEVELS,
        by_level=levels,
        true_frontier_mean=round(statistics.mean(r["true_frontier"] for r in rows), 3),
        k_mean=round(statistics.mean(r["k"] for r in rows), 2),
        note=("total_outside_truth must be 0 at every level: greedy output is minimal "
              "by Lemma 4, so it can only ever land inside F."),
        wall_clock_seconds=round(time.perf_counter() - t0, 2),
        per_instance=rows,
    )


# ------------------------------------------------------- uncapped dense sweep


DENSE_CELLS = [(10, 0.20), (10, 0.30), (12, 0.20), (12, 0.30)]
DENSE_RESTARTS = 80


def _dense_worker(job):
    seed, n, p_bi, count = job
    rng = random.Random(seed)
    st = AcceptanceStats()
    o_gen = Oracle()
    rows = []
    for _ in range(count):
        # NO max_bidirected: this is the whole point of the sweep
        inst = sample_nonidentifiable_instance(
            rng, o_gen, n, P_DIR, p_bi, st, max_tries=20_000
        )
        if inst is None:
            continue
        o = Oracle()
        found, q = randomised_greedy(
            inst.graph, [inst.x], [inst.y], o, DENSE_RESTARTS, rng
        )
        sizes = sorted(bin(m).count("1") for m in found)
        rows.append(dict(
            n=n, p_bi=p_bi, k=len(inst.graph.bidirected),
            n_frontier_greedy=len(found), sizes=sizes,
            all_same_size=len(set(sizes)) <= 1,
            oracle_queries=q,
        ))
    return dict(n=n, p_bi=p_bi, rows=rows, acceptance=st.as_dict())


def stage_dense_uncapped(per_cell: int, workers: int, chunks: int = 6) -> dict:
    t0 = time.perf_counter()
    jobs = []
    for i, (n, p_bi) in enumerate(DENSE_CELLS):
        base = per_cell // chunks
        for c in range(chunks):
            cnt = base + (per_cell % chunks if c == 0 else 0)
            jobs.append((SEED + 1000 * i + 777_767 * c, n, p_bi, cnt))
    with mp.Pool(min(workers, len(jobs))) as pool:
        parts = pool.map(_dense_worker, jobs)

    merged: dict[tuple, list] = {}
    for p in parts:
        merged.setdefault((p["n"], p["p_bi"]), []).extend(p["rows"])

    cells = []
    for (n, p_bi), rows in sorted(merged.items()):
        if not rows:
            continue
        fs = [r["n_frontier_greedy"] for r in rows]
        cells.append(dict(
            n=n, p_bi=p_bi, instances=len(rows),
            k_mean=round(statistics.mean(r["k"] for r in rows), 2),
            k_max=max(r["k"] for r in rows),
            frac_k_above_15=round(sum(1 for r in rows if r["k"] > 15) / len(rows), 4),
            frontier_median=statistics.median(fs),
            frontier_mean=round(statistics.mean(fs), 3),
            frontier_hist=_hist(fs),
            frac_frontier_eq_1=round(sum(1 for f in fs if f == 1) / len(fs), 4),
            frac_frontier_ge_3=round(sum(1 for f in fs if f >= 3) / len(fs), 4),
            element_size_mean=round(
                statistics.mean(s for r in rows for s in r["sizes"]), 3),
        ))
    return dict(
        method=(f"randomised greedy, {DENSE_RESTARTS} restarts, NO k cap. "
                "|F| is a LOWER BOUND (greedy estimate), not exhaustive."),
        measured_recall_reference="results/02_greedy_recall.json",
        recall_at_80_restarts=dict(
            mean_recall=0.9992, frac_complete=0.993, found_outside_F=0,
            note="measured on 280 instances with k<=15 where exhaustive ground "
                 "truth exists; mean true |F| 2.268, mean k 9.71",
        ),
        warning="DO NOT merge these cells into the exhaustive table in 02_frontier_stats.json",
        config=dict(seed=SEED, p_dir=P_DIR, cells=DENSE_CELLS,
                    restarts=DENSE_RESTARTS, per_cell=per_cell),
        cells=cells,
        per_instance=[r for rows in merged.values() for r in rows],
        wall_clock_seconds=round(time.perf_counter() - t0, 2),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        choices=["validate", "grid", "greedy-recall", "dense-uncapped"],
        required=True,
    )
    ap.add_argument("--instances", type=int, default=300)
    ap.add_argument("--per-cell", type=int, default=500)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--chunks-per-cell", type=int, default=4)
    ap.add_argument("--k-lo", type=int, default=12)
    ap.add_argument("--k-hi", type=int, default=13)
    args = ap.parse_args()

    if args.stage == "validate":
        rep = stage_validate(args.instances, args.workers, args.k_lo, args.k_hi)
        out = ROOT / "results" / "02_frontier_validation.json"
    elif args.stage == "greedy-recall":
        rep = stage_greedy_recall(args.instances, args.workers,
                                  args.k_lo, args.k_hi)
        out = ROOT / "results" / (
            "02_greedy_recall.json" if args.k_hi <= MAX_EXHAUSTIVE_K
            else f"02_greedy_recall_k{args.k_lo}_{args.k_hi}.json")
    elif args.stage == "dense-uncapped":
        rep = stage_dense_uncapped(args.per_cell, args.workers)
        out = ROOT / "results" / "02_dense_uncapped.json"
    else:
        rep = stage_grid(args.per_cell, args.workers, args.chunks_per_cell)
        out = ROOT / "results" / "02_frontier_stats.json"
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    printable = {k: v for k, v in rep.items() if k not in ("per_instance", "mismatches")}
    print(json.dumps(printable, indent=2)[:6000])
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
