"""Positive control for the estimand grader: ID's own estimands.

--stage control  grades y0's estimand (identify_outcomes) for every identifiable
                 instance of the fresh scale grid and the hard grid with
                 check_y0_estimand_ext, exactly as model estimands are graded.
                 Where y0's estimand fails or y0 raises, ananke's one-line ID
                 functional is evaluated instead, by applying its fixing orders
                 to the observational joint on G[An(Y)].
                 Writes results/rebuttal/control_id_estimands.json.
--stage fallback reruns only the ananke step on an existing control file.
--stage case     one instance in detail: graph, query, ID's estimand and the
                 stored estimands of the named models, each graded per seed and
                 per do-value, plus the first model on extra seeds. Writes
                 results/rebuttal/case_<id>.json.

Run:
    python src/control_id_estimands.py --stage control
    python src/control_id_estimands.py --stage case --id sf-0531
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from functools import partial  # noqa: E402

import numpy as np  # noqa: E402

from estimand_ext import (  # noqa: E402
    as_list,
    check_estimand_ext,
    check_values,
    check_y0_estimand_ext,
    y0_vars,
)
from graphs import ADMG  # noqa: E402
from oracle import _y0_estimand  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "rebuttal"
POOLS = {"scale_fresh": OUT / "scale_fresh_instances.jsonl", "hard": OUT / "hard_instances.jsonl"}
CASE_MODELS = {"gpt-5.5-2026-04-23": "gpt-5.5-2026-04-23__scale_fresh__default__t65536",
               "gemini-3.1-pro-preview": "gemini-3.1-pro-preview__scale_fresh__default__t65536"}
EXTRA_SEEDS = [105, 106, 107, 108]


def jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def iid(r: dict) -> str:
    return str(r.get("instance_id", r.get("instance_index")))


def marginalize_joints(expr):
    """Replace Sum[S](P(V)) by P(V - S) wherever P(V) is an unconditional joint.

    y0 writes ID's estimand over the joint of every vertex and sums the
    non-ancestors out. The rewrite is the definition of a marginal, so the
    estimand is unchanged, but it no longer mentions variables outside An(Y)
    and can be graded on G[An(Y)] like a model's estimand.
    """
    from y0.dsl import Fraction, One, P, Probability, Product, Sum, Variable

    if isinstance(expr, Sum):
        inner = marginalize_joints(expr.expression)
        names = {v.name for v in expr.ranges}
        if isinstance(inner, Probability) and not inner.distribution.parents:
            kids = {v.name for v in inner.distribution.children}
            if names <= kids:
                keep = sorted(kids - names)
                return P(*[Variable(n) for n in keep]) if keep else One()
        return Sum(expression=inner, ranges=expr.ranges)
    if isinstance(expr, Product):
        return Product(expressions=tuple(marginalize_joints(e) for e in expr.expressions))
    if isinstance(expr, Fraction):
        return Fraction(numerator=marginalize_joints(expr.numerator),
                        denominator=marginalize_joints(expr.denominator))
    return expr


def ananke_plan(g: ADMG, xs: list[str], ys: list[str]) -> dict:
    """ananke's one-line ID on G[An(Y)]: Y*, its districts and their fixing orders."""
    from ananke.identification import OneLineID

    from graphs import to_ananke

    sub = g.induced_subgraph(g.ancestors(ys))
    o = OneLineID(graph=to_ananke(sub), treatments=list(xs), outcomes=list(ys))
    if not o.id():
        raise ValueError("ananke says not identifiable")
    return dict(ystar=sorted(o.ystar), orders={tuple(sorted(d)): list(order)
                                               for d, order in o.fixing_orders.items()},
                directed=[list(e) for e in sub.directed],
                bidirected=[list(e) for e in sub.bidirected])


def _fix_all(joint: np.ndarray, order: list[str], plan: dict, district: tuple) -> np.ndarray:
    """phi_{V minus D}(p(V); G) by fixing the vertices in ananke's order."""
    idx = {v: i for i, v in enumerate(order)}
    random = set(order)
    directed = {tuple(e) for e in plan["directed"]}
    bidirected = {frozenset(e) for e in plan["bidirected"]}
    q = joint.copy()
    for v in plan["orders"][district]:
        dist, frontier = {v}, [v]
        while frontier:
            u = frontier.pop()
            for e in bidirected:
                if u in e:
                    w = next(iter(e - {u}))
                    if w in random and w not in dist:
                        dist.add(w)
                        frontier.append(w)
        parents = {a for a, b in directed if b in dist}
        mb_random = (dist | (parents & random)) - {v}
        drop = tuple(idx[w] for w in random - mb_random - {v})
        num = q.sum(axis=drop, keepdims=True) if drop else q
        den = num.sum(axis=idx[v], keepdims=True)
        q = q / np.broadcast_to(num / den, q.shape)
        random.discard(v)
        directed = {(a, b) for a, b in directed if b != v}
        bidirected = {e for e in bidirected if v not in e}
    return q


def evaluate_ananke(plan: dict, joint: np.ndarray, order: list[str]) -> np.ndarray:
    idx = {v: i for i, v in enumerate(order)}
    val = np.ones_like(joint)
    for district in plan["orders"]:
        val = val * _fix_all(joint, order, plan, district)
    over = tuple(idx[v] for v in set(plan["ystar"]) - set(plan["ys"]))
    if over:
        val = np.broadcast_to(val.sum(axis=over, keepdims=True), joint.shape).copy()
    return val


def grade_ananke(row: dict) -> dict:
    g = ADMG.from_dict(row["graph"])
    xs, ys = as_list(row["x"]), as_list(row["y"])
    plan = dict(ananke_plan(g, xs, ys), ys=ys)
    res = check_values(row, set(g.ancestors(ys)), partial(evaluate_ananke, plan))
    res.pop("comparisons", None)
    return dict(id=iid(row), ystar=plan["ystar"],
                fixing_orders={",".join(d): o for d, o in plan["orders"].items()}, check=res)


def grade_id(row: dict) -> dict:
    g = ADMG.from_dict(row["graph"])
    try:
        expr = _y0_estimand(g, as_list(row["x"]), as_list(row["y"]))
    except Exception as e:  # noqa: BLE001
        return dict(id=iid(row), y0_error=f"{type(e).__name__}: {e}")
    if expr is None:
        return dict(id=iid(row), y0_error="y0 returned no estimand")
    anc = set(g.ancestors(as_list(row["y"])))
    simple = marginalize_joints(expr)
    res = check_y0_estimand_ext(row, simple)
    res.pop("comparisons", None)
    return dict(id=iid(row), estimand=str(simple),
                vars_outside_anc_as_returned=len(y0_vars(expr) - anc),
                vars_outside_anc_after_rewrite=len(y0_vars(simple) - anc), check=res)


def stage_control(args) -> dict:
    t0 = time.perf_counter()
    rep = {}
    for pool, path in POOLS.items():
        rows = [r for r in jsonl(path) if r["identifiable"]]
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(grade_id, rows, chunksize=1))
        checked = [r for r in results if (r.get("check") or {}).get("checked")]
        failed = [r for r in checked if not r["check"]["correct"]]
        rep[pool] = dict(
            identifiable=len(rows),
            y0_errors=[r for r in results if "y0_error" in r],
            checked=len(checked),
            correct=len(checked) - len(failed),
            failures=[dict(id=r["id"], max_abs_diff=r["check"]["max_abs_diff"],
                           max_nonoutcome_spread=r["check"]["max_nonoutcome_spread"],
                           estimand=r["estimand"]) for r in failed],
            skipped=collections.Counter(
                r["check"]["reason"] for r in results
                if r.get("check") and not r["check"]["checked"]).most_common(),
            scope=dict(collections.Counter(r["check"]["scope"] for r in results if r.get("check"))),
            outside_anc_as_returned=sum(1 for r in results if r.get("vars_outside_anc_as_returned")),
            outside_anc_after_rewrite=sum(1 for r in results if r.get("vars_outside_anc_after_rewrite")),
            per_instance=results,
        )
    rep["seconds"] = round(time.perf_counter() - t0, 1)
    add_fallback(rep, args.workers)
    (OUT / "control_id_estimands.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return brief(rep)


def add_fallback(rep: dict, workers: int) -> None:
    """Grade ananke's estimand wherever y0's failed the check or y0 raised."""
    for pool, path in POOLS.items():
        need = {f["id"] for f in rep[pool]["failures"]} | {e["id"] for e in rep[pool]["y0_errors"]}
        rows = [r for r in jsonl(path) if iid(r) in need]
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(grade_ananke, rows, chunksize=1)) if rows else []
        checked = [r for r in results if r["check"].get("checked")]
        bad = [r for r in checked if not r["check"]["correct"]]
        rep[pool]["ananke_fallback"] = dict(
            graded=len(results), checked=len(checked), correct=len(checked) - len(bad),
            failures=[dict(id=r["id"], max_abs_diff=r["check"]["max_abs_diff"]) for r in bad],
            per_instance=results)
        y0_ok = rep[pool]["correct"]
        rep[pool]["id_estimand_correct"] = dict(
            correct=y0_ok + len(checked) - len(bad), checked=rep[pool]["checked"],
            y0_correct=y0_ok, ananke_correct_where_y0_failed=len(checked) - len(bad))


def brief(rep: dict) -> dict:
    out = {}
    for p in POOLS:
        out[p] = {k: v for k, v in rep[p].items() if k not in ("per_instance", "ananke_fallback")}
        fb = rep[p].get("ananke_fallback")
        if fb:
            out[p]["ananke_fallback"] = {k: v for k, v in fb.items() if k != "per_instance"}
    out["seconds"] = rep.get("seconds")
    return out


def stage_fallback(args) -> dict:
    path = OUT / "control_id_estimands.json"
    rep = json.loads(path.read_text(encoding="utf-8"))
    add_fallback(rep, args.workers)
    path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return brief(rep)


def stage_case(args) -> dict:
    row = next(r for r in jsonl(POOLS["scale_fresh"]) if iid(r) == args.id)
    g = ADMG.from_dict(row["graph"])
    expr = marginalize_joints(_y0_estimand(g, as_list(row["x"]), as_list(row["y"])))
    anc = g.ancestors(as_list(row["y"]))
    sub = g.induced_subgraph(anc)
    case = dict(
        id=args.id, identifiable=row["identifiable"], x=row["x"], y=row["y"],
        graph=row["graph"], ancestral_subgraph=sub.to_dict(),
        query=f"P({row['y']} | do({row['x']}))",
        estimands={"ID (y0)": dict(estimand=str(expr), check=check_y0_estimand_ext(row, expr))},
    )
    first = None
    for model, slug in CASE_MODELS.items():
        r = next(x for x in jsonl(OUT / f"{slug}.jsonl") if iid(x) == args.id)
        node = r["estimand_node"]
        case["estimands"][model] = dict(estimand=node, response_tail=r["response"][-1500:],
                                        check=check_estimand_ext(row, node))
        first = first or (model, node)
    case["extra_seeds"] = dict(model=first[0], seeds=EXTRA_SEEDS,
                               check=check_estimand_ext(row, first[1], seeds=EXTRA_SEEDS))
    (OUT / f"case_{args.id}.json").write_text(json.dumps(case, indent=2), encoding="utf-8")
    return case


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["control", "fallback", "case"], required=True)
    ap.add_argument("--id", default="sf-0531")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    rep = {"control": stage_control, "fallback": stage_fallback, "case": stage_case}[args.stage](args)
    print(json.dumps(rep, indent=2, default=str)[:6000])


if __name__ == "__main__":
    main()
