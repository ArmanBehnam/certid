"""Regrade every claimed estimand on identifiable instances of a shipped run.

orig: the shipped protocol (check_estimand: full graph, n <= 9, do(x=1)).
ext:  ancestral reduction. If every variable in the estimand lies in An(y),
      evaluate on SCMs over G[An(y)], otherwise on G; compare at do(x=0) and
      do(x=1).

Both checks use run_idbench's seeds (101-102) and tolerance (1e-9) unless
--seeds or --tol is given; those options change the ext check only.

Run:
    python src/grade_estimands.py results/06_idbench__gemini-3.7-flash__named.jsonl \
        results/rebuttal/estimand_grades__gemini-3.7-flash__main.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from estimand_dsl import DSLParseError, compare_dsl_to_truth, extract_json_block, parse  # noqa: E402
from graphs import ADMG  # noqa: E402
from run_idbench import (  # noqa: E402
    MAX_ENUM_BITS,
    MAX_PARENT_BITS,
    SCM_SEEDS,
    TOL,
    check_estimand,
    enumeration_cost,
)
from scm import make_scm  # noqa: E402


def node_vars(n, acc=None):
    acc = set() if acc is None else acc
    t = n["type"]
    if t == "p":
        acc |= set(n.get("vars") or [n.get("var")]) | set(n.get("given", []))
    elif t == "product":
        for f in n["factors"]:
            node_vars(f, acc)
    elif t == "sum":
        acc |= set(n["over"])
        node_vars(n["body"], acc)
    elif t == "fraction":
        node_vars(n["num"], acc)
        node_vars(n["den"], acc)
    return acc


def ancestors(g, y):
    par = {v: set() for v in g.vertices}
    for u, v in g.directed:
        par[v].add(u)
    seen, stack = {y}, [y]
    while stack:
        c = stack.pop()
        for p in par[c]:
            if p not in seen:
                seen.add(p)
                stack.append(p)
    return seen


def ext_check(row, node, seeds=SCM_SEEDS, tol=TOL):
    g = ADMG.from_dict(row["graph"])
    anc = ancestors(g, row["y"])
    if node_vars(node) <= anc and row["x"] in anc:
        sub = ADMG.create([v for v in g.vertices if v in anc],
                          [e for e in g.directed if e[0] in anc and e[1] in anc],
                          [e for e in g.bidirected if e[0] in anc and e[1] in anc])
        scope = "ancestral"
    else:
        sub, scope = g, "full"
    bits, pbits = enumeration_cost(sub)
    if bits > MAX_ENUM_BITS or pbits > MAX_PARENT_BITS:
        return dict(checked=False, scope=scope, reason=f"too large 2^{bits}")
    order = list(sub.vertices)
    diffs, spreads = [], []
    for seed in seeds:
        s = make_scm(sub, seed=seed, n_levels=2)
        joint = s.observational()
        for xv in (0, 1):
            truth = s.interventional({row["x"]: xv}, [row["y"]])
            res = compare_dsl_to_truth(node, joint, order, {row["x"]: xv}, [row["y"]], truth)
            if not res.get("ok"):
                return dict(checked=False, scope=scope, reason=res.get("reason", "")[:80])
            diffs.append(res["max_abs_diff"])
            spreads.append(res["nonoutcome_spread"])
    return dict(checked=True, scope=scope, n_sub=len(order), bits=bits,
                max_abs_diff=max(diffs), correct=bool(max(diffs) < tol and max(spreads) < tol))


def job(r, seeds=SCM_SEEDS, tol=TOL):
    order = list(ADMG.from_dict(r["graph"]).vertices)
    out = dict(instance_id=r["instance_id"], n=r["n_vertices"])
    blob = extract_json_block(r.get("response") or "")
    if blob is None:
        out["parse"] = "no block"
        return out
    try:
        node = parse(blob, order)
    except DSLParseError as e:
        out["parse"] = "error: " + str(e)[:60]
        return out
    out["parse"] = "ok"
    out["node"] = node
    out["orig"] = check_estimand(r, node)
    out["ext"] = ext_check(r, node, seeds, tol)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--seeds", type=int, nargs="+", default=SCM_SEEDS)
    ap.add_argument("--tol", type=float, default=TOL)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
    todo = [r for r in rows if r["identifiable"] and r.get("predicted_identifiable")]
    t = time.time()
    with Pool(a.workers) as p:
        res = p.map(partial(job, seeds=a.seeds, tol=a.tol), todo, chunksize=1)
    Path(a.dst).write_text(json.dumps(res), encoding="utf-8")
    print(Path(a.src).name, "claims", len(todo), "%.0fs" % (time.time() - t), flush=True)


if __name__ == "__main__":
    main()
