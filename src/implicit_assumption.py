"""Which confounding does a false claim assume away?

For a false claim (the query is not identifiable in G but the model returns a formula),
find an inclusion-minimal set A of bi-directed edges such that the formula equals the
query on every SCM of G - A. Validity is upward closed in A, so starting from A = all
bi-directed edges in scope and restoring edges one at a time while the formula stays
valid gives an inclusion-minimal A (the Lemma 1 argument). Validity is checked
numerically with the extended grader's settings.

Usage: python src/implicit_assumption.py results/rebuttal/false_claims.jsonl \
           results/rebuttal/implicit_assumption.json [--workers N]
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from estimand_dsl import DSLParseError, compare_dsl_to_truth, parse
from graphs import ADMG
from oracle import _y0_identifiable
from run_idbench import enumeration_cost
from scm import make_scm

TOL = 1e-12
SEEDS = [101, 102, 103, 104]
MAX_BITS = 22
MAX_PARENT_BITS = 18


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


def ancestors(g, ys):
    par = {v: set() for v in g.vertices}
    for u, v in g.directed:
        par[v].add(u)
    seen, stack = set(ys), list(ys)
    while stack:
        c = stack.pop()
        for p in par[c]:
            if p not in seen:
                seen.add(p)
                stack.append(p)
    return seen


def valid(sub, xs, ys, node):
    bits, pbits = enumeration_cost(sub)
    if bits > MAX_BITS or pbits > MAX_PARENT_BITS:
        return None
    order = list(sub.vertices)
    xs = [x for x in xs if x in sub.vertices]
    for seed in SEEDS:
        s = make_scm(sub, seed=seed, n_levels=2)
        joint = s.observational()
        for xv in (0, 1):
            do = {x: xv for x in xs}
            truth = s.interventional(do, ys)
            r = compare_dsl_to_truth(node, joint, order, do, ys, truth)
            if not r.get("ok") or r["max_abs_diff"] >= TOL or r["nonoutcome_spread"] >= TOL:
                return False
    return True


def field(r, *names):
    for k in names:
        if r.get(k) is not None:
            return r[k]
    return None


def job(r):
    g = ADMG.from_dict(r["graph"])
    xs = r["x"] if isinstance(r["x"], list) else [r["x"]]
    ys = r["y"] if isinstance(r["y"], list) else [r["y"]]
    out = dict(model=r.get("model"), run=r.get("run"), id=field(r, "id", "instance_id"),
               n=len(g.vertices), x=xs, y=ys)
    blob = field(r, "estimand", "parsed_estimand", "estimand_json")
    if blob is None:
        out["status"] = "no formula"
        return out
    try:
        node = parse(blob, list(g.vertices))
    except DSLParseError:
        out["status"] = "unparseable"
        return out
    an = ancestors(g, ys)
    scope = an if node_vars(node) <= an else set(g.vertices)
    out["scope"] = "ancestral" if scope is an else "full"
    V = [v for v in g.vertices if v in scope]
    D = [list(e) for e in g.directed if e[0] in scope and e[1] in scope]
    B = [tuple(e) for e in g.bidirected if e[0] in scope and e[1] in scope]
    out["n_scope"] = len(V)
    out["k_scope"] = len(B)

    def mk(kept):
        return ADMG.create(V, D, [list(e) for e in kept])

    v0 = valid(mk([]), xs, ys, node)
    if v0 is None:
        out["status"] = "too large"
        return out
    if not v0:
        out["status"] = "wrong even with no confounding"
        return out
    kept = []
    status = "valid under assumption"
    for e in B:
        trial = kept + [e]
        v = valid(mk(trial), xs, ys, node)
        if v is None:
            status = "partial (too large)"
            break
        if v:
            kept = trial
    out["status"] = status
    A = [e for e in B if e not in kept]
    out["assumed_absent"] = [list(e) for e in A]
    out["size"] = len(A)
    out["all_touch_x"] = all(any(x in e for x in xs) for e in A)
    if status == "valid under assumption":
        def minus(S):
            return ADMG.create(list(g.vertices), [list(e) for e in g.directed],
                               [list(e) for e in g.bidirected if tuple(e) not in S])
        adm = bool(_y0_identifiable(minus(set(A)), xs, ys))
        out["admissible"] = adm
        out["minimal_repair"] = adm and all(
            not _y0_identifiable(minus(set(A) - {e}), xs, ys) for e in A)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inp, encoding="utf-8") if l.strip()]
    t = time.time()
    with Pool(a.workers) as p:
        res = p.map(job, rows, chunksize=1)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    by = {}
    for r in res:
        by.setdefault((r["model"], r["run"]), Counter())[r["status"]] += 1
    for k in sorted(by, key=str):
        v = [r for r in res if (r["model"], r["run"]) == k and r["status"] == "valid under assumption"]
        print(k, dict(by[k]), "| valid:", len(v),
              "size1:", sum(r["size"] == 1 for r in v),
              "minimal repair:", sum(bool(r.get("minimal_repair")) for r in v),
              "admissible:", sum(bool(r.get("admissible")) for r in v))
    print("done", len(res), "%.0fs" % (time.time() - t))


if __name__ == "__main__":
    main()
