"""Numeric estimand check on the ancestral subgraph, for sets X and Y.

Let A = An(Y) in G. Every SCM on G induces, over A, the observational and
interventional distributions of some SCM on G[A], and every SCM on G[A] extends
to G. So when the estimand mentions only variables in A and X is inside A,
checking it on G[A] is exact, and the enumeration is over |A| + k(A) bits
instead of n + k. Otherwise the check runs on G.

Each of two random binary SCMs is compared at do(X = 0) and do(X = 1); the
estimand is correct when every comparison matches to 1e-9 and is constant along
non-outcome axes.
"""

from __future__ import annotations

from estimand_dsl import compare_dsl_to_truth
from graphs import ADMG
from run_idbench import MAX_ENUM_BITS, MAX_PARENT_BITS, SCM_SEEDS, TOL, enumeration_cost
from scm import make_scm


def as_list(v) -> list[str]:
    return list(v) if isinstance(v, (list, tuple)) else [v]


def node_vars(node: dict) -> set[str]:
    t = node["type"]
    if t == "p":
        return set(node.get("vars") or [node["var"]]) | set(node.get("given", []))
    if t == "product":
        return set().union(*(node_vars(f) for f in node["factors"]))
    if t == "sum":
        return set(node["over"]) | node_vars(node["body"])
    if t == "fraction":
        return node_vars(node["num"]) | node_vars(node["den"])
    return set()


def check_estimand_ext(row: dict, node: dict) -> dict:
    g = ADMG.from_dict(row["graph"])
    xs, ys = as_list(row["x"]), as_list(row["y"])
    anc = set(g.ancestors(ys))
    if node_vars(node) <= anc and set(xs) <= anc:
        sub, scope = g.induced_subgraph(anc), "ancestral"
    else:
        sub, scope = g, "full"
    bits, par_bits = enumeration_cost(sub)
    info = dict(scope=scope, n_sub=len(sub.vertices), bits=bits)
    if bits > MAX_ENUM_BITS or par_bits > MAX_PARENT_BITS:
        return dict(info, checked=False,
                    reason=(f"enumeration too large: 2^{bits} joint configs, "
                            f"max 2^{par_bits} parent configs"))
    order = list(sub.vertices)
    diffs, spreads, fails = [], [], []
    any_nan = False
    for seed in SCM_SEEDS:
        s = make_scm(sub, seed=seed, n_levels=2)
        try:
            joint = s.observational()
        except Exception as e:  # noqa: BLE001
            fails.append(f"scm: {type(e).__name__}: {e}")
            continue
        for level in (0, 1):
            do = {x: level for x in xs}
            try:
                truth = s.interventional(do, ys)
            except Exception as e:  # noqa: BLE001
                fails.append(f"scm: {type(e).__name__}: {e}")
                continue
            res = compare_dsl_to_truth(node, joint, order, do, ys, truth)
            if not res.get("ok"):
                fails.append(res.get("reason", "unknown"))
                continue
            diffs.append(res["max_abs_diff"])
            spreads.append(res["nonoutcome_spread"])
            any_nan = any_nan or res["has_nan"]
    if not diffs:
        return dict(info, checked=False, reason="; ".join(fails[:2]) or "no SCM evaluated")
    return dict(
        info, checked=True,
        max_abs_diff=max(diffs), max_nonoutcome_spread=max(spreads),
        correct=bool(max(diffs) < TOL and max(spreads) < TOL),
        n_comparisons=len(diffs), n_failed=len(fails), any_nan=any_nan,
    )
