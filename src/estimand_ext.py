"""Numeric estimand check on the ancestral subgraph, for sets X and Y.

Let A = An(Y) in G. Every SCM on G induces, over A, the observational and
interventional distributions of some SCM on G[A], and every SCM on G[A] extends
to G. So when the estimand mentions only variables in A and X is inside A,
checking it on G[A] is exact, and the enumeration is over |A| + k(A) bits
instead of n + k. Otherwise the check runs on G.

Each of four random binary SCMs (seeds 101-104) is compared at do(X = 0) and
do(X = 1); the estimand is correct when every comparison matches to 1e-12 and is
constant along non-outcome axes. The first version used seeds 101-102 and 1e-9;
run_models still records that grade as estimand_check_ext_v1. check_y0_estimand_ext applies the same check to a y0
expression, which is how the grader is tested on ID's own estimands.
"""

from __future__ import annotations

from functools import partial

from estimand_dsl import evaluate_dsl
from estimand_eval import UnsupportedExpression, compare_value_to_truth
from estimand_eval import evaluate as evaluate_y0
from graphs import ADMG
from run_idbench import MAX_ENUM_BITS, MAX_PARENT_BITS, enumeration_cost
from scm import make_scm

EXT_SEEDS = [101, 102, 103, 104]
EXT_TOL = 1e-12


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


def y0_vars(expr) -> set[str]:
    from y0.dsl import Fraction, Probability, Product, Sum

    if isinstance(expr, Probability):
        d = expr.distribution
        return {v.name for v in d.children} | {v.name for v in d.parents}
    if isinstance(expr, Product):
        return set().union(*(y0_vars(e) for e in expr.expressions))
    if isinstance(expr, Sum):
        return {v.name for v in expr.ranges} | y0_vars(expr.expression)
    if isinstance(expr, Fraction):
        return y0_vars(expr.numerator) | y0_vars(expr.denominator)
    return set()


def _eval_dsl(node, joint, order):
    return evaluate_dsl(node, joint, order)


def _eval_y0(expr, joint, order):
    return evaluate_y0(expr, joint, order)


def check_values(row: dict, variables: set[str], evaluate, seeds=EXT_SEEDS,
                 tol=EXT_TOL) -> dict:
    """Grade evaluate(joint, order) against the interventional truth."""
    g = ADMG.from_dict(row["graph"])
    xs, ys = as_list(row["x"]), as_list(row["y"])
    anc = set(g.ancestors(ys))
    if variables <= anc and set(xs) <= anc:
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
    comparisons, fails = [], []
    any_nan = False
    for seed in seeds:
        s = make_scm(sub, seed=seed, n_levels=2)
        try:
            joint = s.observational()
        except Exception as e:  # noqa: BLE001
            fails.append(f"scm: {type(e).__name__}: {e}")
            continue
        try:
            val = evaluate(joint, order)
        except (UnsupportedExpression, KeyError, TypeError) as e:
            fails.append(f"evaluation failed: {type(e).__name__}: {e}")
            continue
        for level in (0, 1):
            do = {x: level for x in xs}
            try:
                truth = s.interventional(do, ys)
            except Exception as e:  # noqa: BLE001
                fails.append(f"scm: {type(e).__name__}: {e}")
                continue
            res = compare_value_to_truth(val, order, do, ys, truth)
            comparisons.append(dict(seed=seed, do=level, max_abs_diff=res["max_abs_diff"],
                                    nonoutcome_spread=res["nonoutcome_spread"]))
            any_nan = any_nan or res["has_nan"]
    if not comparisons:
        return dict(info, checked=False, reason="; ".join(fails[:2]) or "no SCM evaluated")
    diff = max(c["max_abs_diff"] for c in comparisons)
    spread = max(c["nonoutcome_spread"] for c in comparisons)
    return dict(
        info, checked=True, max_abs_diff=diff, max_nonoutcome_spread=spread,
        correct=bool(diff < tol and spread < tol), tol=tol, seeds=list(seeds),
        n_comparisons=len(comparisons), n_failed=len(fails), any_nan=any_nan,
        comparisons=comparisons,
    )


def check_estimand_ext(row: dict, node: dict, seeds=EXT_SEEDS, tol=EXT_TOL) -> dict:
    """A model estimand in the restricted DSL."""
    return check_values(row, node_vars(node), partial(_eval_dsl, node), seeds, tol)


def check_y0_estimand_ext(row: dict, expr, seeds=EXT_SEEDS, tol=EXT_TOL) -> dict:
    """A y0 expression, graded exactly as model estimands are."""
    return check_values(row, y0_vars(expr), partial(_eval_y0, expr), seeds, tol)
