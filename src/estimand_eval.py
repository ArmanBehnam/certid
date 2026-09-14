"""Numeric evaluator for y0 estimand expressions.

Evaluates a y0 `Expression` against an exact discrete joint distribution, so that a
returned estimand can be compared to SCM ground truth. This is arithmetic over an
expression the package produced; it is NOT a reimplementation of the ID algorithm.

Syntactic comparison against a paper's printed estimand is not workable -- Tikka &
Karvanen note their own package returns correct-but-more-cumbersome expressions --
so equivalence is checked numerically instead.

Representation: every sub-expression evaluates to a FULL array of shape
(n_levels,) * n_vars, i.e. a function of a complete assignment to the observed
variables. Keeping full shape throughout matters: `Sum[Z]` of something that does
not depend on Z must multiply it by n_levels, which a keepdims-shaped array would
silently get wrong.
"""

from __future__ import annotations

import numpy as np
from y0.dsl import Fraction, One, Probability, Product, Sum, Zero


class UnsupportedExpression(TypeError):
    """Estimand contains a node type this evaluator does not handle."""


def _marginal(joint: np.ndarray, order: list[str], keep: set[str]) -> np.ndarray:
    """P(keep) as a full-shape array (constant along the marginalised axes)."""
    axes = tuple(i for i, v in enumerate(order) if v not in keep)
    m = joint.sum(axis=axes, keepdims=True) if axes else joint
    return np.broadcast_to(m, joint.shape).copy()


def evaluate(expr, joint: np.ndarray, order: list[str]) -> np.ndarray:
    """Evaluate a y0 expression against `joint` (indexed in `order`)."""
    if isinstance(expr, One):
        return np.ones_like(joint)
    if isinstance(expr, Zero):
        return np.zeros_like(joint)

    if isinstance(expr, Probability):
        dist = expr.distribution
        children = {v.name for v in dist.children}
        parents = {v.name for v in dist.parents}
        unknown = (children | parents) - set(order)
        if unknown:
            raise UnsupportedExpression(f"estimand mentions unknown variables {sorted(unknown)}")
        num = _marginal(joint, order, children | parents)
        if not parents:
            return num
        den = _marginal(joint, order, parents)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den > 0, num / np.where(den == 0, 1.0, den), np.nan)

    if isinstance(expr, Product):
        out = np.ones_like(joint)
        for sub in expr.expressions:
            out = out * evaluate(sub, joint, order)
        return out

    if isinstance(expr, Sum):
        inner = evaluate(expr.expression, joint, order)
        names = {v.name for v in expr.ranges}
        axes = tuple(i for i, v in enumerate(order) if v in names)
        if not axes:
            return inner
        s = inner.sum(axis=axes, keepdims=True)
        return np.broadcast_to(s, joint.shape).copy()

    if isinstance(expr, Fraction):
        num = evaluate(expr.numerator, joint, order)
        den = evaluate(expr.denominator, joint, order)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den != 0, num / np.where(den == 0, 1.0, den), np.nan)

    raise UnsupportedExpression(f"unhandled node type {type(expr).__name__}: {expr}")


def compare_to_truth(
    expr,
    joint: np.ndarray,
    order: list[str],
    do: dict[str, int],
    outcomes: list[str],
    truth: np.ndarray,
) -> dict:
    """Evaluate `expr` under the assignment do(.) and compare to `truth`.

    Returns a dict with the max absolute deviation and diagnostics. A correct
    estimand must (a) not depend on variables other than the outcomes once the
    treatments are fixed, and (b) equal the mutilation ground truth.
    """
    try:
        val = evaluate(expr, joint, order)
    except UnsupportedExpression as e:
        return {"ok": False, "reason": f"unsupported: {e}"}
    return compare_value_to_truth(val, order, do, outcomes, truth)


def compare_value_to_truth(
    val: np.ndarray,
    order: list[str],
    do: dict[str, int],
    outcomes: list[str],
    truth: np.ndarray,
) -> dict:
    """Compare an already-evaluated full-shape array to mutilation ground truth.

    Split out of `compare_to_truth` so that estimands which did NOT come from y0 --
    in particular ones a language model produced, parsed from the restricted DSL --
    are judged by exactly the same checks: constant along non-outcome axes, and
    numerically equal to the truth.
    """
    idx: list = [slice(None)] * len(order)
    for v, k in do.items():
        idx[order.index(v)] = k
    sliced = val[tuple(idx)]
    remaining = [v for v in order if v not in do]

    keep = [remaining.index(v) for v in outcomes]
    other = [i for i in range(len(remaining)) if i not in keep]
    # (a) result must be constant along non-outcome axes
    spread = 0.0
    if other:
        mn = np.nanmin(sliced, axis=tuple(other))
        mx = np.nanmax(sliced, axis=tuple(other))
        spread = float(np.nanmax(np.abs(mx - mn)))
        sliced = np.nanmean(sliced, axis=tuple(other))
        order_after = [remaining[i] for i in keep]
    else:
        order_after = remaining
    perm = tuple(order_after.index(v) for v in outcomes)
    got = np.transpose(sliced, perm)

    diff = float(np.nanmax(np.abs(got - truth)))
    return {
        "ok": True,
        "max_abs_diff": diff,
        "nonoutcome_spread": spread,
        "estimand_sums_to": float(np.nansum(got)),
        "truth_sums_to": float(np.nansum(truth)),
        "has_nan": bool(np.isnan(got).any()),
    }
