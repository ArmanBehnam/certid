"""Numeric evaluator for y0 estimand expressions.

Arithmetic over an expression the package produced, evaluated against an exact
discrete joint so it can be compared with SCM ground truth. Not a
reimplementation of the ID algorithm.

Equivalence is checked numerically because correct estimands come back in
cumbersome but equivalent forms that a syntactic comparison would reject.

Every sub-expression evaluates to a full array of shape (n_levels,) * n_vars.
Full shape matters: `Sum[Z]` over a body that does not mention Z must multiply by
n_levels, which a keepdims-shaped array gets wrong.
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
    """Evaluate `expr` under do(.) and compare with `truth`.

    A correct estimand is constant along every non-outcome axis once the
    treatments are fixed, and equals the mutilation ground truth.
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
    """Compare an evaluated full-shape array with mutilation ground truth.

    Split out so that estimands not produced by y0, in particular model output
    parsed from the restricted DSL, face identical checks.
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
