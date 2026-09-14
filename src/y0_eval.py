"""Numerically evaluate a y0 symbolic estimand against an explicit distribution.

Checking that y0 and ananke both say "identifiable" is a verdict check.  This
lets us make the stronger claim the brief asks for: that the expression y0
returns actually equals P(y | do(x)) in an SCM we built ourselves, and therefore
agrees with the estimand published in the paper.

Handles the four y0 DSL node types that ID can emit: Probability, Product, Sum,
Fraction.  Summation ranges bind (and shadow) variables in the environment.
"""

from __future__ import annotations

import itertools
from typing import Any

from y0.dsl import Fraction, Probability, Product, Sum


class UnsupportedExpression(TypeError):
    """A y0 node type this evaluator does not know how to evaluate."""


def evaluate(expr: Any, env: dict[str, int], dist, card: int) -> float:
    """Evaluate `expr` with free variables bound by `env` against `dist`."""
    if isinstance(expr, Probability):
        d = expr.distribution
        target = {v.name: env[v.name] for v in d.children}
        given = {v.name: env[v.name] for v in d.parents}
        return dist.p(target, given)

    if isinstance(expr, Product):
        out = 1.0
        for sub in expr.expressions:
            out *= evaluate(sub, env, dist, card)
        return out

    if isinstance(expr, Sum):
        names = sorted(v.name for v in expr.ranges)   # sorted: determinism
        if not names:
            return evaluate(expr.expression, env, dist, card)
        total = 0.0
        for vals in itertools.product(range(card), repeat=len(names)):
            inner = dict(env)
            inner.update(zip(names, vals))            # bound vars shadow outer
            total += evaluate(expr.expression, inner, dist, card)
        return total

    if isinstance(expr, Fraction):
        den = evaluate(expr.denominator, env, dist, card)
        if den == 0.0:
            raise ZeroDivisionError("zero denominator in y0 estimand")
        return evaluate(expr.numerator, env, dist, card) / den

    raise UnsupportedExpression(f"{type(expr).__name__}: {expr}")


def estimand_table(expr, dist, outcomes, do: dict[str, int], card: int) -> dict[tuple, float]:
    """Evaluate the estimand over every configuration of `outcomes`, at do-values."""
    out = {}
    for vals in itertools.product(range(card), repeat=len(outcomes)):
        env = dict(do)
        env.update(zip(outcomes, vals))
        out[vals] = evaluate(expr, env, dist, card)
    return out
