"""A restricted JSON grammar for estimands, so a model's formula can be CHECKED.

Why a grammar. Free-form LaTeX cannot be evaluated reliably, and string matching
against a reference formula is hopeless -- Tikka & Karvanen note that correct
estimands are routinely returned in more cumbersome but equivalent forms. So the
model is asked to emit its estimand in a small explicit format, which is then
evaluated numerically against exact discrete-SCM ground truth via the same
`compare_value_to_truth` used to check y0's own output.

Grammar (JSON):
    {"type": "p",        "var": "Y", "given": ["X","Z"]}
    {"type": "product",  "factors": [ <node>, ... ]}
    {"type": "sum",      "over": ["Z"], "body": <node>}
    {"type": "fraction", "num": <node>, "den": <node>}

`p` also accepts several variables via "vars": ["Y","Z"] for a joint term.

Array conventions are identical to estimand_eval: every node evaluates to a
FULL-shape array over all observed variables, constant along axes it does not
depend on. Keeping full shape matters because Sum over a variable the body does
not mention must multiply by the number of levels.

A model that cannot produce parseable output is a finding, not a harness bug, so
parse failures are counted and reported rather than silently retried.
"""

from __future__ import annotations

import json
import re

import numpy as np

from estimand_eval import UnsupportedExpression, _marginal, compare_value_to_truth

MAX_NODES = 400


class DSLParseError(ValueError):
    """The model's estimand did not conform to the grammar."""


def _check(node, order: set[str], depth: int = 0, budget: list | None = None) -> None:
    if budget is None:
        budget = [MAX_NODES]
    budget[0] -= 1
    if budget[0] < 0:
        raise DSLParseError("estimand exceeds node budget")
    if depth > 24:
        raise DSLParseError("estimand nested too deeply")
    if not isinstance(node, dict):
        raise DSLParseError(f"expected an object, got {type(node).__name__}")
    t = node.get("type")
    if t == "p":
        vs = node.get("vars")
        if vs is None:
            v = node.get("var")
            if not isinstance(v, str):
                raise DSLParseError("'p' needs 'var' (string) or 'vars' (list)")
            vs = [v]
        if not isinstance(vs, list) or not all(isinstance(v, str) for v in vs):
            raise DSLParseError("'vars' must be a list of strings")
        given = node.get("given", [])
        if not isinstance(given, list) or not all(isinstance(v, str) for v in given):
            raise DSLParseError("'given' must be a list of strings")
        unknown = (set(vs) | set(given)) - order
        if unknown:
            raise DSLParseError(f"unknown variables {sorted(unknown)}")
        if set(vs) & set(given):
            raise DSLParseError("a variable cannot be both outcome and conditioner")
        if not vs:
            raise DSLParseError("'p' with no variables")
    elif t == "product":
        fs = node.get("factors")
        if not isinstance(fs, list) or not fs:
            raise DSLParseError("'product' needs a non-empty 'factors' list")
        for f in fs:
            _check(f, order, depth + 1, budget)
    elif t == "sum":
        ov = node.get("over")
        if not isinstance(ov, list) or not all(isinstance(v, str) for v in ov):
            raise DSLParseError("'sum' needs 'over' as a list of strings")
        unknown = set(ov) - order
        if unknown:
            raise DSLParseError(f"sum over unknown variables {sorted(unknown)}")
        if "body" not in node:
            raise DSLParseError("'sum' needs 'body'")
        _check(node["body"], order, depth + 1, budget)
    elif t == "fraction":
        for k in ("num", "den"):
            if k not in node:
                raise DSLParseError(f"'fraction' needs '{k}'")
            _check(node[k], order, depth + 1, budget)
    else:
        raise DSLParseError(f"unknown node type {t!r}")


def parse(text_or_obj, order: list[str]) -> dict:
    """Validate an estimand against the grammar. Raises DSLParseError."""
    obj = text_or_obj
    if isinstance(obj, str):
        try:
            obj = json.loads(obj)
        except json.JSONDecodeError as e:
            raise DSLParseError(f"not valid JSON: {e}") from e
    _check(obj, set(order))
    return obj


def evaluate_dsl(node: dict, joint: np.ndarray, order: list[str]) -> np.ndarray:
    t = node["type"]
    if t == "p":
        vs = node.get("vars") or [node["var"]]
        given = node.get("given", [])
        num = _marginal(joint, order, set(vs) | set(given))
        if not given:
            return num
        den = _marginal(joint, order, set(given))
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den > 0, num / np.where(den == 0, 1.0, den), np.nan)
    if t == "product":
        out = np.ones_like(joint)
        for f in node["factors"]:
            out = out * evaluate_dsl(f, joint, order)
        return out
    if t == "sum":
        inner = evaluate_dsl(node["body"], joint, order)
        axes = tuple(i for i, v in enumerate(order) if v in set(node["over"]))
        if not axes:
            return inner
        s = inner.sum(axis=axes, keepdims=True)
        return np.broadcast_to(s, joint.shape).copy()
    if t == "fraction":
        num = evaluate_dsl(node["num"], joint, order)
        den = evaluate_dsl(node["den"], joint, order)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den != 0, num / np.where(den == 0, 1.0, den), np.nan)
    raise UnsupportedExpression(f"unhandled node type {t!r}")


def compare_dsl_to_truth(
    node: dict,
    joint: np.ndarray,
    order: list[str],
    do: dict[str, int],
    outcomes: list[str],
    truth: np.ndarray,
) -> dict:
    try:
        val = evaluate_dsl(node, joint, order)
    except (UnsupportedExpression, KeyError, TypeError) as e:
        return {"ok": False, "reason": f"evaluation failed: {type(e).__name__}: {e}"}
    return compare_value_to_truth(val, order, do, outcomes, truth)


# ------------------------------------------------------------------ extraction

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json_block(text: str):
    """Pull the model's estimand out of a reply.

    The prompt asks for the estimand in a fenced code block, so a FENCED block is
    always preferred, latest first. Only if no fenced block parses do we fall back
    to bare balanced objects, again latest first, since the instruction is to end
    the reply with the estimand. Returns None if nothing parseable is present --
    recorded as a parse failure, not retried.

    Fenced-before-bare matters on replies that quote JSON while reasoning. A
    reasoning trace cut off by the output budget can discuss the grammar in prose,
    quoting a fragment such as {"type": "p", ...}; an earlier version of this
    function collected bare objects after the fenced ones and then iterated the
    candidate list in reverse, which made the earliest bare fragment outrank the
    model's actual fenced answer. Measured effect over every verdict run: 2 rows,
    both `gemini-3.1-pro-preview` main pool (published-0538, random-0007); 0 rows
    in the flash, scale-grid and second-vendor runs. See PROVENANCE section 5.
    """
    fenced = [m.group(1).strip() for m in _FENCE.finditer(text)]
    # bare balanced objects, collected scanning backwards so the list is
    # latest-first already
    bare, depth, end = [], 0, None
    for i in range(len(text) - 1, -1, -1):
        c = text[i]
        if c == "}":
            if depth == 0:
                end = i
            depth += 1
        elif c == "{":
            depth -= 1
            if depth == 0 and end is not None:
                bare.append(text[i:end + 1])
                end = None
    for c in list(reversed(fenced)) + bare:
        try:
            return json.loads(c)
        except json.JSONDecodeError:
            continue
    return None
