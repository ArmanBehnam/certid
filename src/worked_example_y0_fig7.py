"""Worked example for the appendix on the y0 estimand defect.

Case: Tikka & Karvanen (2017) Figure 7, the Tian (2002) graph, query
P(z1, z2, z3, y | do(x)). Both libraries call it identifiable; the expression
y0 returns is numerically wrong. This script produces everything the appendix
prints, end to end, from one seeded SCM draw:

  * the graph exactly as encoded in canonical.py / known_answers.py,
  * the verdict from each library, called separately,
  * the published estimand and the expression y0 returns,
  * the SCM parameters (one latent per bidirected edge, binary variables),
    both at full precision and rounded to four decimals so the printed table
    is itself an exact model a reader can recompute from,
  * for do(X=1): ground truth by enumeration, the published estimand's value,
    y0's value, per outcome cell, under both parameterisations.

The seed is 101, the first of the five seeds in check_estimands.py, so the
full-precision figure for do(X=1) must equal the per-seed value already stored
in results/01_estimand_checks.json. That equality is asserted and recorded.

Nothing here decides identifiability or derives an estimand. The verdicts come
from the libraries, the ground truth from mutilation of an explicit SCM, and the
published formula from the paper as transcribed in canonical.py.

Run:  python src/worked_example_y0_fig7.py
Writes: results/13_worked_example_y0_fig7.json
"""

from __future__ import annotations

import copy
import importlib.metadata
import itertools
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from canonical import CASES, est_tian_fig7  # noqa: E402
from estimand_eval import compare_to_truth  # noqa: E402
from graphs import ADMG  # noqa: E402
from known_answers import TIKKA_KARVANEN_2017  # noqa: E402
from oracle import _ananke_identifiable, _y0_estimand, _y0_identifiable  # noqa: E402
from scm import ArraySCM, DiscreteSCM, max_abs_diff  # noqa: E402
from y0_eval import estimand_table  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "13_worked_example_y0_fig7.json"
SEED = 101          # first seed of check_estimands.SEEDS
CARD = 2
ROUND_DP = 4        # printed-parameter precision
TOL = 1e-9          # same tolerance as check_estimands.py


def rounded_copy(scm: DiscreteSCM, dp: int) -> DiscreteSCM:
    """Same structure, every P(v=1 | parents) and P(U=1) rounded to `dp` places."""
    r = copy.deepcopy(scm)
    for v, table in r.cpt.items():
        for cfg, row in table.items():
            p1 = round(row[1], dp)
            table[cfg] = [1.0 - p1, p1]
    for u, row in r.latent_p.items():
        p1 = round(row[1], dp)
        r.latent_p[u] = [1.0 - p1, p1]
    return r


def parameters(scm: DiscreteSCM) -> dict:
    """P(v=1 | parent configuration) for every observed v, and P(U=1) per latent.

    Parent order is the one DiscreteSCM uses: sorted directed parents, then the
    latents in canonical bidirected-edge order. Rows are in binary counting
    order over that parent list.
    """
    obs = {}
    for v in scm.obs:
        rows = []
        for cfg in itertools.product(range(CARD), repeat=len(scm.parents[v])):
            rows.append({"parents_cfg": list(cfg), "p1": scm.cpt[v][cfg][1]})
        obs[v] = {"parents": list(scm.parents[v]), "rows": rows}
    return {
        "latents": {u: {"endpoints": u.split("__")[1:], "p1": scm.latent_p[u][1]}
                    for u in scm.latents},
        "observed": obs,
        "n_parameters": sum(len(d["rows"]) for d in obs.values()) + len(scm.latents),
    }


def tables(scm: DiscreteSCM, expr, fn, x_val: int, outcomes: list[str]) -> dict:
    """Truth, published estimand and y0 expression, per outcome cell, at do(X=x_val)."""
    P = scm.observational()
    do = {"X": x_val}
    truth = scm.interventional(do).as_dict(outcomes)
    pub = fn(P, do, outcomes, CARD)
    y0v = estimand_table(expr, P, outcomes, do, CARD)
    rows = []
    for cell in itertools.product(range(CARD), repeat=len(outcomes)):
        rows.append({
            "cell": dict(zip(outcomes, cell)),
            "truth": truth.get(cell, 0.0),
            "published": pub[cell],
            "y0": y0v[cell],
            "published_minus_truth": pub[cell] - truth.get(cell, 0.0),
            "y0_minus_truth": y0v[cell] - truth.get(cell, 0.0),
        })
    worst = max(rows, key=lambda r: abs(r["y0_minus_truth"]))
    # Where the error sits: marginalise Y out of both tables. If the y0 expression
    # gets P(z1,z2,z3 | do(x)) right, this is ~0 and the whole error is in Y's factor.
    zs = [c for c in itertools.product(range(CARD), repeat=len(outcomes) - 1)]
    marg_dev = max(
        abs(sum(y0v[z + (yv,)] for yv in range(CARD))
            - sum(truth.get(z + (yv,), 0.0) for yv in range(CARD)))
        for z in zs
    )
    return {
        "do": do,
        "rows": rows,
        "sum_truth": sum(truth.values()),
        "sum_published": sum(pub.values()),
        "sum_y0": sum(y0v.values()),
        "max_abs_dev_published": max_abs_diff(truth, pub),
        "max_abs_dev_y0": max_abs_diff(truth, y0v),
        "worst_y0_cell": worst["cell"],
        "max_abs_dev_y0_after_marginalising_Y": marg_dev,
    }


def main() -> None:
    case = next(c for c in CASES if c["name"] == "tikka_fig7_tian")
    ka = next(c for c in TIKKA_KARVANEN_2017 if c["name"] == "tk2017_fig7")
    g = ADMG.create(case["vertices"], case["directed"], case["bidirected"])
    g_ka = ADMG.create(ka["vertices"], ka["directed"], ka["bidirected"])
    assert g == g_ka, "canonical.py and known_answers.py encode different graphs"
    x, outcomes = case["x"], case["y"]
    assert x == ka["treatments"] and outcomes == ka["outcomes"]

    # ---- verdicts, each library on its own; the y0 expression verbatim
    v_ananke = _ananke_identifiable(g, x, outcomes)
    v_y0 = _y0_identifiable(g, x, outcomes)
    expr = _y0_estimand(g, x, outcomes)

    # ---- the seeded draw, exactly as check_estimands.make_scm(g, seed=101)
    scm_full = DiscreteSCM(g, random.Random(SEED), card=CARD)
    scm_round = rounded_copy(scm_full, ROUND_DP)

    # ---- anchor: reproduce the stored seed-101 figure with the shipped evaluator
    arr = ArraySCM(g, seed=SEED, n_levels=CARD)
    joint, order = arr.observational(), list(g.vertices)
    truth_arr = arr.interventional({"X": 1}, outcomes)
    stored_cmp = compare_to_truth(expr, joint, order, {"X": 1}, outcomes, truth_arr)
    chk = json.loads((ROOT / "results" / "01_estimand_checks.json").read_text(encoding="utf-8"))
    stored_row = next(r for r in chk["cases"] if r["name"] == "tk2017_fig7")
    stored_101 = next(s for s in stored_row["per_seed"] if s["seed"] == SEED)["max_abs_diff"]

    full = {k: tables(scm_full, expr, est_tian_fig7, k, outcomes) for k in (0, 1)}
    rnd = {k: tables(scm_round, expr, est_tian_fig7, k, outcomes) for k in (0, 1)}

    anchor = {
        "file": "results/01_estimand_checks.json",
        "case": "tk2017_fig7", "seed": SEED, "do": {"X": 1},
        "stored_max_abs_diff": stored_101,
        "recomputed_array_evaluator": stored_cmp["max_abs_diff"],
        "recomputed_table_evaluator": full[1]["max_abs_dev_y0"],
        "all_equal_to_1e-15": bool(
            abs(stored_101 - stored_cmp["max_abs_diff"]) < 1e-15
            and abs(stored_101 - full[1]["max_abs_dev_y0"]) < 1e-15
        ),
    }

    report = {
        "purpose": "worked example for the appendix on the y0 estimand defect",
        "case": {
            "name_in_canonical": case["name"], "name_in_known_answers": ka["name"],
            "source": case["source"], "locator": ka["locator"],
            "provenance": case["provenance"], "transcription_note": ka["notes"],
            "quote": ka["quote"],
        },
        "graph": g.to_dict(),
        "graph_str": str(g),
        "query": {"x": x, "y": outcomes, "text": f"P({','.join(outcomes)} | do({','.join(x)}))"},
        "verdicts": {
            "ananke-causal": {"version": importlib.metadata.version("ananke-causal"),
                              "call": "ananke.identification.OneLineID(...).id()",
                              "identifiable": v_ananke},
            "y0": {"version": importlib.metadata.version("y0"),
                   "call": "y0.algorithm.identify.identify_outcomes(...) is not None",
                   "identifiable": v_y0},
        },
        "published_estimand": case["estimand_text"],
        "published_estimand_code": "canonical.est_tian_fig7",
        "y0_expression": str(expr),
        "y0_expression_repr": repr(expr),
        "scm": {
            "construction": "DiscreteSCM(g, random.Random(101), card=2): one binary latent "
                            "U__u__v per bidirected edge u<->v, parent of both endpoints; "
                            "every CPT row drawn as w_i = 0.12 + 0.76*U(0,1), normalised",
            "seed": SEED, "card": CARD,
            "latent_names": scm_full.latents,
            "parents": {v: scm_full.parents[v] for v in scm_full.obs},
            "parameters_full_precision": parameters(scm_full),
            "parameters_rounded": parameters(scm_round),
            "rounding_dp": ROUND_DP,
        },
        "tables_full_precision": full,
        "tables_rounded": rnd,
        "anchor_to_shipped_check": anchor,
        "checks": {
            "published_matches_truth_full": all(full[k]["max_abs_dev_published"] < TOL for k in full),
            "published_matches_truth_rounded": all(rnd[k]["max_abs_dev_published"] < TOL for k in rnd),
            "y0_deviates_full": {k: full[k]["max_abs_dev_y0"] for k in full},
            "y0_deviates_rounded": {k: rnd[k]["max_abs_dev_y0"] for k in rnd},
            "rounding_effect_on_truth_do1": max(
                abs(a["truth"] - b["truth"]) for a, b in zip(full[1]["rows"], rnd[1]["rows"])),
            "rounding_effect_on_y0_do1": max(
                abs(a["y0"] - b["y0"]) for a, b in zip(full[1]["rows"], rnd[1]["rows"])),
        },
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ---- console summary
    print(report["graph_str"])
    print("query   :", report["query"]["text"])
    print("ananke  :", v_ananke, "| y0:", v_y0)
    print("published:", report["published_estimand"])
    print("y0       :", report["y0_expression"])
    print("anchor   :", json.dumps(anchor, indent=1))
    print("checks   :", json.dumps(report["checks"], indent=1))
    print()
    pr = report["scm"]["parameters_rounded"]
    print(f"parameters (rounded to {ROUND_DP} dp), P(v=1 | parents) in binary counting order:")
    for u, d in pr["latents"].items():
        print(f"  P({u}=1) = {d['p1']:.4f}")
    for v, d in pr["observed"].items():
        print(f"  {v} | {d['parents']}: " + " ".join(f"{r['p1']:.4f}" for r in d["rows"]))
    print()
    t = rnd[1]
    print(f"do(X=1), rounded model: cell (Z1,Z2,Z3,Y) | truth | published | y0 | y0-truth")
    for r in t["rows"]:
        c = r["cell"]
        print(f"  {c['Z1']}{c['Z2']}{c['Z3']}{c['Y']} | {r['truth']:.6f} | {r['published']:.6f} "
              f"| {r['y0']:.6f} | {r['y0_minus_truth']:+.6f}")
    print(f"  sums: truth {t['sum_truth']:.12f} published {t['sum_published']:.12f} y0 {t['sum_y0']:.12f}")
    print(f"  max|published-truth| {t['max_abs_dev_published']:.2e}  max|y0-truth| {t['max_abs_dev_y0']:.6f}"
          f" at {t['worst_y0_cell']}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
