"""Known-answer suite: published examples with answers taken from the papers.

Purpose.  ananke and y0 are both Python transcriptions of the same 2006
pseudocode.  Agreement between them is agreement between siblings: a shared
mistranscription would be invisible no matter how many random graphs we throw at
it.  This suite is the cross-lineage check.  Every expected answer here comes
from a published paper, never from a package's own test suite or examples module.

Provenance levels, recorded per case and reported separately:
  primary_text    - the paper states the verdict/estimand in running text, or
                    defines the graph in machine-readable code we read directly
  primary_figure  - the graph was transcribed by eye from the published figure
                    (rendered from the PDF); the verdict comes from the caption
  textbook        - unambiguous classic, independently checkable by hand
  secondary       - edge list not confirmed against a primary source we read;
                    REPORTED SEPARATELY and excluded from the headline count

Where a paper publishes an estimand we do not merely compare verdicts.  We build
random discrete SCMs on the transcribed graph, compute P(y|do(x)) exactly by
enumeration, and check the published formula reproduces it.  That also validates
the transcription: a misread edge makes the published formula wrong on our graph.

Run:  python src/canonical.py
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from graphs import ADMG  # noqa: E402
from oracle import Oracle  # noqa: E402
from scm import DiscreteSCM, max_abs_diff  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
N_SCM = 5
SEED = 20260815

SP08 = "Shpitser & Pearl (2008), JMLR 9:1941-1979, 'Complete Identification Methods for the Causal Hierarchy'"
SP06 = "Shpitser & Pearl (2006), AAAI-06 pp.1219-1226 (UCLA TR R-327), 'Identification of Joint Interventional Distributions in Recursive Semi-Markovian Causal Models'"
TK17 = "Tikka & Karvanen (2017), J. Stat. Soft. 76(12), 'Identifying Causal Effects with the R Package causaleffect'"
TIAN02 = "Tian (2002), as cited and restated in Tikka & Karvanen (2017) Section 5.2"
PEARL95 = "Pearl (1995), Biometrika 82(4):669-688, front-door criterion"


# --------------------------------------------------------------- estimands
#
# Each takes the observational Dist and the intervention, and returns the
# implied interventional table keyed by the outcome tuple, in `outcomes` order.


def est_frontdoor(P, do, outcomes, card):
    (x,) = do.values()
    return {
        (yv,): sum(
            P.p({"M": m}, {"X": x})
            * sum(P.p({"Y": yv}, {"M": m, "X": x2}) * P.p({"X": x2}) for x2 in range(card))
            for m in range(card)
        )
        for yv in range(card)
    }


def est_backdoor(P, do, outcomes, card):
    (x,) = do.values()
    return {
        (yv,): sum(P.p({"Z": z}) * P.p({"Y": yv}, {"X": x, "Z": z}) for z in range(card))
        for yv in range(card)
    }


def est_no_confounding(P, do, outcomes, card):
    """X -> Y with no latent: P(y|do(x)) = P(y|x)."""
    (x,) = do.values()
    return {(yv,): P.p({"Y": yv}, {"X": x}) for yv in range(card)}


def est_tikka_fig1(P, do, outcomes, card):
    """Px(y) = sum_{w,z} P(w) P(z|w,x) ( sum_x' P(y|w,x',z) P(x'|w) )   [TK17 p.11]"""
    x = do["X"]
    out = {}
    for yv in range(card):
        tot = 0.0
        for w in range(card):
            for z in range(card):
                inner = sum(
                    P.p({"Y": yv}, {"W": w, "X": x2, "Z": z}) * P.p({"X": x2}, {"W": w})
                    for x2 in range(card)
                )
                tot += P.p({"W": w}) * P.p({"Z": z}, {"W": w, "X": x}) * inner
        out[(yv,)] = tot
    return out


def est_tikka_fig8(P, do, outcomes, card):
    """P_{x,w}(y) = P(y|x,w)   [TK17 Section 5.3]"""
    return {(yv,): P.p({"y": yv}, {"x": do["x"], "w": do["w"]}) for yv in range(card)}


def est_tian_fig7(P, do, outcomes, card):
    """Px(z1,z2,z3,y) = P(z1|x,z2) sum_x' P(y,z3|x',z1,z2) P(x',z2)   [Tian 2002, via TK17 p.20]

    outcomes order is ("Z1","Z2","Z3","Y").
    """
    x = do["X"]
    out = {}
    for z1 in range(card):
        for z2 in range(card):
            for z3 in range(card):
                for yv in range(card):
                    s = sum(
                        P.p({"Y": yv, "Z3": z3}, {"X": x2, "Z1": z1, "Z2": z2})
                        * P.p({"X": x2, "Z2": z2})
                        for x2 in range(card)
                    )
                    out[(z1, z2, z3, yv)] = P.p({"Z1": z1}, {"X": x, "Z2": z2}) * s
    return out


# ------------------------------------------------------------------- cases

CASES: list[dict] = [
    # ---------------------------------------------------------- textbook
    dict(
        name="bow_arc",
        source="Pearl (1995); also " + SP08 + " Fig 1(a)",
        provenance="textbook",
        vertices=["X", "Y"], directed=[["X", "Y"]], bidirected=[["X", "Y"]],
        x=["X"], y=["Y"], expected=False,
        note="The archetypal non-identifiable instance.",
    ),
    dict(
        name="front_door",
        source=PEARL95,
        provenance="textbook",
        vertices=["X", "M", "Y"], directed=[["X", "M"], ["M", "Y"]], bidirected=[["X", "Y"]],
        x=["X"], y=["Y"], expected=True,
        estimand_fn=est_frontdoor,
        estimand_text="P(y|do(x)) = sum_m P(m|x) sum_x' P(y|m,x') P(x')",
        note="Front-door applies; back-door does NOT -- the only confounder of X and Y is latent, "
             "so no observed set blocks the back-door path X <-> Y.",
    ),
    dict(
        name="instrumental_variable",
        source="Pearl (2000/2009), Causality, Sec. 8.2; standard IV graph",
        provenance="textbook",
        vertices=["Z", "X", "Y"], directed=[["Z", "X"], ["X", "Y"]], bidirected=[["X", "Y"]],
        x=["X"], y=["Y"], expected=False,
        note="Not nonparametrically identifiable despite the instrument.",
    ),
    dict(
        name="markovian_chain",
        source="truncated factorisation (Markovian model)",
        provenance="textbook",
        vertices=["X", "M", "Y"], directed=[["X", "M"], ["M", "Y"]], bidirected=[],
        x=["X"], y=["Y"], expected=True,
    ),
    dict(
        name="y_not_descendant",
        source="rule 3 of do-calculus",
        provenance="textbook",
        vertices=["X", "Y"], directed=[], bidirected=[["X", "Y"]],
        x=["X"], y=["Y"], expected=True,
        note="Y is not a descendant of X, so P(y|do(x)) = P(y).",
    ),
    dict(
        name="backdoor_observed",
        source="Pearl (1993) back-door criterion",
        provenance="textbook",
        vertices=["Z", "X", "Y"], directed=[["Z", "X"], ["Z", "Y"], ["X", "Y"]], bidirected=[],
        x=["X"], y=["Y"], expected=True,
        estimand_fn=est_backdoor,
        estimand_text="P(y|do(x)) = sum_z P(z) P(y|x,z)",
    ),

    # ------------------------------- Shpitser & Pearl 2008 Fig 1: NOT identifiable
    dict(name="sp08_fig1a", source=SP08 + " Figure 1(a)", provenance="primary_figure",
         vertices=["X", "Y"], directed=[["X", "Y"]], bidirected=[["X", "Y"]],
         x=["X"], y=["Y"], expected=False),
    dict(name="sp08_fig1b", source=SP08 + " Figure 1(b)", provenance="primary_figure",
         vertices=["X", "Z", "Y"], directed=[["X", "Z"], ["Z", "Y"]], bidirected=[["X", "Z"]],
         x=["X"], y=["Y"], expected=False),
    dict(name="sp08_fig1c", source=SP08 + " Figure 1(c)", provenance="primary_figure",
         vertices=["X", "Z", "Y"], directed=[["X", "Y"], ["X", "Z"], ["Z", "Y"]],
         bidirected=[["X", "Z"]], x=["X"], y=["Y"], expected=False),
    dict(name="sp08_fig1d", source=SP08 + " Figure 1(d)", provenance="primary_figure",
         vertices=["X", "Z", "Y"], directed=[["X", "Y"], ["Z", "Y"]],
         bidirected=[["X", "Z"], ["Z", "Y"]], x=["X"], y=["Y"], expected=False),
    dict(name="sp08_fig1e", source=SP08 + " Figure 1(e)", provenance="primary_figure",
         vertices=["X", "Z", "Y"], directed=[["Z", "X"], ["X", "Y"]],
         bidirected=[["X", "Z"], ["Z", "Y"]], x=["X"], y=["Y"], expected=False),
    dict(name="sp08_fig1f", source=SP08 + " Figure 1(f)", provenance="primary_figure",
         vertices=["X", "Z", "Y"], directed=[["X", "Z"], ["Z", "Y"]],
         bidirected=[["X", "Y"], ["Z", "Y"]], x=["X"], y=["Y"], expected=False),
    dict(name="sp08_fig1g", source=SP08 + " Figure 1(g)", provenance="primary_figure",
         vertices=["X", "Z1", "Z2", "Y"],
         directed=[["X", "Z1"], ["Z1", "Y"], ["Z2", "Y"]],
         bidirected=[["X", "Z2"], ["Z1", "Z2"]], x=["X"], y=["Y"], expected=False),
    dict(name="sp08_fig1h", source=SP08 + " Figure 1(h)", provenance="primary_figure",
         vertices=["X", "Z", "W", "Y"],
         directed=[["Z", "X"], ["X", "W"], ["W", "Y"]],
         bidirected=[["X", "Z"], ["Z", "W"], ["Z", "Y"], ["X", "Y"]],
         x=["X"], y=["Y"], expected=False),

    # --------------------------------- Shpitser & Pearl 2008 Fig 2: identifiable
    dict(name="sp08_fig2a", source=SP08 + " Figure 2(a)", provenance="primary_figure",
         vertices=["X", "Y"], directed=[["X", "Y"]], bidirected=[],
         x=["X"], y=["Y"], expected=True,
         estimand_fn=est_no_confounding, estimand_text="P(y|do(x)) = P(y|x)"),
    dict(name="sp08_fig2b", source=SP08 + " Figure 2(b)", provenance="primary_figure",
         vertices=["X", "Z", "Y"], directed=[["X", "Z"], ["X", "Y"], ["Z", "Y"]],
         bidirected=[["Y", "Z"]], x=["X"], y=["Y"], expected=True),
    dict(name="sp08_fig2c", source=SP08 + " Figure 2(c)", provenance="primary_figure",
         vertices=["X", "Z", "Y"], directed=[["Z", "X"], ["Z", "Y"], ["X", "Y"]],
         bidirected=[["Z", "Y"]], x=["X"], y=["Y"], expected=True),
    dict(name="sp08_fig2d", source=SP08 + " Figure 2(d)", provenance="primary_figure",
         vertices=["X", "Z", "Y"], directed=[["Z", "X"], ["Z", "Y"], ["X", "Y"]],
         bidirected=[["X", "Z"]], x=["X"], y=["Y"], expected=True),

    # ------------------------------- Shpitser & Pearl 2006 Fig 1: joint outcome
    dict(
        name="sp06_fig1a", source=SP06 + " Figure 1(a)", provenance="primary_text",
        vertices=["W1", "W2", "X", "Y1", "Y2"],
        directed=[["W1", "X"], ["X", "Y1"], ["W2", "Y2"]],
        bidirected=[["W1", "Y1"], ["W2", "X"], ["W1", "W2"], ["W1", "Y2"]],
        x=["X"], y=["Y1", "Y2"], expected=True,
        note="Edges read from the paper's prose (dating habits / contraception / STDs / alcohol / "
             "traffic fatalities). Paper states: 'in the graph in Fig. 1 (a) the effect in question "
             "is identifiable from P(V), whereas in the graph in Fig. 1 (b) it is not.'",
    ),
    dict(
        name="sp06_fig1b", source=SP06 + " Figure 1(b)", provenance="primary_text",
        vertices=["W1", "W2", "X", "Y1", "Y2"],
        directed=[["W1", "X"], ["X", "Y1"], ["W2", "Y2"], ["W1", "W2"]],
        bidirected=[["W1", "Y1"], ["W2", "X"], ["W1", "W2"], ["W1", "Y2"]],
        x=["X"], y=["Y1", "Y2"], expected=False,
        note="Fig 1(a) plus the directed edge W1 -> W2. NOTE the direction of this pair: ADDING a "
             "directed edge destroys identifiability. Equivalently, DELETING W1->W2 from 1(b) "
             "restores it. This is the opposite of Check D as written in the brief.",
    ),

    # ------------------------------------------------- Tikka & Karvanen 2017
    dict(
        name="tikka_fig1", source=TK17 + " Figure 1 / Section 5.1", provenance="primary_text",
        vertices=["W", "X", "Z", "Y"],
        directed=[["W", "X"], ["W", "Z"], ["X", "Z"], ["Z", "Y"]],
        bidirected=[["X", "Y"]],
        x=["X"], y=["Y"], expected=True,
        estimand_fn=est_tikka_fig1,
        estimand_text=r"sum_{W,Z} P(W)P(Z|W,X) ( sum_X P(Y|W,X,Z)P(X|W) )",
        note="Graph read from the paper's R code: graph.formula(W-+X, W-+Z, X-+Z, Z-+Y, X-+Y, Y-+X) "
             "with edges 5,6 marked description='U' (i.e. the X,Y pair is one bidirected arc).",
    ),
    dict(
        name="tikka_fig5a", source=TK17 + " Figure 5(a) / Section 5.1", provenance="primary_text",
        vertices=["Z1", "X", "Z2", "Y"],
        directed=[["Z1", "X"], ["X", "Z2"], ["Z2", "Y"]],
        bidirected=[["Z1", "X"], ["Z1", "Z2"], ["Z1", "Y"], ["X", "Y"]],
        x=["X"], y=["Y"], expected=False,
        expected_hedge="C-forests of nodes {Z_1,X,Z_2} and {Z_2}",
        note="From the paper's R code, edges 4:11 marked 'U'. Paper output: "
             "'Error: Graph contains a hedge formed by C-forests of nodes: {Z_1,X,Z_2} and {Z_2}.'",
    ),
    dict(
        name="tikka_fig7_tian", source=TIAN02 + " / " + TK17 + " Figure 7", provenance="primary_text",
        vertices=["X", "Z1", "Z2", "Z3", "Y"],
        directed=[["X", "Z1"], ["Z1", "Y"], ["Z3", "Y"], ["Z2", "X"], ["Z2", "Z1"], ["Z2", "Z3"]],
        bidirected=[["X", "Y"], ["X", "Z3"], ["X", "Z2"], ["Y", "Z2"]],
        x=["X"], y=["Z1", "Z2", "Z3", "Y"], expected=True,
        estimand_fn=est_tian_fig7,
        estimand_text="Px(z1,z2,z3,y) = P(z1|x,z2) sum_x P(y,z3|x,z1,z2) P(x,z2)",
        note="Multi-outcome query. Tikka & Karvanen: 'Tian (2002) proved this effect to be "
             "identifiable, and showed that its expression is ...'.",
    ),
    dict(
        name="tikka_fig8", source=TK17 + " Figure 8 / Section 5.3", provenance="primary_text",
        vertices=["z", "x", "w", "y"],
        directed=[["z", "x"], ["z", "w"], ["x", "y"], ["w", "y"]],
        bidirected=[],
        x=["x", "w"], y=["y"], expected=True,
        estimand_fn=est_tikka_fig8,
        estimand_text="P_{x,w}(y) = P(y|x,w)",
        note="Multi-treatment query; graph from R code graph.formula(z-+x, z-+w, x-+y, w-+y).",
    ),

    # --------------------------------------------------------------- secondary
    dict(
        name="napkin", source="Pearl & Mackenzie, The Book of Why, ch.7 ('napkin problem')",
        provenance="secondary",
        vertices=["W1", "W2", "X", "Y"],
        directed=[["W1", "W2"], ["W2", "X"], ["X", "Y"]],
        bidirected=[["W1", "X"], ["W1", "Y"]],
        x=["X"], y=["Y"], expected=True,
        note="EDGE LIST NOT CONFIRMED against a primary text in this session -- taken from a "
             "secondary summary. Reported separately; excluded from the headline count.",
    ),
]


# ------------------------------------------------------------------- runner


def check_estimand(case: dict, card: int = 2) -> dict:
    """Numerically compare the published estimand to the true interventional law."""
    g = ADMG.create(case["vertices"], case["directed"], case["bidirected"])
    fn = case["estimand_fn"]
    outcomes = case["y"]
    worst = 0.0
    n_checks = 0
    errors = []
    for trial in range(N_SCM):
        scm = DiscreteSCM(g, random.Random(SEED + 1000 * trial + len(case["name"])), card=card)
        P = scm.observational()
        for vals in P.support(case["x"]):
            try:
                truth = scm.interventional(vals).as_dict(outcomes)
                est = fn(P, vals, outcomes, card)
                tot = sum(est.values())
                worst = max(worst, max_abs_diff(truth, est))
                n_checks += 1
                if abs(tot - 1.0) > 1e-9:
                    errors.append(f"trial{trial} do={vals}: estimand sums to {tot:.6f}")
            except Exception as e:  # noqa: BLE001
                errors.append(f"trial{trial} do={vals}: {type(e).__name__}: {e}")
    return dict(
        n_scms=N_SCM, n_checks=n_checks, max_abs_error=worst,
        matches=bool(worst < 1e-9 and not errors), errors=errors[:5],
    )


def check_y0_estimand(case: dict, oracle: Oracle, card: int = 2) -> dict:
    """Evaluate the expression y0 actually returns against the true interventional law.

    This is the cross-lineage check with teeth: not "y0 says identifiable" but
    "the formula y0 produced computes the right number in a model we built".
    """
    from y0_eval import estimand_table

    g = ADMG.create(case["vertices"], case["directed"], case["bidirected"])
    outcomes = case["y"]
    try:
        expr = oracle.estimand(g, case["x"], case["y"])
    except Exception as e:  # noqa: BLE001
        return dict(evaluated=False, reason=f"{type(e).__name__}: {e}")
    if expr is None:
        return dict(evaluated=False, reason="y0 returned no estimand")

    worst, n_checks, errors = 0.0, 0, []
    for trial in range(N_SCM):
        scm = DiscreteSCM(g, random.Random(SEED + 1000 * trial + len(case["name"])), card=card)
        P = scm.observational()
        for vals in P.support(case["x"]):
            try:
                truth = scm.interventional(vals).as_dict(outcomes)
                est = estimand_table(expr, P, outcomes, vals, card)
                worst = max(worst, max_abs_diff(truth, est))
                n_checks += 1
            except Exception as e:  # noqa: BLE001
                errors.append(f"trial{trial} do={vals}: {type(e).__name__}: {e}")
    return dict(
        evaluated=True, n_checks=n_checks, max_abs_error=worst,
        matches=bool(worst < 1e-9 and not errors), errors=errors[:5],
    )


def main() -> None:
    t0 = time.perf_counter()
    o = Oracle()
    rows = []
    for case in CASES:
        g = ADMG.create(case["vertices"], case["directed"], case["bidirected"])
        row = dict(
            name=case["name"], source=case["source"], provenance=case["provenance"],
            graph=str(g), query=f"P({','.join(case['y'])} | do({','.join(case['x'])}))",
            published_verdict=case["expected"], note=case.get("note"),
        )
        try:
            got = o.is_identifiable(g, case["x"], case["y"])
            row["packages_verdict"] = got
            row["verdict_matches_publication"] = got == case["expected"]
        except Exception as e:  # noqa: BLE001
            row["packages_verdict"] = f"ERROR: {type(e).__name__}: {e}"
            row["verdict_matches_publication"] = False
        if case.get("expected_hedge"):
            row["published_hedge"] = case["expected_hedge"]
            try:
                row["y0_hedge_witness"] = o.get_hedge(g, case["x"], case["y"])
            except Exception as e:  # noqa: BLE001
                row["y0_hedge_witness"] = f"ERROR: {type(e).__name__}: {e}"
        if case.get("estimand_fn"):
            row["published_estimand"] = case["estimand_text"]
            row["estimand_check"] = check_estimand(case)
        if row.get("packages_verdict") is True:
            try:
                row["y0_estimand"] = str(o.estimand(g, case["x"], case["y"]))
            except Exception as e:  # noqa: BLE001
                row["y0_estimand"] = f"ERROR: {type(e).__name__}: {e}"
            row["y0_estimand_check"] = check_y0_estimand(case, o)
        rows.append(row)

    headline = [r for r in rows if r["provenance"] != "secondary"]
    secondary = [r for r in rows if r["provenance"] == "secondary"]
    est_rows = [r for r in rows if "estimand_check" in r]
    y0_rows = [r for r in rows if r.get("y0_estimand_check", {}).get("evaluated")]
    y0_bad = [r for r in y0_rows if not r["y0_estimand_check"]["matches"]]
    y0_unevaluated = [
        dict(name=r["name"], reason=r["y0_estimand_check"]["reason"])
        for r in rows
        if "y0_estimand_check" in r and not r["y0_estimand_check"]["evaluated"]
    ]

    report = dict(
        seed=SEED, n_scms_per_estimand=N_SCM,
        n_cases_total=len(rows),
        n_cases_headline=len(headline),
        n_verdict_mismatches=sum(1 for r in headline if not r["verdict_matches_publication"]),
        verdict_mismatches=[r for r in headline if not r["verdict_matches_publication"]],
        n_published_estimands_checked=len(est_rows),
        n_published_estimand_mismatches=sum(
            1 for r in est_rows if not r["estimand_check"]["matches"]
        ),
        published_estimand_mismatches=[
            dict(name=r["name"], check=r["estimand_check"])
            for r in est_rows if not r["estimand_check"]["matches"]
        ],
        n_y0_estimands_evaluated=len(y0_rows),
        n_y0_estimand_mismatches=len(y0_bad),
        y0_estimand_mismatches=[
            dict(name=r["name"], estimand=r["y0_estimand"], check=r["y0_estimand_check"])
            for r in y0_bad
        ],
        y0_estimands_not_evaluated=y0_unevaluated,
        by_provenance={
            p: sum(1 for r in rows if r["provenance"] == p)
            for p in sorted({r["provenance"] for r in rows})
        },
        secondary_cases=secondary,
        cases=rows,
        oracle=o.stats(),
        wall_clock_seconds=round(time.perf_counter() - t0, 2),
    )
    out = ROOT / "results" / "01_canonical.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    def fmt(chk, key="matches"):
        if chk is None:
            return "-"
        if not chk.get("evaluated", True):
            return "n/a"
        return (f"OK {chk['max_abs_error']:.0e}" if chk[key]
                else f"MISMATCH {chk['max_abs_error']:.2e}")

    print(f"{'case':22s} {'prov':15s} {'pub':6s} {'pkgs':6s} {'ok':5s} "
          f"{'published-est':14s} y0-est")
    for r in rows:
        print(f"{r['name']:22s} {r['provenance']:15s} {str(r['published_verdict']):6s} "
              f"{str(r['packages_verdict']):6s} {str(r['verdict_matches_publication']):5s} "
              f"{fmt(r.get('estimand_check')):14s} {fmt(r.get('y0_estimand_check'))}")
    print()
    print(f"headline cases                  : {report['n_cases_headline']}")
    print(f"verdict mismatches              : {report['n_verdict_mismatches']}")
    print(f"published estimands checked     : {report['n_published_estimands_checked']}")
    print(f"published estimand mismatches   : {report['n_published_estimand_mismatches']}")
    print(f"y0 estimands evaluated          : {report['n_y0_estimands_evaluated']}")
    print(f"y0 estimand mismatches          : {report['n_y0_estimand_mismatches']}")
    if report["y0_estimands_not_evaluated"]:
        print(f"y0 estimands NOT evaluated      : {report['y0_estimands_not_evaluated']}")
    print(f"by provenance                   : {report['by_provenance']}")
    print(f"oracle                          : {report['oracle']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
