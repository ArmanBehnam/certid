"""Real-world case studies: published DAGs with latent variables, run through the
full pipeline -- latent projection, both ID implementations, frontier, and a
numerical estimand check where the authors state an estimand.

Every graph here is transcribed from the authors' own figure or prose and the
source is recorded per candidate. Edges whose presence could not be settled from
the primary source are listed under `uncertain` and evaluated as VARIANTS so the
report can say whether any conclusion depends on them.

Run:  python src/case_study.py
"""

from __future__ import annotations

import itertools
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from estimand_dsl import compare_dsl_to_truth, parse  # noqa: E402
from frontier import frontier_pruned  # noqa: E402
from graphs import ADMG  # noqa: E402
from oracle import Oracle, _ananke_identifiable, _y0_identifiable  # noqa: E402
from scm import make_scm  # noqa: E402
from semisynthetic import latent_project  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [101, 102, 103, 104, 105]


# ---------------------------------------------------------------- candidates
#
# Each candidate is a DAG over observed + latent vertices exactly as the authors
# drew it. `latent` names the vertices the authors mark unmeasured. The ADMG we
# analyse is the latent projection onto the observed vertices.

ROBINS_2000_BASE = dict(
    source=(
        "Robins JM, Hernán MA, Brumback B. Marginal structural models and causal "
        "inference in epidemiology. Epidemiology 2000;11(5):550-560. Figure 1. "
        "Companion applied paper: Hernán, Brumback, Robins, same issue, 561-570 "
        "(zidovudine and HIV survival)."
    ),
    figure_read_from="scanned PDF page 551, rendered at 6x and read directly",
    variables=dict(
        L0="measured risk factors at time 0 (CD4, WBC, haematocrit, AIDS dx, symptoms)",
        A0="zidovudine (AZT) treatment at time 0",
        L1="measured risk factors at time 1",
        A1="zidovudine treatment at time 1",
        Y="outcome at end of follow-up (e.g. undetectable HIV RNA)",
        U0="ALL unmeasured causal risk factors for Y at time 0 (authors' definition)",
        U1="ALL unmeasured causal risk factors for Y at time 1",
    ),
    latent={"U0", "U1"},
    target="P(Y | do(A0, A1)) -- the joint effect of the treatment regime; "
           "also P(Y | do(A1)) and P(Y | do(A0)) for comparison",
)

# Figure 1a: arrows FROM the unmeasured U INTO treatment are present.
ROBINS_1A_EDGES = [
    ("U0", "L0"), ("U0", "A0"), ("U0", "L1"), ("U0", "U1"), ("U0", "A1"), ("U0", "Y"),
    ("L0", "A0"), ("L0", "L1"), ("L0", "A1"), ("L0", "Y"),
    ("A0", "L1"), ("A0", "A1"), ("A0", "U1"),
    ("U1", "L1"), ("U1", "A1"), ("U1", "Y"),
    ("L1", "A1"), ("L1", "Y"),
    ("A1", "Y"),
]
# Figure 1b: "differs from Figure 1a only in that the arrows from the unmeasured
# causal risk factors into the treatment variables have been removed."
ROBINS_1B_EDGES = [e for e in ROBINS_1A_EDGES if not (e[0] in ("U0", "U1") and e[1] in ("A0", "A1"))]

# Edges I could not settle from the scan. Evaluated as variants.
ROBINS_UNCERTAIN = [("A0", "Y"), ("L0", "U1")]

CANDIDATES = {
    "robins2000_fig1a": dict(ROBINS_2000_BASE, name="Robins, Hernán & Brumback 2000, Fig. 1a",
                             edges=ROBINS_1A_EDGES, uncertain=ROBINS_UNCERTAIN,
                             authors_claim="treatment confounded by unmeasured U; effect NOT estimable without further assumptions"),
    "robins2000_fig1b": dict(ROBINS_2000_BASE, name="Robins, Hernán & Brumback 2000, Fig. 1b",
                             edges=ROBINS_1B_EDGES, uncertain=ROBINS_UNCERTAIN,
                             authors_claim="'no unmeasured confounders given the measured confounders L_k': effect "
                                           "estimable by IPTW / the g-formula; standard regression adjustment for L1 is biased"),
}

QUERIES = [(["A0", "A1"], ["Y"]), (["A1"], ["Y"]), (["A0"], ["Y"])]

# Authors' estimand for Fig 1b, P(y | do(a0,a1)): the g-formula
#   sum_{l0,l1} P(y | l0,a0,l1,a1) P(l1 | l0,a0) P(l0)
G_FORMULA_JOINT = {
    "type": "sum", "over": ["L0", "L1"],
    "body": {"type": "product", "factors": [
        {"type": "p", "vars": ["Y"], "given": ["L0", "A0", "L1", "A1"]},
        {"type": "p", "vars": ["L1"], "given": ["L0", "A0"]},
        {"type": "p", "vars": ["L0"], "given": []},
    ]},
}
# The naive alternative the paper says is WRONG: adjust for everything, incl. L1
NAIVE_ADJUST_JOINT = {
    "type": "sum", "over": ["L0", "L1"],
    "body": {"type": "product", "factors": [
        {"type": "p", "vars": ["Y"], "given": ["L0", "A0", "L1", "A1"]},
        {"type": "p", "vars": ["L0", "L1"], "given": []},
    ]},
}


def project(cand: dict, extra_edges=()) -> ADMG:
    edges = list(cand["edges"]) + list(extra_edges)
    verts = sorted({v for e in edges for v in e})
    return latent_project(verts, edges, set(cand["latent"]))


def check_estimand(g: ADMG, node: dict, do_vars: list[str], y: str) -> dict:
    order = list(g.vertices)
    parse(node, order)
    diffs = []
    for s in SEEDS:
        scm = make_scm(g, seed=s, n_levels=2)
        do = {v: 1 for v in do_vars}
        r = compare_dsl_to_truth(node, scm.observational(), order, do, [y],
                                 scm.interventional(do, [y]))
        if r.get("ok"):
            diffs.append(r["max_abs_diff"])
    return dict(n_scms=len(diffs), max_abs_diff=max(diffs) if diffs else None,
                matches=bool(diffs) and max(diffs) < 1e-9)


def analyse(key: str, cand: dict) -> dict:
    out = dict(key=key, name=cand["name"], source=cand["source"],
               figure_read_from=cand["figure_read_from"],
               authors_claim=cand["authors_claim"], variants={})
    # every subset of the uncertain edges is a variant
    unc = cand.get("uncertain", [])
    for r in range(len(unc) + 1):
        for extra in itertools.combinations(unc, r):
            g = project(cand, extra)
            o = Oracle()
            v = dict(
                extra_edges=[list(e) for e in extra],
                admg=dict(vertices=list(g.vertices),
                          directed=[f"{a}->{b}" for a, b in g.directed],
                          bidirected=[f"{a}<->{b}" for a, b in g.bidirected]),
                queries={},
            )
            for x, y in QUERIES:
                q = f"P({y[0]} | do({','.join(x)}))"
                a = _ananke_identifiable(g, x, y)
                yy = _y0_identifiable(g, x, y)
                row = dict(ananke=a, y0=yy, agree=a == yy)
                if a and yy:
                    row["identifiable"] = True
                    if x == ["A0", "A1"] and key.endswith("1b"):
                        row["g_formula_matches_truth"] = check_estimand(
                            g, G_FORMULA_JOINT, x, y[0])
                        row["naive_full_adjustment_matches_truth"] = check_estimand(
                            g, NAIVE_ADJUST_JOINT, x, y[0])
                elif not a and not yy:
                    row["identifiable"] = False
                    fr = frontier_pruned(g, x, y, o)
                    els = [sorted(f"{g.bidirected[b][0]}<->{g.bidirected[b][1]}"
                                  for b in range(fr.k) if m >> b & 1)
                           for m in fr.frontier]
                    row["frontier"] = dict(
                        k=fr.k, n_elements=len(els), sizes=fr.sizes,
                        elements=els, oracle_queries=fr.oracle_queries)
                else:
                    row["identifiable"] = "DISAGREEMENT"
                v["queries"][q] = row
            out["variants"]["+".join(f"{a}->{b}" for a, b in extra) or "base"] = v
    return out


def main() -> None:
    results = {k: analyse(k, c) for k, c in CANDIDATES.items()}
    dest = ROOT / "results" / "12_case_study_candidates.json"
    dest.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for k, r in results.items():
        print("=" * 78)
        print(r["name"])
        for vk, v in r["variants"].items():
            print(f"  variant [{vk}]  bidirected: {', '.join(v['admg']['bidirected'])}")
            for q, row in v["queries"].items():
                s = f"    {q:22s} ananke={row['ananke']!s:5} y0={row['y0']!s:5}"
                if row["identifiable"] is False:
                    f = row["frontier"]
                    s += f"  NOT ID -> frontier |F|={f['n_elements']} sizes={f['sizes']}"
                elif row["identifiable"] is True:
                    s += "  IDENTIFIABLE"
                    if "g_formula_matches_truth" in row:
                        s += (f"  g-formula diff={row['g_formula_matches_truth']['max_abs_diff']:.2e}"
                              f"  naive-adjust diff={row['naive_full_adjustment_matches_truth']['max_abs_diff']:.2e}")
                print(s)
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
