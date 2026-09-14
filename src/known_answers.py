"""Hand-encoded known-answer set with verdicts taken from published papers.

PROVENANCE RULE: every `expected` value in this file is the verdict *stated in a
paper*, not a value produced by any software package. Graph structures were read
off the published figures (rendered from the source PDFs at high resolution) or
transcribed from R code printed in the paper. No case here was lifted from any
package's test suite or example library.

This set exists to catch a shared-lineage error: ananke and y0 are both Python
transcriptions of the same Shpitser-Pearl pseudocode, so their agreeing with each
other is weak evidence. Agreement with an independently published verdict is not.

Fields:
  name       - identifier
  source     - citation, precise enough to check
  locator    - figure / code block within the source
  vertices, directed, bidirected - the ADMG
  treatments, outcomes - the query P(outcomes | do(treatments))
  expected   - True = paper says identifiable, False = paper says not identifiable
  quote      - verbatim words from the source establishing `expected`
  estimand   - the estimand printed in the paper, if any (else None)
  notes      - anything a reader needs in order to check the transcription
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# A. Textbook canonical cases.
#    Unambiguous, independently checkable by hand, encoded from first principles.
# ---------------------------------------------------------------------------

CANONICAL = [
    dict(
        name="bow_arc",
        source="Pearl (1995), Biometrika 82(4); Pearl (2009) Causality, 2nd ed.",
        locator="the bow arc / bow pattern",
        vertices=["X", "Y"], directed=[["X", "Y"]], bidirected=[["X", "Y"]],
        treatments=["X"], outcomes=["Y"], expected=False,
        quote="The archetypal non-identifiable instance; standard textbook result.",
        estimand=None,
        notes="Also appears as Shpitser & Pearl (2008) Fig 1(a); kept separately.",
    ),
    dict(
        name="front_door",
        source="Pearl (1995), Biometrika 82(4)",
        locator="front-door criterion",
        vertices=["X", "M", "Y"], directed=[["X", "M"], ["M", "Y"]], bidirected=[["X", "Y"]],
        treatments=["X"], outcomes=["Y"], expected=True,
        quote="Front-door criterion; P(y|do(x)) has the standard closed form.",
        estimand="sum_m P(m|x) sum_x' P(y|m,x') P(x')",
        notes="Back-door FAILS here (X<->Y cannot be blocked); front-door applies. "
              "This is the requested 'front-door applies but back-door does not' case.",
    ),
    dict(
        name="instrumental_variable",
        source="Pearl (2009) Causality, 2nd ed., ch. 8; Balke & Pearl (1997)",
        locator="IV graph",
        vertices=["Z", "X", "Y"], directed=[["Z", "X"], ["X", "Y"]], bidirected=[["X", "Y"]],
        treatments=["X"], outcomes=["Y"], expected=False,
        quote="P(y|do(x)) is not nonparametrically identifiable in the IV graph "
              "(only bounds, or point identification under extra assumptions).",
        estimand=None, notes="",
    ),
    dict(
        name="markovian_chain",
        source="Pearl (2009) Causality, 2nd ed., truncated factorisation",
        locator="Markovian model",
        vertices=["X", "M", "Y"], directed=[["X", "M"], ["M", "Y"]], bidirected=[],
        treatments=["X"], outcomes=["Y"], expected=True,
        quote="Every causal effect is identifiable in a Markovian model.",
        estimand=None, notes="",
    ),
    dict(
        name="y_not_descendant",
        source="Pearl (2009) Causality, 2nd ed., rule 3 of do-calculus",
        locator="non-descendant outcome",
        vertices=["X", "Y"], directed=[], bidirected=[["X", "Y"]],
        treatments=["X"], outcomes=["Y"], expected=True,
        quote="Y is not a descendant of X, so P(y|do(x)) = P(y).",
        estimand="P(y)", notes="",
    ),
    dict(
        name="backdoor_observed",
        source="Pearl (1993, 1995); back-door criterion",
        locator="back-door adjustment",
        vertices=["Z", "X", "Y"], directed=[["Z", "X"], ["Z", "Y"], ["X", "Y"]], bidirected=[],
        treatments=["X"], outcomes=["Y"], expected=True,
        quote="Z satisfies the back-door criterion relative to (X,Y).",
        estimand="sum_z P(y|x,z) P(z)", notes="",
    ),
]

# ---------------------------------------------------------------------------
# B. Shpitser & Pearl (2008), JMLR 9:1941-1979,
#    "Complete Identification Methods for the Causal Hierarchy".
#
#    Figure 1 caption, verbatim: "Causal graphs where P(y|do(x)) is not identifiable"
#    Figure 2 caption, verbatim: "Causal graphs admitting identifiable effect P(y|do(x))"
#
#    The brief asked for Shpitser & Pearl (2006). This is the peer-reviewed journal
#    version by the same authors covering the same algorithm; the figures carry the
#    verdicts explicitly in their captions, which the 2006 AAAI version does not do
#    as cleanly. Substitution is deliberate and noted in the report.
#
#    Structures read from the figures rendered at 600-1600 dpi from the JMLR PDF.
#    Dashed arcs with two arrowheads = bidirected; solid single-headed = directed.
# ---------------------------------------------------------------------------

_SP08 = "Shpitser & Pearl (2008), JMLR 9:1941-1979"
_SP08_F1_QUOTE = "Causal graphs where P(y|do(x)) is not identifiable"
_SP08_F2_QUOTE = "Causal graphs admitting identifiable effect P(y|do(x))"

SHPITSER_PEARL_2008 = [
    dict(name="sp2008_fig1a", source=_SP08, locator="Figure 1(a)",
         vertices=["X", "Y"], directed=[["X", "Y"]], bidirected=[["X", "Y"]],
         treatments=["X"], outcomes=["Y"], expected=False, quote=_SP08_F1_QUOTE,
         estimand=None, notes="Same graph as the bow arc."),
    dict(name="sp2008_fig1b", source=_SP08, locator="Figure 1(b)",
         vertices=["X", "Z", "Y"], directed=[["X", "Z"], ["Z", "Y"]], bidirected=[["X", "Z"]],
         treatments=["X"], outcomes=["Y"], expected=False, quote=_SP08_F1_QUOTE,
         estimand=None, notes=""),
    dict(name="sp2008_fig1c", source=_SP08, locator="Figure 1(c)",
         vertices=["X", "Z", "Y"], directed=[["X", "Y"], ["X", "Z"], ["Z", "Y"]],
         bidirected=[["X", "Z"]],
         treatments=["X"], outcomes=["Y"], expected=False, quote=_SP08_F1_QUOTE,
         estimand=None, notes=""),
    dict(name="sp2008_fig1d", source=_SP08, locator="Figure 1(d)",
         vertices=["X", "Z", "Y"], directed=[["X", "Y"], ["Z", "Y"]],
         bidirected=[["X", "Z"], ["Z", "Y"]],
         treatments=["X"], outcomes=["Y"], expected=False, quote=_SP08_F1_QUOTE,
         estimand=None, notes=""),
    dict(name="sp2008_fig1e", source=_SP08, locator="Figure 1(e)",
         vertices=["X", "Z", "Y"], directed=[["Z", "X"], ["X", "Y"]],
         bidirected=[["X", "Z"], ["Z", "Y"]],
         treatments=["X"], outcomes=["Y"], expected=False, quote=_SP08_F1_QUOTE,
         estimand=None, notes=""),
    dict(name="sp2008_fig1f", source=_SP08, locator="Figure 1(f)",
         vertices=["X", "Z", "Y"], directed=[["X", "Z"], ["Z", "Y"]],
         bidirected=[["X", "Y"], ["Z", "Y"]],
         treatments=["X"], outcomes=["Y"], expected=False, quote=_SP08_F1_QUOTE,
         estimand=None, notes=""),
    dict(name="sp2008_fig1g", source=_SP08, locator="Figure 1(g)",
         vertices=["X", "Z1", "Z2", "Y"],
         directed=[["X", "Z1"], ["Z1", "Y"], ["Z2", "Y"]],
         bidirected=[["X", "Z2"], ["Z1", "Z2"]],
         treatments=["X"], outcomes=["Y"], expected=False, quote=_SP08_F1_QUOTE,
         estimand=None, notes=""),
    dict(name="sp2008_fig1h", source=_SP08, locator="Figure 1(h)",
         vertices=["X", "Z", "W", "Y"],
         directed=[["Z", "X"], ["X", "W"], ["W", "Y"]],
         bidirected=[["Z", "X"], ["Z", "W"], ["Z", "Y"], ["X", "Y"]],
         treatments=["X"], outcomes=["Y"], expected=False, quote=_SP08_F1_QUOTE,
         estimand=None, notes=""),

    dict(name="sp2008_fig2a", source=_SP08, locator="Figure 2(a)",
         vertices=["X", "Y"], directed=[["X", "Y"]], bidirected=[],
         treatments=["X"], outcomes=["Y"], expected=True, quote=_SP08_F2_QUOTE,
         estimand=None, notes=""),
    dict(name="sp2008_fig2b", source=_SP08, locator="Figure 2(b)",
         vertices=["X", "Z", "Y"], directed=[["X", "Z"], ["X", "Y"], ["Z", "Y"]],
         bidirected=[["Y", "Z"]],
         treatments=["X"], outcomes=["Y"], expected=True, quote=_SP08_F2_QUOTE,
         estimand=None, notes=""),
    dict(name="sp2008_fig2c", source=_SP08, locator="Figure 2(c)",
         vertices=["X", "Z", "Y"], directed=[["Z", "X"], ["Z", "Y"], ["X", "Y"]],
         bidirected=[["Z", "Y"]],
         treatments=["X"], outcomes=["Y"], expected=True, quote=_SP08_F2_QUOTE,
         estimand=None, notes=""),
    dict(name="sp2008_fig2d", source=_SP08, locator="Figure 2(d)",
         vertices=["X", "Z", "Y"], directed=[["Z", "X"], ["Z", "Y"], ["X", "Y"]],
         bidirected=[["X", "Z"]],
         treatments=["X"], outcomes=["Y"], expected=True, quote=_SP08_F2_QUOTE,
         estimand=None,
         notes="Same directed part as fig2(c); differs only in which pair is confounded."),
    dict(name="sp2008_fig2e", source=_SP08, locator="Figure 2(e)",
         vertices=["X", "Z", "Y"], directed=[["X", "Z"], ["Z", "Y"]],
         bidirected=[["X", "Y"]],
         treatments=["X"], outcomes=["Y"], expected=True, quote=_SP08_F2_QUOTE,
         estimand=None, notes="The front-door graph."),
    dict(name="sp2008_fig2f", source=_SP08, locator="Figure 2(f)",
         vertices=["X", "Z1", "Z2", "Y"],
         directed=[["X", "Z1"], ["X", "Y"], ["Z1", "Z2"], ["Z1", "Y"], ["Z2", "Y"]],
         bidirected=[["X", "Z2"], ["Z1", "Y"]],
         treatments=["X"], outcomes=["Y"], expected=True, quote=_SP08_F2_QUOTE,
         estimand=None, notes=""),
    # Figure 2(g) is DELIBERATELY OMITTED. Its bidirected structure could not be read
    # with certainty from the published figure even at 1600 dpi: the number of dashed
    # endpoints at X, Z2, Z3 and Y is ambiguous. Encoding a guess would defeat the
    # purpose of this file.
]

# ---------------------------------------------------------------------------
# C. Tikka & Karvanen (2017), JSS 76(12),
#    "Identifying Causal Effects with the R Package causaleffect".
#
#    Structures transcribed from the igraph `graph.formula` calls printed in the
#    paper. In that encoding a bidirected edge U<->V is written as the *pair* of
#    directed edges U-+V, V-+U whose indices are then given description "U".
#    The index arithmetic is spelled out per case in `notes` so it can be rechecked.
# ---------------------------------------------------------------------------

_TK17 = "Tikka & Karvanen (2017), JSS 76(12), 'Identifying Causal Effects with the R Package causaleffect'"

TIKKA_KARVANEN_2017 = [
    dict(name="tk2017_fig1", source=_TK17, locator="Figure 1 / Section 5.1 R code",
         vertices=["W", "X", "Z", "Y"],
         directed=[["W", "X"], ["W", "Z"], ["X", "Z"], ["Z", "Y"]],
         bidirected=[["X", "Y"]],
         treatments=["X"], outcomes=["Y"], expected=True,
         quote="causal.effect(y='Y', x='X', z=NULL, G=fig1) returns an expression "
               "(no error), i.e. the effect is identifiable.",
         estimand=r"\left(\sum_{W,Z}P(W)P(Z|W,X)\left(\sum_{X}P(Y|W,X,Z)P(X|W)\right)\right)",
         notes="graph.formula(W-+X, W-+Z, X-+Z, Z-+Y, X-+Y, Y-+X); edges 5,6 marked "
               "'U' -> the pair (X-+Y, Y-+X) is the single bidirected edge X<->Y. "
               "Back-door fails on X<->Y; identification goes through Z."),
    dict(name="tk2017_fig5a", source=_TK17, locator="Figure 5(a) / Section 5.1 R code",
         vertices=["Z1", "X", "Z2", "Y"],
         directed=[["Z1", "X"], ["X", "Z2"], ["Z2", "Y"]],
         bidirected=[["Z1", "X"], ["Z1", "Z2"], ["Z1", "Y"], ["X", "Y"]],
         treatments=["X"], outcomes=["Y"], expected=False,
         quote="Error: Graph contains a hedge formed by C-forests of nodes: "
               "{Z_1,X,Z_2} and {Z_2}.",
         estimand=None,
         notes="graph.formula(Z_1-+X, X-+Z_2, Z_2-+Y, Z_1-+X, X-+Z_1, Z_1-+Z_2, "
               "Z_2-+Z_1, Z_1-+Y, Y-+Z_1, X-+Y, Y-+X); edges 4:11 marked 'U' -> pairs "
               "(4,5)=Z1<->X, (6,7)=Z1<->Z2, (8,9)=Z1<->Y, (10,11)=X<->Y. "
               "The paper prints the hedge, so this case also tests the witness."),
    dict(name="tk2017_fig7", source=_TK17 + "; result attributed to Tian (2002)",
         locator="Figure 7 / Section 5.2 R code",
         vertices=["X", "Z1", "Z2", "Z3", "Y"],
         directed=[["X", "Z1"], ["Z1", "Y"], ["Z3", "Y"], ["Z2", "X"], ["Z2", "Z1"],
                   ["Z2", "Z3"]],
         bidirected=[["X", "Y"], ["X", "Z3"], ["X", "Z2"], ["Y", "Z2"]],
         treatments=["X"], outcomes=["Z1", "Z2", "Z3", "Y"], expected=True,
         quote="Tian (2002) proved this effect to be identifiable, and showed that its "
               "expression is Px(z1,z2,z3,y) = P(z1|x,z2) sum_x P(y,z3|x,z1,z2)P(x,z2).",
         estimand="P(z1|x,z2) sum_x P(y,z3|x,z1,z2) P(x,z2)",
         notes="graph.formula(X-+Z_1, Z_1-+Y, Z_3-+Y, Z_2-+X, Z_2-+Z_1, Z_2-+Z_3, X-+Y, "
               "Y-+X, X-+Z_3, Z_3-+X, X-+Z_2, Z_2-+X, Y-+Z_2, Z_2-+Y); edges 7:14 'U' -> "
               "(7,8)=X<->Y, (9,10)=X<->Z3, (11,12)=X<->Z2, (13,14)=Y<->Z2. "
               "Multi-outcome query. NOTE: the paper says causaleffect's own returned "
               "expression is 'more cumbersome' than Tian's but correct, so a SYNTACTIC "
               "estimand comparison is expected to fail here; only numeric equality is "
               "meaningful."),
    dict(name="tk2017_fig8", source=_TK17, locator="Figure 8 / Section 5.3 R code",
         vertices=["z", "x", "w", "y"],
         directed=[["z", "x"], ["z", "w"], ["x", "y"], ["w", "y"]],
         bidirected=[],
         treatments=["x", "w"], outcomes=["y"], expected=True,
         quote="The function returns P(y|x,w) even though Algorithm 1 would return "
               "P(y|z,x,w).",
         estimand="P(y|x,w)",
         notes="graph.formula(z-+x, z-+w, x-+y, w-+y); no 'U' description set, so all "
               "four edges are directed and the graph is Markovian. Joint intervention."),
]

# ---------------------------------------------------------------------------
# D. The Napkin graph.
#    Guo, Liu, Benkeser & Nabi (2026), "Causal Inference with the Napkin Graph",
#    arXiv:2512.19861v2. Figure 1(a).
#
#    The paper gives the latent DAG; the ADMG below is its latent projection:
#      "the path X <- U1 -> W <- U2 -> Y forms a collider at W"  =>  W<->X, W<->Y
#    plus observed W -> Z -> X -> Y.
#
#    Caution on lineage: R. Nabi is an ananke author. The napkin's identifiability is
#    however far older (Pearl & Mackenzie 2018) and this paper derives the functional
#    independently by do-calculus / semiparametric theory rather than by running ID.
# ---------------------------------------------------------------------------

_NAPKIN = "Guo, Liu, Benkeser & Nabi (2026), arXiv:2512.19861v2, Figure 1(a) and Lemma 1"

NAPKIN = [
    dict(name="napkin_marginal", source=_NAPKIN, locator="Figure 1(a), Lemma 1",
         vertices=["W", "Z", "X", "Y"],
         directed=[["W", "Z"], ["Z", "X"], ["X", "Y"]],
         bidirected=[["W", "X"], ["W", "Y"]],
         treatments=["X"], outcomes=["Y"], expected=True,
         quote="Even though P(Y_x, Z, W) is not identifiable in the Napkin model, "
               "do-calculus proves that the marginal distribution P(Y_x) is identifiable.",
         estimand="ratio of two g-formulas: "
                  "[sum_w p(y|x,z,w) p(x|z,w) p(w)] / [sum_w p(x|z,w) p(w)], any z",
         notes="Latent projection of the paper's Figure 1(a). Back-door fails (collider "
               "at W, M-bias), front-door fails (no observed mediator), primal fixability "
               "fails (X and Y in the same district)."),
    dict(name="napkin_joint", source=_NAPKIN, locator="Figure 1(a), Section 1",
         vertices=["W", "Z", "X", "Y"],
         directed=[["W", "Z"], ["Z", "X"], ["X", "Y"]],
         bidirected=[["W", "X"], ["W", "Y"]],
         treatments=["X"], outcomes=["Y", "Z", "W"], expected=False,
         quote="X and Y belong to the same latent component, so primal fixability fails, "
               "concluding that P(Y_x, Z, W) is not identified (Tian & Pearl 2002).",
         estimand=None,
         notes="Same graph as napkin_marginal, different query. This pair is a sharp test: "
               "the joint is NOT identifiable while the marginal IS. Getting both right "
               "requires the query to actually matter, not just the graph."),
]

# ---------------------------------------------------------------------------
# E. The Verma "P" graph.
#    Shpitser & Pearl, "Dormant Independence" (AAAI 2008 / UCLA TR R-340), Figure 1(a).
# ---------------------------------------------------------------------------

_VERMA = "Shpitser & Pearl, 'Dormant Independence', UCLA Tech Report R-340, Figure 1(a)"

VERMA = [
    dict(name="verma_p_graph", source=_VERMA, locator="Figure 1(a), 'the P graph'",
         vertices=["X", "W", "Z", "Y"],
         directed=[["X", "W"], ["W", "Z"], ["Z", "Y"]],
         bidirected=[["W", "Y"]],
         treatments=["Z"], outcomes=["X", "W", "Y"], expected=True,
         quote="The distribution of the unfixed observables in this submodel, Pz(x,w,y), "
               "is identifiable from P(x,w,z,y) and equals to P(y|z,w,x)P(w|x)P(x) "
               "[Tian & Pearl, 2002a].",
         estimand="P(y|z,w,x) P(w|x) P(x)",
         notes="The graph carrying the original Verma constraint: sum_w P(y|z,w,x)P(w|x) "
               "is a function of y and z only. Query intervenes on Z, not on X."),
]

ALL_CASES = CANONICAL + SHPITSER_PEARL_2008 + TIKKA_KARVANEN_2017 + NAPKIN + VERMA


def by_name() -> dict:
    return {c["name"]: c for c in ALL_CASES}


if __name__ == "__main__":
    from collections import Counter

    print(f"{len(ALL_CASES)} known-answer cases")
    print("  identifiable    :", sum(1 for c in ALL_CASES if c["expected"]))
    print("  NOT identifiable:", sum(1 for c in ALL_CASES if not c["expected"]))
    print("  with estimand   :", sum(1 for c in ALL_CASES if c["estimand"]))
    names = Counter(c["name"] for c in ALL_CASES)
    dupes = [n for n, k in names.items() if k > 1]
    assert not dupes, f"duplicate names: {dupes}"
    for group, label in [(CANONICAL, "canonical"), (SHPITSER_PEARL_2008, "Shpitser&Pearl08"),
                         (TIKKA_KARVANEN_2017, "Tikka&Karvanen17"), (NAPKIN, "Napkin"),
                         (VERMA, "Verma")]:
        print(f"  {label:18s} {len(group)}")
