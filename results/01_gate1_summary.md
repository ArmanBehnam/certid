# Gate 1 — Phase 1 verification

All numbers below are copied from result files; each row names the file that produced it.
Every run used `PYTHONHASHSEED=0` and a fixed seed (20260815 unless stated).

Oracle = both `ananke-causal` 0.5.0 and `y0` 0.2.11 called on every query; disagreement raises.

---

## Checks A, B, C — `results/01_verification.json`

Instances: 994 non-identifiable ADMGs, n = 6..12 (142 per n), `p_dir=0.35`, `p_bi=0.25`,
`max_bidirected=15`. Generation acceptance rate **0.347** (2866 drawn → 994 accepted;
606 rejected for having no bidirected edge, 1266 rejected for being identifiable,
0 rejected for having no ancestor pair).

| check | what | tested | **violations** |
|---|---|---|---|
| A | upward closure: `id(G-A) ⟹ id(G-A')` for `A ⊆ A'` | 4,970 nested pairs | **0** |
| B | nonemptiness: `id(G - bidirected(G))` | 994 instances | **0** |
| C | greedy minimisation lands in `Adm`, no single deletion stays in `Adm` | 994 instances | **0** |

Check C greedy result sizes: mean 1.360; histogram `{1: 729, 2: 196, 3: 49, 4: 16, 5: 4}`.

Oracle for this run: 22,527 queries, 5,327 cache hits, 34,400 backend calls,
**0 disagreements**, 0 backend errors, 90.7 s backend time, 92.8 s wall clock.

---

## Check D — deleting a directed edge: **NO example found**

The brief predicted an example exists. Exhaustive search says it does not.

Search space: every ADMG on `V0..V(n-1)` with directed edges forward in that order
(every DAG has a topological order, so this loses nothing up to relabelling), all
ordered `(X,Y)` pairs with `Y ∈ De(X)`.

| n | graphs enumerated | (G,X,Y) triples oracle-tested | of those, identifiable in G | **witnesses found** | file |
|---|---|---|---|---|---|
| ≤4 | 4,032 | 5,714 | 5,169 | **0** | `01_checkD_n4.json` |
| 5 | 1,047,552 | 1,936,055 | 1,905,137 | **0** | `01_checkD_n5.json` |

Plus a randomised sweep at n = 5,6,7: 60,000 trials, 384,086 oracle queries, **0 witnesses**.

n=5 oracle: 9,946,767 queries, 2,693,992 cache hits, 14,505,550 backend calls,
**0 disagreements**, 0 backend errors, 1821 s wall clock on 14 workers.

### Prunings used, and their validation

Two prunings, neither heuristic:

1. **Non-descendant pairs skipped.** If `Y ∉ De(X)` then `P(y|do(x)) = P(y)` in both `G`
   and `G-e`, so no witness can live there. Verified against the oracle rather than
   assumed: 2,000 sampled non-descendant pairs at n=5, **0 violations** (n=4: 500 samples,
   0 violations).
2. **Downward closure in the bidirected mask** (Corollary 2, i.e. Check A). A witness needs
   `Q` identifiable in `G`, and that property is downward closed in the bidirected edge set,
   so every superset of a non-identifiable mask is skipped. Validated at n=4 by running
   pruned and unpruned: `triples_identifiable_in_G` = **5,169 in both**, 0 witnesses in both.
   At n=5 this skipped 4,528,457 bi-masks.

### Why no example exists

The ID algorithm's stated input assumption (Tikka & Karvanen 2017, Algorithm 1 box) is
"*G is an I-map of P*", not that G is exactly the induced graph. Under that semantics every
SCM compatible with `G-e` is compatible with `G` (it simply does not use the deleted parent),
so the model class of `G-e` is a **subset** of that of `G`. Identifiability means the map
`P(V) ↦ P(y|do(x))` is well defined on the class; if it is well defined on a class it is well
defined on every subclass. Hence:

> identifiable in `G` ⟹ identifiable in `G - e` for any directed edge `e`.

Deleting a directed edge can only ever *help*. This is an argument, not a machine-checked
proof, but it is consistent with 0 witnesses in 1.9M identifiable triples.

### The claim is true in the other direction, and it is published

The reverse direction is real and abundant:

* Harness validation: at n=3 alone, **56** instances where `Q` is *not* identifiable in `G`
  but *is* identifiable in `G-e`.
* Published: **Shpitser & Pearl (2006), Figure 1**. Fig 1(b) is Fig 1(a) plus the single
  directed edge `W1 → W2`. The paper states the effect `P_x(Y1,Y2)` "*is identifiable*" in
  1(a) and "*is not*" in 1(b). Both packages reproduce this exactly (`01_canonical.json`,
  cases `sp06_fig1a` / `sp06_fig1b`).

So the correct statement is **adding** a directed edge can destroy identifiability —
equivalently, deleting one can restore it. Check D as written in the brief asks for the
opposite and it does not occur.

---

## Expanded known-answer suite — `results/01_canonical.json`

24 headline cases (+1 secondary, reported separately). Answers taken from the papers,
never from a package's test suite or examples module.

| provenance | count | meaning |
|---|---|---|
| `textbook` | 6 | unambiguous classics, checkable by hand |
| `primary_figure` | 12 | graph transcribed from the published figure (PDF rendered), verdict from the caption |
| `primary_text` | 6 | verdict/estimand stated in running text, or graph read from the paper's own R code |
| `secondary` | 1 | edge list not confirmed against a primary source — excluded from headline |

**Verdict mismatches vs. publication: 0 / 24.**

Sources: Shpitser & Pearl (2008) JMLR 9:1941–1979 Figure 1(a–h) (all non-identifiable) and
Figure 2(a–d) (all identifiable); Shpitser & Pearl (2006) AAAI Figure 1(a),(b);
Tikka & Karvanen (2017) JSS 76(12) Figures 1, 5(a), 7, 8; Pearl (1995) front-door;
plus back-door, IV, bow arc, Markovian chain, non-descendant.

Split: **12 published non-identifiable, 12 published identifiable** (brief asked for ≥2
non-identifiable). Also includes front-door where back-door does not apply, two multi-outcome
queries, and one multi-treatment query.

**Not delivered:** the Verma-constraint graph. Could not confirm its edge list against a
primary source in this session (searched Tikka & Karvanen 2017, the causaleffect technical
report arXiv:2107.04632, and the do-search paper arXiv:2007.08189 — none define it). Omitted
rather than guessed. The napkin is included but marked `secondary` for the same reason and is
excluded from the headline count. Supply either edge list and both go in.

### Estimand checking, not just verdicts

For every case we build 5 random discrete SCMs on the transcribed graph (one latent per
bidirected edge), compute `P(y|do(x))` exactly by enumeration, and compare.

* **Published estimands: 6 checked, 6 match**, max abs error `2e-16`. This also validates
  the transcriptions — a misread edge would make the published formula wrong on our graph.
* **y0's returned estimands: 13 evaluated, 3 flagged.**

### Finding: y0's *verdicts* are sound but two of its *estimands* are wrong

This is not a verdict disagreement — ananke and y0 agree on identifiability everywhere.
It is y0 returning an expression that does not compute the effect. Confirmed by hand-coding
the expressions independently of our evaluator.

| case | y0 expression | status |
|---|---|---|
| `tikka_fig8` | `P(y \| w,x,z)` | **benign.** Exactly invariant in the free variable `z` (spread ≤ 1.1e-16) and equal to the published `P(y\|x,w)` and to truth. Tikka & Karvanen predict this: "Algorithm 1 would return P(y\|z,x,w)"; their implementation simplifies, y0 does not. Only breaks automated evaluation. |
| `tikka_fig7_tian` | `P(Z1\|X,Z2)·P(Z3\|Z2)·P(Y\|Z2,Z3)·P(Z2)` | **WRONG.** Max abs error **2.2e-2** vs truth. Tian's published estimand on the same graph matches truth at `4e-17`. |
| `napkin` | `P(Y \| X)` | **WRONG.** Over 400 random SCMs, max abs error **0.0218** (truth 0.2639 vs 0.2422). ananke returns a non-trivial functional `Φ_{X,W1,W2}(p(V);G)` with fixing order `[W2,W1,X]`. |

Impact on this project: **none for Phases 1–3**, which use only the identifiability verdict.
It does mean y0's symbolic output should not be trusted as an estimand, and it is a reason
to treat `get_hedge`'s witness cautiously (see below).

### Hedge witness does not match the published hedge

`tikka_fig5a`: the paper reports the hedge as C-forests `{Z_1,X,Z_2}` and `{Z_2}`.
y0's `Unidentifiable` args give `['[Z1, Z2, Y, X]', '{frozenset({Y})}']`. These are different
objects — y0 exposes the two c-components at ID line 5, from which a hedge is *recoverable*,
not the hedge itself. Both certify non-identifiability. Do not report y0's witness as "the
hedge" without further work.

---

## Totals so far

| quantity | value |
|---|---|
| oracle queries (all Phase 0–1 runs) | ≈ 10.4 M |
| backend calls | ≈ 15.0 M |
| **ID-implementation disagreements** | **0** |
| backend errors | 0 |
| published cases checked | 24 (+1 secondary) |
| verdict mismatches vs. publication | 0 |
