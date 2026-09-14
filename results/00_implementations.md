# 00 — ID implementation survey

**Date:** 2026-08-15
**Platform:** Windows-11-10.0.26200-SP0, Python 3.12.10 (`results/00_implementations_probe.json` → `versions`)
**Probe script:** `src/probe_implementations.py` (seed `20260815`, run with `PYTHONHASHSEED=0`)
**Raw results:** `results/00_implementations_probe.json`, `results/00_causaleffect_probe_raw.json`
**Environment lock:** `configs/requirements-main.txt`

Reproduce:

```bash
PYTHONHASHSEED=0 .venv/Scripts/python.exe src/probe_implementations.py 20000 500
```

---

## Summary

Two implementations are usable and wired into the oracle: **ananke-causal 0.5.0** and **y0 0.2.11**.
They agree on **29537 / 29537** random instances (0 disagreements, 0 errors) and on **6 / 6**
hand-encoded canonical cases. Two further candidates were evaluated and **rejected**, for
stated reasons. R was not available on this machine, so the reference R `causaleffect`
was not tested — see *Open decision* at the bottom.

| Implementation | ADMG w/ bidirected? | Hedge / witness? | Verdict |
|---|---|---|---|
| **ananke-causal 0.5.0** | Yes | No — decision only | **Use** (primary) |
| **y0 0.2.11** | Yes | Yes — partial witness | **Use** (primary) |
| dowhy 0.14 (`identify_effect_id`) | **No** | n/a | Reject — cannot express latents |
| causaleffect 0.0.2 (PyPI port) | Yes | Yes (`HedgeFound`) | Reject — crashes on 30% of instances |
| R `causaleffect` (Tikka & Karvanen) | Yes | Yes | **Not tested — R not installed** |

---

## 1. ananke-causal 0.5.0

* **Source:** Shpitser's group (JHU), <https://gitlab.com/causal/ananke>. The authoritative
  Python package for this family of algorithms.
* **Does it implement ID for ADMGs with bidirected edges?** Yes.
  `ananke.identification.OneLineID(graph, treatments, outcomes).id() -> bool`.
  This is the one-line ID algorithm (fixing / district factorisation), which is
  complete for `P(y | do(x))` in an ADMG.
* **Hedge exposed?** **No.** `OneLineID` exposes only
  `['Gystar', 'draw_swig', 'export_intermediates', 'fixing_orders', 'functional',
  'graph', 'id', 'outcomes', 'swig', 'treatments', 'ystar']`. On the bow arc, the
  failing case gives `ystar = {'Y'}` and `fixing_orders = {}` — an empty fixing order
  is the failure signal, but it is not a hedge and does not name the offending
  bidirected edges. *(`00_implementations_probe.json` → `hedge_probe`)*
* **Input format:** `ananke.graphs.ADMG(vertices=[str], di_edges=[(u,v)], bi_edges=[(u,v)])`.
  Carries isolated vertices correctly.
* **Install note:** ananke pins `numpy<2`, `pandas<2`, `statsmodels<0.14`. Those pins have
  no cp312 wheels, so a normal `pip install ananke-causal` **fails to build pandas** on
  Python 3.12. Installed with `--no-deps` against the modern stack (numpy 2.5.2,
  pandas 3.0.5, pgmpy 1.1.2, sympy 1.14.0); `ananke.identification` imports and runs
  correctly. The pins are for the estimation module, which we do not use.

## 2. y0 0.2.11

* **Source:** <https://github.com/y0-causal-inference/y0>. Implements ID, IDC, ID*, IDC*.
* **Does it implement ID for ADMGs with bidirected edges?** Yes.
  `y0.algorithm.identify.identify_outcomes(graph, treatments, outcomes)` returns a
  `y0.dsl.Expression` (the estimand) or `None` when unidentifiable.
* **Hedge exposed?** **Partially — the best witness we have.** The lower-level
  `identify()` raises `Unidentifiable(districts, districts_without_treatment)` at
  ID line 5 (`y0/algorithm/identify/id_std.py:217`; also line 57 for the root case).
  y0's own docstring at `id_std.py:202-206` states these two c-components are the pair
  from which a hedge is always recoverable. On the bow arc the witness is
  `('[Y, X]', '{frozenset({Y})}')`. This gives the C-forest pair, not the hedge's
  bidirected edge set directly; converting one to the other is our work, not the
  library's.
* **Input format:** `y0.graph.NxMixedGraph.from_str_edges(directed=[(u,v)], undirected=[(u,v)])`.
  **Caveat:** `from_str_edges` silently drops vertices with no incident edge. `src/graphs.py`
  re-adds isolated vertices after construction; the round-trip test covers this.

## 3. Cross-implementation agreement (the number that matters)

Two sweeps, one at the size range used for the probe and one covering the larger end of
the Phase-1 range (`n = 6..12`) so the agreement claim is not extrapolated:

| quantity | `n ∈ [4,9]` | `n ∈ [10,14]` |
|---|---|---|
| raw file | `00_implementations_probe.json` | `00_implementations_probe_large.json` |
| random instances requested | 20000 | 10000 |
| instances compared (rest had no ancestor pair X→…→Y) | **19537** | **10000** |
| identifiable | 12482 (63.9%) | 4346 (43.5%) |
| not identifiable | 7055 (36.1%) | 5654 (56.5%) |
| **disagreements** | **0** | **0** |
| **disagreement rate** | **0.0** | **0.0** |
| errors raised by either backend | 0 | 0 |

**Combined: 0 disagreements in 29537 comparisons.**

Instances are Erdős–Rényi ADMGs, `p_dir ∈ U(0.2,0.5)`, `p_bi ∈ U(0.1,0.4)`,
`X` a strict ancestor of `Y`, both single vertices.

```bash
PYTHONHASHSEED=0 .venv/Scripts/python.exe src/probe_implementations.py 10000 200 10 14 _large
```

### Canonical cases (`cross_check` is the evidence; these are the sanity floor)

All six are textbook results, hand-encoded here rather than lifted from any package's own
test suite, so they are not circular. Both backends match the published answer on all six:

| case | expected | ananke | y0 |
|---|---|---|---|
| bow arc `X→Y, X↔Y` | not ID | ✓ | ✓ |
| front-door `X→M→Y, X↔Y` | ID | ✓ | ✓ |
| instrumental variable `Z→X→Y, X↔Y` | not ID | ✓ | ✓ |
| Markovian chain `X→M→Y` | ID | ✓ | ✓ |
| `Y` not a descendant of `X` | ID | ✓ | ✓ |
| observed backdoor `Z→X, Z→Y, X→Y` | ID | ✓ | ✓ |

### Speed (`benchmark`, n=8 graphs, 500 calls each)

| backend | ms / call | calls / s |
|---|---|---|
| ananke | 1.037 | 964.3 |
| y0 | 1.0435 | 958.3 |

A dual-backend oracle call therefore costs ≈ 2.08 ms → **≈ 480 dual calls/s**.
This is the binding cost constraint on Phase 2; see *Cost note* below.

---

## 4. Rejected: dowhy 0.14

`dowhy.causal_identifier.identify_effect_id(graph, action_nodes, outcome_nodes)` implements
the ID algorithm from Shpitser's thesis, but its signature takes **a plain
`networkx.DiGraph` with no way to mark a node unobserved**. It therefore cannot express an
ADMG.

Evidence — bow arc written with an explicit latent `U` (`U→X`, `U→Y`, `X→Y`), truth is
*not identifiable*:

```
>>> identify_effect_id(nx.DiGraph([('U','X'),('U','Y'),('X','Y')]), 'X', 'Y')
Sum over {U}:
        Predictor: P(U)
        Predictor: P(Y|U,X)
```

It returns the back-door estimand that requires measuring `U`. This is not a bug — it is
answering the fully-observed question. Unusable as a cross-check for our setting.
It would also have downgraded numpy 2.5.2→2.4.6 and scipy 1.18→1.15.3 in the main venv.

## 5. Rejected: causaleffect 0.0.2 (PyPI, Python port)

An unmaintained Python port of Tikka & Karvanen's R package. It *does* expose a hedge:
`causaleffect.id.HedgeFound(g1, g2)` carries the two C-forests. Attractive on paper.

Measured on 500 shared instances (`src/thirdparty/`, raw in `results/00_causaleffect_probe_raw.json`):

| outcome | consensus says | count |
|---|---|---|
| returned an estimand (→ identifiable) | identifiable | 301 |
| `HedgeFound` (→ not identifiable) | not identifiable | 49 |
| **`igraph InternalError` (no verdict)** | not identifiable | **150** |

* Clean verdicts: **350 / 500**. Of those, agreement with the ananke/y0 consensus is
  **350 / 350**. It never contradicted the other two.
* On the remaining **150 / 500 (30%)** it crashes with
  `igraph._igraph.InternalError: Error at src/constructors/adjacency.c:350: Edge counts
  should be non-negative, found -1`.

**Root cause** (traceback confirmed): `causaleffect/graph.py:34`,
`get_directed_bidirected_graphs` → `Graph.Adjacency(adj_dir.tolist())`, reached from
`id.py:62` on the subgraph `G_x`. The port's adjacency encoding puts `-1` in the matrix
for bidirected edges and the encoding breaks after an induced subgraph is taken. This is
**a bug on the algorithm path, not in error formatting** — I first hypothesised the crash
was inside `HedgeFound.__init__`'s call to `printGraph`, patched that out, and the 150
failures were unchanged. So there is no cheap fix.

**Why this disqualifies it as an oracle:** the crash happens *before* the algorithm reaches
a verdict, so a crash carries no information. It is true that all 150 crashes fell on
instances the consensus calls non-identifiable, but that is an observed correlation on one
graph population (denser bidirected structure makes both crashing and non-identifiability
more likely), **not** a licence to read "crash ⟹ not identifiable". Doing so would be
manufacturing verdicts.

Separately, its `createGraph` string parser is fragile: it splits `"AB->CD"` into
`A` / `BCD`, and mis-parses `"V1->V10"` because one name is a prefix of the other. Vertex
names must be same-length letter+digits (`V00`…`V11`). The probe used zero-padded names.

---

## Open decision for you

**1. Should I install R to get the reference `causaleffect`?**
R is not on this machine (`where R` → not found), so the Tikka & Karvanen reference
implementation was not tested. It is the most authoritative of the candidates and returns
hedges directly (`causal.effect(..., steps = TRUE)`). Getting it means installing R
system-wide plus `rpy2` — a real change to your machine, so I have not done it unilaterally.

* It is **not required by the brief**: we have two working implementations, one of which
  exposes a witness.
* It would cost roughly an hour of setup, and R↔Python marshalling per call would be far
  slower than 1 ms — likely unusable as a per-call oracle, so its realistic role is a
  **third cross-check on a sample**, not a third voice on every call.

My recommendation: **skip R for now**, proceed with ananke + y0, and revisit only if
Phase 1 or Phase 2 turns up anything suspicious. Say the word if you want it installed.

**2. Cost note that will shape Phase 2 (flagging now, not asking now).**
At ≈480 dual-oracle calls/s, a fully exhaustive Phase-2 sweep — all `2^15 = 32768` subsets
× 500 instances/cell — is ≈ 19 hours *per cell*. My plan is to compute the same answer
using upward-closure pruning (a set's membership is implied by a known subset/superset),
log the exact number of true oracle calls, and separately validate the pruned enumeration
against a genuinely exhaustive run on a subsample of small-`k` instances. Pruning uses the
Corollary-2 property that Phase 1 Check A verifies first, so the ordering is safe. I will
report both counts. I will raise this again with concrete timings at Gate 2 rather than
silently reducing the grid.

---

## Gate 0 status

Requirement was **at least two working implementations**, with hedges from at least one
being optional. Met: ananke (decision) + y0 (decision + partial witness), 0 disagreements
in 29537 comparisons. Awaiting your go-ahead before starting Phase 1.
