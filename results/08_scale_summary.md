# The scale experiment

The one untested axis. Identification is polynomial, so certified labels stay free
at any size; every previous number was at mean 8.85 vertices.

Model: `gemini-3.7-flash`, temperature 0, 32768 output tokens, run 2026-08-18.
`gemini-3.1-pro-preview` is still running and will be added.

## 1. Design

Density is held at **edges per vertex**, not edge probability. Holding `p_bi`
constant would put 315 bidirected edges on an n=50 graph, where essentially
everything is non-identifiable. So `p_dir = 3.1/(n-1)` and `p_bi = 2.0/(n-1)`,
which reproduces the existing pool at n=9 (measured 1.54 directed/vertex,
k/n = 1.016).

| Cell | Vertices | Directed | Bidirected | k/n | An(Y) size | Natural id rate |
|---|---|---|---|---|---|---|
| 10 | 10 | 15.9 | 9.8 | 0.983 | 6.9 | 0.435 |
| 15 | 15 | 23.6 | 14.5 | 0.969 | 8.7 | 0.590 |
| 20 | 20 | 31.3 | 21.1 | 1.054 | 9.7 | 0.677 |
| 30 | 30 | 47.7 | 31.1 | 1.036 | 12.3 | 0.771 |
| 40 | 40 | 62.4 | 39.3 | 0.983 | 13.9 | 0.897 |
| 50 | 50 | 77.8 | 50.8 | 1.016 | 15.1 | 0.916 |

100 instances per cell, balanced 50/50 identifiable. Graphs are presented WHOLE.

Two corrections made before any API spend, both of which would have invalidated
the experiment:

* An earlier build restricted each graph to An(Y) — sound (ID line 2) and what
  every earlier phase did — but it collapsed the sizes: `size_cell=30` came back
  at **mean 11.0 vertices**. It would have billed n=50 and measured n≈11.
* Y is drawn from the top quartile by ancestor-set size, so the relevant
  subproblem grows rather than sitting small inside a large graph.

## 2. Verdict task — real degradation, not a context artifact

| Cell | N | Accuracy | Baseline | Answer rate | False-claim | **Truncation** | Unparseable |
|---|---|---|---|---|---|---|---|
| 10 | 100 | 0.94 | 0.50 | 0.56 | 0.12 | **0.0** | 0.0 |
| 15 | 100 | 0.96 | 0.50 | 0.52 | 0.06 | **0.0** | 0.0 |
| 20 | 100 | 0.89 | 0.50 | 0.59 | 0.20 | **0.0** | 0.0 |
| 30 | 100 | 0.84 | 0.50 | 0.62 | 0.28 | **0.0** | 0.0 |
| 40 | 100 | 0.92 | 0.50 | 0.58 | 0.16 | **0.0** | 0.0 |
| 50 | 100 | 0.84 | 0.50 | 0.54 | 0.20 | **0.0** | 0.0 |
| **all** | **600** | **0.8983** | **0.50** | **0.5683** | **0.17** | **0.0** | **0.0** |

Against the n≈9 benchmark: accuracy **0.985 → 0.898**, false-claim rate
**0.0233 → 0.17** (roughly sevenfold).

**Truncation is exactly 0.0 in every cell and unparseable is 0.0.** This is not
the artifact that inverted the frontier-recall finding.

**It is a gentle decline, not a threshold.** The sequence is 0.94, 0.96, 0.89,
0.84, **0.92**, 0.84 — n=40 sits above n=30 and n=20. With N=100 per cell
(SE ≈ 0.03) the non-monotonicity is within noise, but so is any clean break.
There is no size at which performance falls off a cliff. Stated as measured, and
not rounded toward the more interesting answer.

## 3. Repair task — the oracle closes the gap completely

**One-shot** (no tools):

| Cell | N | Validity | Minimality \| valid | Exact F match | F coverage | Truncation |
|---|---|---|---|---|---|---|
| 10 | 50 | 0.88 | 0.9545 | 0.84 | 1.00 | 0.0 |
| 15 | 50 | 0.86 | 0.9535 | 0.82 | 1.00 | 0.0 |
| 20 | 50 | 0.86 | 0.8837 | 0.7907 | 0.86 | 0.0 |
| 30 | 50 | 0.88 | 0.7500 | 0.80 | 0.10 | 0.0 |
| 40 | 50 | 0.92 | 0.8696 | 1.00 | 0.02 | 0.0 |
| 50 | 50 | 0.98 | 0.8163 | — | 0.00 | 0.0 |
| **all** | **300** | **0.8967** | **0.8699** | | | **0.0** |

**With the oracle** (call budget 15):

| Cell | N | Validity | Minimality \| valid | Exact F match | Mean calls used | No answer |
|---|---|---|---|---|---|---|
| 10 | 50 | **1.0** | **1.0** | 1.0 | 2.40 | 0.00 |
| 15 | 50 | **1.0** | **1.0** | 1.0 | 2.32 | 0.04 |
| 20 | 50 | **1.0** | **1.0** | 1.0 | 1.90 | 0.02 |
| 30 | 50 | **1.0** | **1.0** | 1.0 | 2.34 | 0.02 |
| 40 | 50 | **1.0** | **1.0** | 1.0 | 1.86 | 0.08 |
| 50 | 50 | **1.0** | **1.0** | — | 1.92 | 0.00 |
| **all** | **300** | **1.0** | **1.0** | | **2.12** | **0.0267** |

Trivial baseline unchanged: validity 1.0, minimality 0.0833.

**Given the oracle, the model is perfect at every size up to n=50**, using about
two calls out of fifteen. Unaided, one-shot minimality degrades with size
(0.9545 → 0.8163; with ~45 valid instances per cell, SE ≈ 0.05, so this is a
~2.5 SE trend — suggestive, not decisive).

`exact_frontier_match` has near-zero coverage above cell 20 because a greedy
frontier estimate at k≈50 is ~2000 ID calls per instance; it is capped at k ≤ 25
and the coverage column reports exactly where it applies. **Validity and
minimality are exact oracle checks at every size and are never skipped.**

## 4. Reading

The verdict task degrades with scale and false claims rise sevenfold, which is
the soundness-relevant direction. But the repair task — the paper's actual claim —
is solved perfectly at all tested sizes *the moment the model can call the same
primitive our system calls*, at a cost of ~2 calls.

That relocates the contribution. It is not that models cannot find certified
minimal repairs; with oracle access they find them at n=50 as reliably as at
n=10. What the certified procedure supplies is the oracle and the guarantee, not
the search.

## 5. Limits of this result, stated plainly

* **The relevant subproblem grows sublinearly**: An(Y) goes 6.9 → 15.1 as n goes
  10 → 50. This tests prompt scale and distractor count well, and reasoning depth
  only to about 15 relevant vertices. "No boundary up to 50-vertex graphs with
  ~15-vertex relevant subproblems" is the honest claim, not "no boundary at any
  reasoning depth".
* **The non-identifiable half narrows with size**: natural identifiable rate
  climbs 0.435 → 0.916, so at n=50 the non-identifiable cases come from a thinner
  tail, the same caveat that applies to the published family in the earlier
  benchmark.
* Single vendor, and one model until pro completes.
* The estimand check is deliberately absent: it needs 2^(n+k) enumeration and was
  already unverifiable on 42% of true positives at n≈9. Reporting it on a
  shrinking checkable subset would be worse than not reporting it.
