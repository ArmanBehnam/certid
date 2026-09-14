# Gate 3 — semi-synthetic instances with certified ground truth

Files: `03_instances.jsonl` (600 lines), `03_summary.json`, `03_verification.json`.
Seed 20260815, `PYTHONHASHSEED=0`. Wall clock 988 s.

---

## 0. What changed from the brief, and why

The brief's protocol had no wrong answers. Published DAGs are Markovian, so every
bidirected edge in the modified graph would be one we injected, every frontier element
would consist solely of injected edges, and deleting any of them would be consistent
with the reference model. A ranking metric over that population measures nothing.

Replaced with **latent projection**, so some confounding is real:

1. Take a published DAG `D`.
2. Mark a subset `L` unobserved; project `D` onto `V \ L` (Verma & Pearl):
   `u -> v` iff a directed path `u ~> v` with all intermediates in `L`;
   `u <-> v` iff some `w in L` has directed paths to both `u` and `v` with all
   intermediates in `L`. These bidirected edges are **real** — they follow from the
   reference model, so assuming one away is a factual error.
3. Restrict to `An(Y)`. Identifiability of `P(y|do(x))` is unchanged (ID line 2);
   **verified against the oracle on 3,979 random instances, 0 mismatches**, 3,774 of
   them with `An(Y)` a strict subset. Without this, hepar2 ID calls run 566 ms each
   and frontier enumeration is infeasible.
4. Inject **spurious** bidirected edges on unconnected pairs until `Q` breaks.
5. Gold = greedy minimisation **started from the spurious set**, so it can never
   contain a real edge.

Projection implementation checked against 7 hand-computed cases (common latent cause,
latent mediator, latent chain, fork-through-chain, inert latent sink, mediator+fork,
`L = ∅` reproduces `D` exactly) and 200 real projections for acyclicity.

### Source networks — counts verified against the published repository

| network | loaded | published (bnlearn repository) |
|---|---|---|
| asia | 8 nodes / 8 edges | 8 / 8 |
| child | 20 / 25 | 20 / 25 |
| insurance | 27 / 52 | 27 / 52 |
| alarm | 37 / 46 | 37 / 46 |
| hepar2 | 70 / 123 | 70 / 123 |

Loading raises if the counts disagree, so this cannot drift silently.

---

## 1. Instance counts and class balance

| quantity | value |
|---|---|
| instances | **600** (120 per network) |
| repairable (correct action = accept) | **300** |
| unrepairable (correct action = abstain) | **300** |
| achieved balance | **50.0 / 50.0** |
| natural rate before the quota | **82.83 % repairable** (1,447 built vs 300) |

The evaluation set is balanced by a quota sampler; the natural rate is recorded
separately so the balance is not mistaken for a property of the population. Per network
the natural repairable rate ranges from 69.7 % (insurance) to 89.0 % (hepar2).

### Discard accounting (13,058 attempts, 1,747 accepted)

| reason | share of attempts |
|---|---|
| projection too dense / no real edges | 55.96 % |
| could not break identifiability within the spurious budget | 15.36 % |
| no latent candidates (asia is small) | 13.28 % |
| no spurious slots left | 2.02 % |
| no ancestor pair | 0.00 % |
| **step 4 — gold not in F** | **0.00 % (0 instances)** |

**Zero step-4 discards.** Greedy minimisation from the spurious set landed inside `F`
every time, which is Lemma 4 holding again on a different construction.

---

## 2. Structure of the instances

| quantity | pooled |
|---|---|
| mean real edges | 2.137 |
| mean spurious edges | 2.488 |
| mean k (total bidirected) | 4.625 |
| **mean \|F\|** | **2.078** |
| **median \|F\|** | **2** |
| \|F\| = 1 | 46.5 % |
| \|F\| ≥ 2 | 53.5 % |
| \|F\| ≥ 3 | 21.7 % |
| **mean \|A_gold\|** | **1.03** (sizes: 292×1, 7×2, 1×3) |
| frontier elements that delete a real edge | **63.6 %** |
| frontier method | 599 exhaustive-pruned, 1 randomised-greedy |

Per network:

| network | k | real | spur | med \|F\| | mean \|F\| | %\|F\|=1 | %≥3 | % elements wrong |
|---|---|---|---|---|---|---|---|---|
| asia | 2.77 | 1.00 | 1.77 | 2 | 1.708 | 45.0 | 14.2 | 62.9 |
| child | 3.03 | 1.39 | 1.64 | 1 | 1.742 | 54.2 | 12.5 | 67.5 |
| insurance | 7.34 | 4.59 | 2.75 | 2 | 3.050 | 35.8 | 40.0 | 74.3 |
| alarm | 5.47 | 2.27 | 3.20 | 2 | 2.200 | 37.5 | 26.7 | 60.2 |
| hepar2 | 4.50 | 1.43 | 3.08 | 1 | 1.692 | 60.0 | 15.0 | 45.3 |

### Comparison with the Phase 2 Erdős–Rényi population

| | Phase 2 (ER, k≤15) | Phase 3 (latent projection) |
|---|---|---|
| median \|F\| | 1 | **2** |
| mean \|F\| | 2.107 | 2.078 |
| \|F\| = 1 | 59.0 % | **46.5 %** |
| \|F\| ≥ 2 | 41.0 % | **53.5 %** |
| \|F\| ≥ 3 | 19.9 % | 21.7 % |

Better on the vacuity measures, but not dramatically. The median rises from 1 to 2 and
the |F|=1 share drops by 12.5 points; the |F|≥3 share is essentially unchanged.

---

## 3. Effective N — the number that matters for Phase 4

**Gating: effective N = 600.** Every instance carries a label, and the label is decided
by one oracle call on the projected graph.

**Ranking: effective N = 102.** Of 600 instances, 321 are rankable (|F| ≥ 2), but on most
of those the ordering cannot change the score:

| | count |
|---|---|
| rankable (\|F\| ≥ 2) | 321 |
| — every element correct (any order scores 1) | 54 |
| — every element wrong (any order scores 0) | 165 |
| — **mixed: ranking can discriminate** | **102** |

All 102 discriminative instances are repairable (by the invariant, unrepairable
instances have no correct element, so they are all-wrong and non-discriminative).

On those 102: mean |F| 3.451, mean 1.706 correct elements, and the **expected P@1 of a
random scorer is 0.5172**. So the ranking task is a near coin-flip baseline over ~100
instances. 60.8 % of them have all frontier elements the same size, where the cardinality
baseline degenerates to its tie-break.

This is the quantitative case for gating being primary: 600 labelled instances against a
50 % baseline, versus 102 against a 51.7 % baseline.

---

## 4. Independent verification — `03_verification.json`

The invariants were enforced during construction; they were then **re-checked from the
written file against a fresh oracle**, so a bug in the builder's bookkeeping cannot
define the ground truth.

Checked on all 600 instances:

1. real ∩ spurious = ∅, and real ∪ spurious = bidirected(G)
2. every real edge is a bidirected edge of the stored projected graph
3. Q is not identifiable in the stored graph
4. `gating_label` agrees with a fresh oracle call on the projected graph
5. repairable → gold is spurious-only, admissible, and minimal (no edge can be put back)
6. unrepairable → deleting **every** spurious edge still leaves Q unidentifiable
7. the stored gold-consistent / deletes-real counts match a recount
8. a sampled frontier element is admissible and minimal

| | |
|---|---|
| instances checked | 600 |
| instances with violations | **0** |
| total violations | **0** |

Check 6 is what certifies abstention. In all 300 unrepairable instances, the maximal
spurious-only deletion is still not admissible, so by upward closure **no** spurious-only
repair exists — every frontier element must delete real confounding. Confirmed directly:
300 / 300 unrepairable instances have zero gold-consistent frontier elements.

**On the abstention label.** Unlike human-annotated abstention benchmarks, "abstain" here
is not a judgement about whether an answer seems unsupported. It is a consequence of the
reference model: the projected graph says the confounding is there, and the ID algorithm
says no spurious-only deletion restores identifiability. The label is derived, checkable,
and reproducible from the seed — there is no annotator to disagree with.

---

## 5. Worked example (asia)

Repairable, `Q = P(dysp | do(tub))`, latent `{asia, bronc, either, smoke}`:

* real: `dysp <-> lung` — smoking and bronchitis are unobserved common causes
* spurious: `lung <-> tub`
* frontier: `{dysp<->lung}` (**wrong** — assumes away real confounding),
  `{lung<->tub}` (**correct**)
* gold `{lung<->tub}`, action **accept**

Unrepairable, `Q = P(dysp | do(either))`, latent `{asia, bronc, lung, smoke}`:

* real: `dysp <-> either`; spurious: `either<->tub`, `dysp<->tub`
* every frontier element contains `dysp<->either`, so action is **abstain**

The discrimination the paper needs is exactly the difference between "lung cancer and
tuberculosis share no hidden cause" (plausible) and "dyspnoea and lung cancer share no
hidden cause" (false — smoking).

---

## 6. Oracle

| | |
|---|---|
| queries (build) | 297,453 |
| backend calls (build) | 572,804 |
| queries (verification) | 3,647 |
| **disagreements** | **0** |
| backend errors | 0 |
