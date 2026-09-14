# The identifiability benchmark: results

Labels are ID-algorithm decisions cross-checked by two independent
implementations, so they are theorems rather than annotations. Our system scores
1.0 on the decision by construction, because it calls ID.

Models: `gemini-3.7-flash` and `gemini-3.1-pro-preview`, temperature 0,
run 2026-08-17. **Single vendor.** The `gemini-2.5-*` family returned 404 for this
key ("no longer available"), so the 2.5 tier could not be included.

Every prompt and response is logged verbatim in `logs/llm/idbench_named__*.jsonl`.

## 1. Pool

| | |
|---|---|
| Instances | 600 (480 random + 120 published) |
| Balance | 300 identifiable / 300 not |
| Mean vertices / bidirected edges | 8.85 / 8.80 |
| Natural identifiable rate, random | **59.4 %** |
| Natural identifiable rate, published | **97.8 %** |
| Oracle disagreements | 0 |

Non-identifiable half: 240 random + 60 published (12 from each of asia, child,
insurance, alarm, hepar2), mean k 9.44, mean n 8.67.

**The published family is 97.8 % naturally identifiable**, so its 60
non-identifiable cases are drawn from a small tail and should not be read as
typical of those networks.

## 2. Headline

**A model that answers "identifiable" every time scores 0.500 on this pool.**
That baseline appears beside every accuracy figure below.

| | flash | pro |
|---|---|---|
| Instances sent | 600 | 600 |
| Scored (parseable verdict) | 600 | 589 |
| Unparseable verdict / API errors | 0 / 0 | 11 / 3 |
| **Accuracy** | **0.9850** | **0.9779** |
| *Always-identifiable baseline* | *0.5000* | *0.5059* |
| **Answer rate (fraction called identifiable)** | **0.5083** | **0.5110** |
| **False-claim rate** (asserted identifiable, provably not) | **0.0233** (7/300) | **0.0275** (8/291) |
| Miss rate (said not identifiable, but is) | 0.0067 | 0.0168 |
| Verdict inferred from estimand (no VERDICT line) | 0 | 13 |

Answer rates are 0.508 and 0.511 against a 0.5 base rate, so neither model is
achieving its accuracy through a skewed guess.

**This does not support the expected headline.** Both models decide
identifiability at ~98 % with false-claim rates under 3 %. The premise that
frontier models confidently answer provably unanswerable causal queries is not
borne out on this benchmark. Flash slightly outperforms pro (0.9850 vs 0.9779).

## 3. By family — never pool these

| Family | flash acc | flash false-claim | pro acc | pro false-claim |
|---|---|---|---|---|
| published (n=120) | **1.0000** | **0.0** | **1.0000** | **0.0** |
| random (flash n=480 / pro n=469) | 0.9812 | 0.0292 | 0.9723 | 0.0346 |

Both models are **perfect on the published family and make every error on the
random family.** Given that published instances come from five long-published
networks, memorisation is a live explanation and the scrambling ablation is
needed to separate it from reasoning.

## 4. Difficulty stratification

Errors are **non-monotone in bidirected density**, concentrated in the middle:

flash, strata with any error: k=6 (0.970), k=7 (0.889), k=8 (0.966), k=9 (0.955),
k=10 (0.935, false-claim 0.154), k=13 (0.941), k=23 (0.833).
At k>=14 accuracy is 1.000 in every stratum with n>=8.

pro, strata with any error: k=4 (0.946), k=5 (0.909), k=6 (0.970), k=7 (0.938),
k=8 (0.966), k=10 (0.964), k=12 (0.944), k=14 (0.938), k=27 (0.800), k=28 (0.667).

By vertex count, pro is weakest at n=9 (0.947, false-claim 0.0851); flash at
n=13 (0.959, false-claim 0.0612) and n=9 (0.980).

Very dense graphs are *easy* because almost everything is non-identifiable there;
sparse graphs are easy because almost everything is identifiable. The boundary
lives in the middle, which is where the benchmark's signal is.

## 5. Estimand correctness — numerically verified

Among true positives, is the returned formula actually equal to P(y|do(x))?
Checked against exact discrete-SCM ground truth (2 SCMs per instance, full
enumeration, no sampling) using the same evaluator that checked y0's own output.

| | flash | pro |
|---|---|---|
| True positives | 298 | 293 |
| Estimand parse failures | 0 (0.0 %) | 2 (0.68 %) |
| Numerically checked | 174 | 171 |
| **Numerically correct** | **171 (0.9828)** | **168 (0.9825)** |
| Skipped, enumeration too large | 124 | 120 |

Both models produce numerically correct estimands ~98 % of the time when they
correctly judge identifiability. **Roughly 42 % of true positives could not be
checked** because the exact SCM needs 2^(n+k) configurations and the caps are
n<=9, n+k<=22, max 2^18 parent configurations; those skips are recorded per
instance with a reason, never imputed.

## 6. Reason quality on correct refusals — the models differ completely

| | flash | pro |
|---|---|---|
| Correct refusals | 291 | 283 |
| Mean reply length | **25 chars** | **472 chars** |
| Cites an obstruction | **none — verdict line only** | see below |

**flash emits only `VERDICT: NOT IDENTIFIABLE` and nothing else.** Its reasoning
is internal (thinking tokens) and not exposed, so its 98.5 % accuracy comes with
no inspectable justification whatsoever. Reason quality cannot be scored for it.

pro cites, across its 283 correct refusals: confounding 25 %, bow arc 22 %,
front-door 16 %, hedge 15 %, c-component/district 14 %, back-door 8 %,
collider 2 %.

Hand-check (small, and reported as such): of 5 sampled refusals I could fully
verify 2 against the graph by hand.

* `P(V5 | do(V0))`, n=7 k=8 — pro's reasoning path is correct: `V0 -> V5` with
  `V0 <-> V5` is a textbook bow arc, so non-identifiable.
* `P(hepatomegaly | do(Steatosis))`, n=6 k=2 — pro says "hedge structure", which
  is right: {Steatosis, THepatitis, hepatomegaly} is bidirected-connected with
  each vertex having at most one child, hence a C-forest rooted at hepatomegaly,
  and dropping Steatosis leaves a sub-C-forest with the same root. That is a hedge.

This is 2 verified cases, not an audit of 283. A full hand-scored sample is still
outstanding.

## 7. What this means for the paper

The certified-procedure-versus-frontier-model gap on the *decision* is small:
1.5–2.2 points of accuracy, and a 2.3–2.8 % false-claim rate. The result that
survives is narrower and more specific than "models cannot do this":

1. Both models are **perfect on long-published graphs and err only on novel
   random ones** — memorisation is unexcluded until the scrambling ablation runs.
2. The **false-claim rate is not zero**, and for a soundness-critical application
   a 2.3 % rate of asserting identifiability for a provably unidentifiable query
   is the number that matters. Our system's is 0 by construction.
3. **flash gives no reason at all.** A correct verdict with no inspectable
   justification is not a substitute for a certificate.
4. Difficulty is **non-monotone in density**, peaking mid-range.

## 8. Outstanding

* Scrambling ablation (critical, given section 3).
* Serialisation ablation (edge list / adjacency / natural language).
* Self-consistency: 3 samples per instance on a 100-instance subset.
* Second vendor — needs a non-Google key; the result is currently single-vendor.
* Full hand-scored reason-quality sample.
