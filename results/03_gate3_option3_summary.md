# Phase 3 rebuild at option-3 settings

`results/03_instances.jsonl`, `results/03_summary.json`, `results/03_band_check.json`.

## 1. Band-tuning progression

Pooled structural AUC is a leave-one-network-out logistic regression on graph-only
features, with `spurious` as the positive class. 0.5 = structure carries no signal.

| Build | Pooled structural AUC | Features out of band |
|---|---|---|
| Original construction (uniform spurious injection) | **0.8210** | 6 |
| + root-closed latents only | 0.6835 | 6 |
| + one phantom clique per real clique | 0.6165 | 4 |
| + sibling-biased candidate cliques | 0.6755 | 3 |
| + exact pair matching, 4 discrete features | 0.6108 | 3 |
| + exact degree matching (6 features) | 0.5587 | 3 |
| + permutation-invariant feature set | 0.5667 | 1 |
| **Option 3 shipped: best-effort matching** | **0.6515** | **7** |

The two mechanisms named at Gate 3 were both removed:

* **Directed-edge signature.** Restricting latents to root-closed sets (no latent
  has an observed parent) means the projection can add no directed edge at all --
  verified directly: zero directed edges added. `n_common_parents` went from
  0.896-vs-0.082 between classes to balanced.
* **Clique signature.** Spurious edges are now injected one-for-one against real
  edges, matched on pairwise structure, instead of drawn uniformly among
  unconnected pairs.

### A correction to the measuring instrument

Mid-check I found `deg_u` at 0.5794 and `deg_v` at 0.4250 -- mirror images. The
unordered degree pair was matching exactly; the entire residual rode on *which
endpoint is alphabetically first*. A bidirected edge is an unordered pair, so a
graph-only scorer cannot know which endpoint is "u" without reading the names:
these were never structural features, they were name-by-structure interactions.
They were replaced with permutation-invariant versions (`deg_max`, `bi_deg_min`,
`bi_deg_max`). This changed the measuring instrument partway through the table
above, which is why the row is labelled separately. The same correction is the
reason `n_vertices` and `k_bidirected` sit at exactly 0.5.

## 2. Why option 3 costs 0.6515 and not ~0.57

0.5667 was only reachable by **rejecting any instance in which even one real pair
had no exact structural twin**. That is what it cost:

| | Strict (0.5667) | Option 3 (0.6515) |
|---|---|---|
| Acceptance rate | 1.52 % | ~13 % |
| Mean k | 2.55 | **4.635** |
| Mean \|F\| | 1.19 | **2.535** |
| Rankable instances (\|F\|>=2) | 16 / 150 | **101 / 200** |
| Discriminative ranking instances | 8 | **54** |

The two are not simultaneously achievable with pair-level matching: small graphs
contain few structural twins, so the instances that survive strict matching are
the trivial ones. ~0.57 with usable instances was not on the menu; that estimate
was mine and it was wrong.

**The shipped construction therefore does NOT put structure at chance.** The
structural baseline is reported as a baseline to beat (0.6515), not as chance, and
any name-based scorer must be compared against it rather than against 0.5.

Residual out-of-band features, option 3:
`directed_distance` 0.6374, `n_common_children` 0.4075, `bi_deg_min` 0.4101,
`deg_max` 0.5802, `deg_sum` 0.5739, `touches_query` 0.5618, `bi_deg_sum` 0.4416.

`bi_deg_*` is the clique-versus-scattered residual: real edges arrive as cliques
and concentrate bidirected degree on few vertices, while matched spurious pairs are
selected individually and scatter. Pair-level matching cannot fix a clique-level
property.

## 3. Instance statistics (shipped set)

| | |
|---|---|
| Instances | 200 (100 repairable / 100 unrepairable, 50.0 %) |
| Mean real edges / spurious edges / k | 2.385 / 2.25 / 4.635 |
| \|F\| mean / median | 2.535 / 2.0 |
| \|F\| = 1 / >=2 / >=3 | 49.5 % / 50.5 % / 29.5 % |
| Mean gold size | 1.57 |
| Frontier elements deleting a real edge | 76.1 % |
| Rankable instances | 101, of which 53.5 % contain both a correct and a wrong element |
| Unrepairable invariant violations | **0** |

## 4. Retracted number

An earlier draft of this report was going to state "100 % of spurious edges exactly
matched, 0 % approximate". That was wrong: the instrumentation field
`n_spurious_approx_matched` never got written to the instance records, so the
reported 0 % was a missing key read as zero. The per-class feature means
(`directed_distance` real 0.463 vs spurious 1.098) show the approximate-match
fallback fires often. No match-quality rate is claimed here.

## 5. Repaired tooling

`check_estimands.py` imported `make_scm` from `scm.py`, which no longer existed --
the module had been edited out of band and the file could not run. `make_scm` /
`ArraySCM` were restored and the check re-run. 13 of 15 cases reproduce the
archived verdict *and* `max_abs_diff` identically (to 1e-16). The two that differ
are `ESTIMAND_WRONG` under both the archived and the restored run; only the
magnitude of the discrepancy differs, because the restored `make_scm` does not draw
the identical random SCM. **The archived magnitudes for those two cases are not
reproducible and should not be cited**; the verdicts are.
