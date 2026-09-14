# Gate 2 — frontier structure

Every number below is read from a result file; nothing is recomputed here.
Runs used `PYTHONHASHSEED=0`, seed 20260815, `p_dir = 0.35`.

Files: `02_frontier_validation.json`, `02_frontier_stats.json`,
`02_frontier_derived.json`, `02_greedy_recall.json`, `figures/02_frontier_distribution.{png,pdf}`.

---

## 1. Method validation — pruned enumeration equals exhaustive

Run at the **largest feasible k**, not the smallest, as instructed.

| quantity | value |
|---|---|
| instances | 294 (k=12: 136, k=13: 158) |
| **exact set equality of the frontier** | **holds on 294 / 294** |
| frontier mismatches | **0** |
| minimality violations (re-checked independently) | **0** |
| exhaustive oracle calls | 1,851,392 |
| pruned oracle calls | 933,577 |
| subsets resolved by upward closure | 917,815 |
| **closure ratio** | **0.4957** |
| speedup vs exhaustive | 1.983x |
| wall clock | 1,256 s |

Minimality was re-verified per element against the oracle (element admissible; every
single-edge deletion from it not admissible), independently of how it was produced.

---

## 2. The grid — 6,000 instances, 500 per cell, 12 cells

`n ∈ {6,8,10,12}` × `p_bi ∈ {0.10,0.20,0.30}`. All instances are non-identifiable by
construction, so `∅ ∉ Adm` and the frontier is never trivially `{∅}`.

| n | p_bi | N | mean k | **med \|F\|** | mean \|F\| | %\|F\|=1 | %≥2 | %≥3 | med \|F\| given ≥2 | % same size given ≥2 | % all singletons given ≥2 | % draws cut by k≤15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.10 | 500 | 2.5 | 1 | 1.17 | 86.4 | 13.6 | 1.8 | 2 | 98.5 | 91.2 | 0 |
| 6 | 0.20 | 500 | 3.8 | 1 | 1.26 | 80.0 | 20.0 | 3.8 | 2 | 91.0 | 66.0 | 0 |
| 6 | 0.30 | 500 | 5.2 | 1 | 1.51 | 67.2 | 32.8 | 12.0 | 2 | 76.2 | 49.4 | 0 |
| 8 | 0.10 | 500 | 4.0 | 1 | 1.32 | 75.8 | 24.2 | 6.0 | 2 | 94.2 | 77.7 | 0 |
| 8 | 0.20 | 500 | 6.5 | 1 | 1.66 | 58.8 | 41.2 | 15.8 | 2 | 82.5 | 57.8 | 0 |
| 8 | 0.30 | 500 | 9.1 | **2** | 2.36 | 47.4 | 52.6 | 29.8 | 3 | 58.2 | 33.8 | 0 |
| 10 | 0.10 | 500 | 5.6 | 1 | 1.50 | 70.6 | 29.4 | 9.4 | 2 | 81.0 | 64.6 | 0 |
| 10 | 0.20 | 500 | 9.6 | **2** | 2.32 | 49.8 | 50.2 | 26.4 | 3 | 65.3 | 40.2 | 1 |
| 10 | 0.30 | 500 | 12.6 | **2** | 3.93 | 35.8 | 64.2 | 42.0 | 4 | 46.4 | 23.4 | 23 |
| 12 | 0.10 | 500 | 7.6 | 1 | 1.67 | 60.8 | 39.2 | 13.0 | 2 | 80.1 | 66.3 | 0 |
| 12 | 0.20 | 500 | 12.3 | **2** | 2.91 | 38.0 | 62.0 | 36.8 | 3 | 59.0 | 42.3 | 26 |
| 12 | 0.30 | 500 | 13.9 | **2** | 3.67 | 37.4 | 62.6 | 41.6 | 3 | 49.8 | 31.6 | **88** |

### Pooled

| quantity | value |
|---|---|
| N | 6,000 |
| **median \|F\|** | **1** |
| mean \|F\| | 2.107 |
| \|F\| = 1 | 3,540 (**59.0 %**) |
| \|F\| ≥ 2 | 2,460 (41.0 %) |
| \|F\| ≥ 3 | 1,192 (19.9 %) |
| \|F\| ≥ 5 | 449 |
| max \|F\| observed | 56 |
| median \|F\| **among \|F\| ≥ 2** | 2 (mean 3.699) |
| frontier element size | mean 2.035; hist `{1:6536, 2:2664, 3:1448, 4:990, 5:602, 6:273, 7:115, 8:12}` |

Cells by median: **7 cells median 1, 5 cells median 2, 0 cells median ≥ 3.**

### Oracle cost (the ratio is itself a result)

| quantity | value |
|---|---|
| true oracle calls | 11,386,277 |
| subsets resolved by upward closure | 13,341,555 |
| subsets if fully exhaustive | 24,727,832 |
| **closure ratio** | **0.5395** |
| speedup vs exhaustive | 2.172x |
| wall clock | 8,034 s (14 workers) |

---

## 3. The k ≤ 15 cap truncates exactly the interesting instances

Exhaustive enumeration requires k ≤ 15, so draws above it are rejected. That rejection
is **not uniform**: it bites hardest in the densest cells, which are the cells with the
largest frontiers. At n=12, p_bi=0.30 it discards **88 % of otherwise-valid draws**.

So the surviving instances in those cells are the sparse tail of their own cell, and the
reported |F| there is biased **downward**. The pooled median of 1 is a lower bound on the
untruncated population, not an estimate of it.

Instances above the cap, handled by randomised greedy (40 restarts, no cap):

| cell | instances | mean k | median distinct minimal elements found |
|---|---|---|---|
| n=8, p_bi=0.30 | 3 | 16.0 | 6 |
| n=10, p_bi=0.20 | 5 | 17.4 | 2 |
| n=10, p_bi=0.30 | 5 | 17.8 | 4 |
| n=12, p_bi=0.10 | 2 | 16.0 | 4 |
| n=12, p_bi=0.20 | 5 | 18.6 | 7 |
| n=12, p_bi=0.30 | 5 | 21.2 | 8 |

**These N are 2–5 per cell. This is a pilot signal, not a result**, and greedy returns a
lower bound on |F|. It is reported only because it points the opposite way to the
truncation, and it should be re-run at scale before any weight is put on it.

Cells where k>15 is unreachable or vanishingly rare were skipped and logged as such
(n=6 has max k=15; the sparse cells abandoned after 3 consecutive sampling failures).

---

## 4. Cardinality baseline

Among instances that actually require a ranking (|F| ≥ 2, N = 2,460):

* **67.0 %** have all frontier elements of the **same size** — the cardinality baseline
  cannot order them at all and degenerates to its tie-break (i.e. to `random_scorer`).
* **46.4 %** have all elements as **single bidirected edges**.

The unconditional figure is higher still but meaningless, since |F| = 1 makes "all
elements same size" vacuously true; only the conditional version is reported and
plotted.

---

## 4b. Randomised greedy recovers essentially the whole frontier

`02_greedy_recall.json`. 280 instances with k ≤ 15 so exhaustive ground truth exists;
mean k 9.71, mean true |F| 2.268. Restart levels are nested (level R uses the first R
shuffles), so the rows are directly comparable.

| restarts | mean recall | median | % frontier fully recovered | mean elements found | **found outside F** |
|---|---|---|---|---|---|
| 1 | 0.6819 | 0.500 | 49.6 % | 1.000 | **0** |
| 5 | 0.9149 | 1.000 | 81.4 % | 1.725 | **0** |
| 10 | 0.9533 | 1.000 | 87.5 % | 1.911 | **0** |
| 20 | 0.9738 | 1.000 | 90.4 % | 2.057 | **0** |
| 40 | 0.9902 | 1.000 | 95.0 % | 2.179 | **0** |
| 80 | 0.9992 | 1.000 | 99.3 % | 2.254 | **0** |

On the harder subset with true |F| ≥ 3 (N = 73): 10 restarts → mean recall 0.8208
(complete 52.1 %); 40 → 0.9622 (80.8 %); 80 → **0.9969 (97.3 %)**.

**`found outside F` is 0 at every level and every instance**, which is the empirical
confirmation of Lemma 4: greedy from any shuffled order lands on a minimal element, so
it can only ever return members of F. Recall is therefore the only thing to measure —
precision is 1 by construction.

Consequence: **the k ≤ 15 cap is not a fundamental limit.** Randomised greedy with 80
restarts needs no cap and recovers the frontier essentially exactly, so the dense cells
that the exhaustive grid truncates (up to 88 % discarded) can be measured properly.

---

## 4c. Uncapped sweep of the dense cells (greedy estimate — NOT the exhaustive table)

`02_dense_uncapped.json`. 500 instances per cell, randomised greedy, 80 restarts,
**no k cap**. |F| here is a **lower bound**, not an exhaustive count. These numbers must
never be merged into the section-2 table.

| n | p_bi | N | mean k | max k | % k>15 | **med \|F\|** | mean \|F\| | %\|F\|=1 | %≥3 | *(capped med / mean / %=1)* |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.20 | 500 | 9.9 | 19 | 1.6 | 2 | 2.356 | 47.6 | 28.2 | *2 / 2.322 / 49.8* |
| 10 | 0.30 | 500 | 14.2 | 23 | 31.4 | 2 | 3.710 | 32.4 | 47.8 | *2 / 3.926 / 35.8* |
| 12 | 0.20 | 500 | 14.2 | 25 | 30.2 | 2 | 3.406 | 38.8 | 43.6 | *2 / 2.906 / 38.0* |
| 12 | 0.30 | 500 | 20.1 | 34 | **90.0** | **4** | **6.186** | 28.0 | 58.4 | *2 / 3.672 / 37.4* |

Wall clock 2,455 s.

The effect is concentrated exactly where the cap bit hardest. In the densest cell — where
the capped run discarded 88 % of valid draws and 90 % of uncapped instances have k>15 —
removing the cap **doubles the median |F| from 2 to 4** and raises the mean from 3.672 to
6.186, with |F| ≥ 3 rising from 37.4 % to 58.4 %. Where the cap barely bound
(n=10, p_bi=0.20, 1.6 % above cap) the two agree closely, which is the control.

Two cells (n=10 p_bi=0.30) show a slightly *lower* uncapped mean than capped. That is
consistent with greedy under-counting on the large-k instances rather than with a real
decrease.

**Recall caveat, stated plainly.** The 99.92 % recall in section 4b was measured at mean
k 9.71 and mean true |F| 2.268. This sweep runs at mean k up to 20.1 with mean |F| up to
6.19. Recall at 80 restarts has **not** been measured in that regime and should not be
assumed to transfer — larger frontiers plausibly need more restarts. Treat every |F| in
this table as a lower bound of unmeasured tightness. Measuring it needs exhaustive ground
truth at k≈16–18 (65k–262k oracle calls per instance), which is affordable and is the
obvious follow-up if these numbers are to carry weight in the paper.

---

## 5. Gate 2 verdict against the stated criteria

The brief's three cases were: median |F| = 1 across most cells → vacuous, stop;
median |F| ≥ 3 with a tail → proceed; in between → stop and report.

This is **the in-between case, leaning toward the pessimistic end**:

* No cell reaches median |F| ≥ 3. The best cell is median 2.
* 7 of 12 cells have median exactly 1; pooled median is 1 and 59.0 % of instances have
  a single frontier element.
* But |F| rises monotonically in both n and p_bi, the tail is heavy (|F| up to 56,
  449 instances with |F| ≥ 5), and 41.0 % of instances do have something to rank.
* And the measurement is biased against the paper: the k cap removes the densest 88 %
  of the hardest cell — a bias that section 4b shows is now removable, since randomised
  greedy at 80 restarts recovers 99.9 % of the frontier with no cap at all.

Decision deferred to the author, as instructed. The one thing worth noting about the
options: the pessimistic reading rests on a population (Erdős–Rényi graphs, k ≤ 15)
that is neither the population the paper's experiments would use (Phase 3 builds
instances by adding spurious confounding to published DAGs) nor the regime where
frontiers are largest. Both of those gaps are now cheap to close.
