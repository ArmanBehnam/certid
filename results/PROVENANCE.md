# Provenance of reported numbers

What has a surviving result file, what does not, and what was dropped from the
paper as a result. Written so that a reviewer or a later reader can answer "where
did this number come from" without access to the working session.

Audited 2026-08-18. Every figure below was recomputed from raw per-instance
records at audit time, not copied from a summary.

---

## 1. The rule that matters: recompute from raw, not from metrics files

Metrics JSONs can go stale relative to the raw per-instance records they
summarise. During the audit, `results/06_idbench_metrics__gemini-3.7-flash__named.json`
(written 2026-08-17 16:13) was found to predate a later re-run of the same
condition, and lacked keys added to the scoring code afterwards.

Every headline number was therefore re-derived from the `*.jsonl` per-instance
records, which store the model's verbatim response alongside the certified label.
**Any future check should do the same.** This is what caught the discrepancy in
section 2.

---

## 2. Temperature-0 non-determinism (paper §5.3 — a result, not an erratum)

**Reporting convention adopted as a consequence: every `gemini-3.7-flash` figure in
the paper is a single sample, not a stable measurement, and is reported as such.**
The flip rate below is 7/301 = 2.33% of repeated prompts. No flash figure should be
quoted to a precision the flip rate does not support, and no flash-versus-pro
difference smaller than that should be read as a difference.


The Gemini API at `temperature=0` is not reproducible. Measured directly from the
verbatim call logs, where an identical prompt was issued more than once:

| model | unique prompts | prompts called >1x | response text differed | **verdict flipped** |
|---|---|---|---|---|
| `gemini-3.7-flash` | 580 | 301 | 95 | **7** |
| `gemini-3.1-pro-preview` | 577 | 23 | 9 | **0** |

Source: `logs/llm/idbench_named__*.jsonl`, re-parsed with the shipped
`parse_verdict`.

Consequence for the main pool: flash's numbers are a **sample**, not a constant.
The pre-audit flash figures came from a superseded run. Corrected values, all
recomputed from `results/06_idbench__gemini-3.7-flash__named.jsonl`:

| | pre-audit | corrected |
|---|---|---|
| overall accuracy | 0.9850 | **0.9833** (590/600) |
| overall answer rate | 0.5083 | **0.5133** |
| overall false-claim | 0.0233 (7/300) | **0.0300** (9/300) |
| published accuracy | 1.0000 | **0.9917** (119/120) |
| published false-claim | 0.0000 | **0.0167** (1/60) |
| random accuracy | 0.9812 | **0.9812** (471/480) — unchanged |
| estimands correct | 171/174 | **177/179** |

**Why random-family accuracy survived unchanged.** Pre-audit: 591 correct =
120 published + 471 random. Post-audit: 590 correct = 119 published + 471 random.
The single verdict flip landed entirely in the published family; the random family
is identical at 471/480 across both runs. So 0.9812 is not a coincidence of
rounding, and it is now sourced from raw like every other figure.

`gemini-3.1-pro-preview` showed 0 verdict flips and every pro figure verified
exactly on re-derivation.

---

## 3. Construction section — what survives

### Traceable endpoints

The paper prints exactly two structural-AUC figures, **0.8254** and **0.6515**.
Everything else in this subsection is supporting detail.

| figure | value | source |
|---|---|---|
| initial (leaky) structural AUC, **quoted in paper** | **0.8254** | recomputed from `results/superseded/03_instances.jsonl` under shipped feature code |
| initial (leaky) structural AUC, original run | 0.8210 | `results/superseded/04_scores/published__structural.json` |
| shipped structural AUC, **quoted in paper** | **0.6515** | `results/03_band_check.json` (n = 927 edge items, 7 features out of band) |
| shipped residual `bi_deg_min` | **0.4101** | `results/03_band_check.json` |
| shipped acceptance rate | **14.124%** (325/2301) | `results/03_summary.json` |
| shipped name-only ambiguity ceiling | **0.9862** | `results/03_band_check.json` |

**Feature-set caveat, resolved.** The 0.8210 endpoint was computed under the
pre-correction structural feature set, which included the endpoint-ordered
features `deg_u`/`deg_v`/`bi_deg_u`/`bi_deg_v`. Those are functions of the
alphabetical canonicalisation of an unordered bidirected edge — properties of the
variable *names*, not of the graph — and were replaced by permutation-invariant
equivalents (`deg_max`, `bi_deg_min`, `bi_deg_max`). Because the archived edge
items carry the old feature set, they cannot be rescored under the shipped one
directly; the leaky *instances* were therefore re-featurised with shipped code,
giving **0.8254**. The correction moves the endpoint by +0.0044, so the
0.821 → 0.652 comparison is sound. Quote 0.8254 if a strictly like-for-like pair
is wanted.

### Feature diagnosis (four rows)

Computed on the leaky construction. All four are permutation-invariant and are
therefore **identical under both feature-set versions** — verified twice.

| feature | AUC | mean (real) | mean (spurious) |
|---|---|---|---|
| `n_common_parents` | 0.2656 | 0.896 | 0.082 |
| `bi_deg_sum` | 0.2993 | 5.389 | 3.959 |
| `deg_min` | 0.3211 | 2.526 | 1.841 |
| `directed_distance` | 0.5848 | 0.405 | 0.802 |

Source: `results/superseded/04_edge_items.jsonl` (2775 items), and reproduced by
re-featurising `results/superseded/03_instances.jsonl` with shipped code.

---

## 4. DROPPED: the intermediate band-tuning table

The band-tuning table is **removed from the paper entirely** — not retained with a
caveat, not printed as a labelled diagnostic record. Six intermediate construction
builds sat between the two endpoints; the six interventions appear in the paper as
prose, named in order, **with no AUC figures attached to any of them**. Their
development-time figures are recorded nowhere in the paper and are described here
only so the omission is not mistaken for an oversight.

The interventions, in the order applied:

1. restrict latent variables to root-closed sets (no latent has an observed parent)
2. inject one phantom-latent clique per real clique, matched on size
3. bias phantom-clique candidates toward observed sibling sets
4. exact pair-matching on four discrete structural features
5. extend exact matching to the degree features
6. replace endpoint-ordered features with permutation-invariant ones

**Why the figures are excluded.** Each build overwrote its predecessor's output
file; per-row seeds and attempt caps were never logged; and the code paths were
sequential in-place edits that no longer exist as selectable configurations. A
re-run under the shipped code would draw different instances and produce
different digits with exactly the same epistemic status — it would corroborate
nothing. Numbers that cannot be corroborated are not evidence, so they were
dropped rather than printed with a disclaimer.

No conclusion in the paper rests on them. The claim the construction section
makes — that naive semi-synthetic construction leaks structure, and that the leak
is diagnosable and largely removable — is carried entirely by the two traceable
endpoints and the four-row feature diagnosis above.

Row 1 of the original progression is the sole exception: the leaky builder is
preserved at `src/archive/semisynthetic_leaky.py` and its output at
`results/superseded/`, which is why both endpoint figures remain reproducible.

---

## 4b. Reason quality on correct refusals (paper §5.4)

Source file: **`results/06_refusal_reasoning.json`**, produced by
`src/refusal_reasoning.py` from the main-pool raw records. Regex patterns are
written into the output so the percentages are reproducible.

A *correct refusal* is an instance that is provably not identifiable and that the
model called not identifiable.

| | flash | pro |
|---|---|---|
| correct refusals | 291 | 283 |
| reply length, mean | **25.0** | **472.2** |
| reply length, median | 25 | **25** |
| reply length, p90 | 25.0 | 1933.0 |
| reply length, min / max | 25 / 25 | 25 / 3180 |
| **verdict-only, no justification** (≤30 chars) | **291 (100.0%)** | **210 (74.2%)** |
| cites any obstruction term | 0 (0.0%) | 72 (25.4%) |

Obstruction terms cited by pro, as a fraction of its 283 correct refusals:
confounding 25.09% (71), bow arc 21.55% (61), front-door 16.25% (46),
hedge 14.84% (42), c-component or district 13.78% (39), back-door 8.48% (24),
collider 2.47% (7). A reply may cite more than one term, so these do not sum to
the 25.44% that cite at least one.

**The mean alone overstates pro's behaviour and should not be quoted without the
median.** Every one of flash's 291 correct refusals is exactly 25 characters —
the `VERDICT:` line and nothing else, with no variance whatsoever. Pro's *median*
is also 25: its distribution is bimodal, and the 472.2 mean is carried by a
minority (p90 = 1933). Pro gives no justification on 74.2% of its correct
refusals. The honest statement is that pro reasons visibly on roughly a quarter of
cases and is otherwise as terse as flash, not that pro reasons and flash does not.

**Correctness of the cited obstruction was not audited.** The percentages above
are term *presence*. Two cases were verified by hand against the graph — a genuine
bow arc (`V0 -> V5` with `V0 <-> V5`) and a genuine hedge on
`{Steatosis, THepatitis, hepatomegaly}` — and both named the correct obstruction.
Both are recorded in the `hand_checked` field of the source file. **n = 2. No
correctness rate is claimed, and none can be inferred from these numbers.**

---

## 5. Other numbers whose provenance needs stating

| claim | status |
|---|---|
| Repair, main pool | **Only 3 of 6 rows are the 32768-token rerun**: flash-`all`, pro-`one_shot`, pro-`all`. flash-`one_shot` and flash-`oracle` are 8192 (parse-error 0.67% and 5.33%, so lightly affected). pro-`oracle` is 8192 with a **38% parse-error rate**; its 32768 rerun was killed and never completed. |
| Truncation, scale run | **Corrected 2026-09-15.** Flash: 0 of 600 (every row a fresh call with `finish_reason` recorded; largest response 13,973 tokens against a 32,768 budget). Pro: **3 of 600**, all `finish_reason = MAX_TOKENS` in `logs/llm/scale_verdict_t32768__gemini-3.1-pro-preview.jsonl`: instance 479 (n=40, unparseable), 592 (n=50, unparseable), 576 (n=50, VERDICT line present, counted as a false claim). So pro's truncation rate is 0.01 at n=40 and 0.02 at n=50, and both of its unparseable rows are truncations. The earlier "0.0000 at every size for both models" was an artefact: 599 of pro's 600 rows were served from the log cache, which at the time did not carry `finish_reason`, so the rows' `truncated` field is `None` and the metrics' `truncation_rate` read it as not truncated. Source and per-size recomputation: `results/13_truncation_audit.json` (`src/truncation_audit.py`). Effect of excluding the three: n=50 accuracy 0.9091 → 0.9184, false-claim 6/49 = 0.1224 → 5/48 = 0.1042; n=40 unchanged; overall 0.9415 → 0.9430 and 22/298 → 21/297. The shipped metrics are unchanged; the paper must say which treatment it uses. |
| Canonical known-answer set | **25 encoded, 24 headline** (`results/01_canonical.json`; provenance 12 primary-figure, 6 primary-text, 6 textbook, 1 secondary). The single exclusion from the headline count is `napkin`, flagged in-file as edge list not confirmed against a primary text. An earlier 27-case set (`results/01_known_answers.json`) is a *different*, non-nested set and is superseded. |
| y0 estimand defects (superseded 2026-09-24 — see the five-defect row below) | As of the 2026-08-18 audit, **two** were numerically demonstrated: `napkin` and Tikka & Karvanen Fig. 7. `results/01_canonical.json` counts a third, `tikka_fig8`, but that entry has `n_checks: 0` — it was never evaluated and is miscounted. **Citable magnitude for Fig. 7: 0.0086**, the max abs deviation of y0's expression from the exact interventional law at do(X=1) in the binary SCM drawn with seed 101 (0.0111 at do(X=0)). Source: `results/13_worked_example_y0_fig7.json`, written by `src/worked_example_y0_fig7.py` (added 2026-09-15), which also records the SCM parameters and every per-cell value, and whose seed-101 figure equals the seed-101 entry of `results/01_estimand_checks.json` (0.008612555340118073) to 1e-15. Over the five shipped seeds the do(X=1) figure is 0.0041–0.0165 for Fig. 7 and at most 3.58e-4 for `napkin`, both from `01_estimand_checks.json`. The figures 7.54e-4 and 2.42e-2 that stood in this row until 2026-09-15 came from an unseeded run that cannot be reproduced and are **superseded**; see the `01_estimand_checks.json` row below. |
| Total backend calls | **14,896,496** (summed across `results/*.json`), 0 disagreements, 0 backend errors. Not 15.0M. |
| Main-pool verdict budget, and pro truncation there | Both Gemini main-pool verdict runs used `max_output_tokens = 16384`, the `run_idbench.py` default: both were launched without `--max-tokens` (the authors' session record, 2026-08-17 20:25 and 20:30 UTC; the default was 16384 at 20:24). The Gemini log records of that run carry neither the budget nor `finish_reason`, but usage does: pro's largest `output + thoughts` is **16,380**, reached in 13 records and never exceeded; flash's largest is 15,089. Derived per row by `src/truncation_audit.py` → `results/13_truncation_audit.json`, which joins each result row to its log record by prompt bytes and response text: **pro has 13 responses cut at the ceiling, flash 0.** Of pro's 13: 7 yielded no verdict (random-0143, 0151, 0207, 0255, 0260, 0412, 0447, all ending mid-sentence with about 15.7k thinking tokens); 5 yielded a verdict only through `parse_verdict`'s whole-text fallback (next row): random-0064 and random-0275 counted as **false claims**, random-0113, 0137 and 0446 as correct; 1 (published-0538) had emitted a complete estimand block before the cut and counts as correct. Pro's other non-verdict outcomes are 1 format failure (random-0076, 15,799 tokens, an estimand block that does not parse and no VERDICT line) and 3 `RemoteProtocolError` disconnects (random-0172, 0302, 0353), so `unparseable_verdict: 11` = 7 truncations + 1 format failure + 3 transport errors. Metrics as shipped (reproduced exactly by the audit): accuracy 0.9779, false-claim 8/291 = 0.0275, miss 0.0168. With the 13 truncated responses excluded: **0.9811, 6/287 = 0.0209, 0.0169**. Flash is unchanged under either treatment (0.9833, 9/300, 0.0033). The shipped metrics files are untouched; the paper must say which treatment it uses. Confirmed 2026-09-15. |
| `parse_verdict` routes: whole-text and estimand fallbacks, all three models | A stored verdict reaches the metrics by one of three routes: a `VERDICT` line (the 120-character window after the word decided); the whole-text keyword scan (`VERDICT` absent, the word found elsewhere; separate from the documented estimand fallback and not mentioned in its docstring); or the estimand fallback (neither decided, an estimand block counts as a claim of identifiability; the main-pool Gemini runner requires a grammar-valid block, the scale-grid and second-vendor runners any JSON object). `results/13_truncation_audit.json` replays the parser per row and records the route in `route_split` (per outcome cell), `route_split_keys` (instance ids), and `by_size[n].route_split` on the scale grid; `strict_format_line` counts responses carrying a line that is exactly `VERDICT: IDENTIFIABLE` or `VERDICT: NOT IDENTIFIABLE`. **Flash and gpt-5.5, both pools: every scored response has a strict-format `VERDICT` line and every false claim and correct refusal is routed through it** (flash: 9/9 and 291/291 main, 51/51 and 249/249 scale; gpt-5.5: 0 and 300/300 main, 3/3 and 297/297 scale), so their comparison is like-for-like in route. **Pro is the only model with mixed routes.** Main pool: false claims 8 = 4 by `VERDICT` line + 2 by estimand fallback (random-0142, 0231) + 2 by whole-text scan on truncated text (random-0064, 0275); correct refusals 283 = 281 + 0 + 2 (random-0113, 0137, truncated); correct claims 293 = 281 + 11 + 1. Scale grid: false claims 22 = 16 + 6 (instances 280 at n=20; 467, 471, 476, 481 at n=40; 551 at n=50) + 0; correct refusals 276 all by `VERDICT` line; correct claims 287 = 284 + 3 + 0. The whole-text scan fired 5 times in all runs, all on truncated pro main-pool responses; the estimand fallback fired 13 + 9 times, all pro. By construction the estimand route can only add claims, never refusals, so for pro the no-`VERDICT`-line responses are asymmetric across labels. **Justification variant** (`justification_runs`): every scored response of all three models carries a strict-format `VERDICT` line and none contains a JSON block, so both fallbacks are structurally excluded; flash's 14 false claims (up from 9 under the plain prompt), pro's 3 and gpt-5.5's 0, and every correct refusal (286, 297, 300), are explicit lines; 0 truncations in the logs. **Repeat sampling** (`repeat_sampling`): every one of flash's 600 samples is a `VERDICT` line and all 9 of its non-unanimous instances are changes of stated verdict. Pro: 598 samples by `VERDICT` line, 2 by the estimand fallback; of its 5 non-unanimous instances 4 are changes of stated verdict and **1, `random-0353` (identifiable), is a change of route**: two samples reply `VERDICT: NOT IDENTIFIABLE`, the third replies with a bare estimand block and no `VERDICT` line, which the parser reads as a claim. Treating that instance as not a change of mind would make pro 4/200 = 0.020 non-unanimous instead of 5/200 = 0.025 and 8/600 pairwise flips instead of 10/600; flash is unchanged. `random-0352` (identifiable) has the same bare-block sample but all three samples claim, so it is unanimous. The paper keeps the shipped metrics as primary and discloses these routes. |
| `extract_json_block` fenced-before-bare fix (2026-09-24) | The estimand extractor's docstring said it took the LAST balanced object, but the code appended bare balanced objects after the fenced candidates and then iterated the list in reverse, so the EARLIEST bare object quoted in prose outranked the model's fenced answer. Fixed in `src/estimand_dsl.py`: fenced blocks first, latest-first; bare objects only as a fallback, latest-first. **Rows whose extraction changes, over every verdict run (main pool ×2, scale grid ×2, second vendor ×2, justification ×3, 4,500 rows): 3, all `gemini-3.1-pro-preview` main pool.** `published-0538` — graded expression was `P(MakeModel,VehicleYear)`, a fragment the model quoted while reasoning about the grammar; its single fenced block is a complete estimand that grades **correct at 1.11e-16** instead of refuted at 2.69e-01. `random-0007` — extraction returned `None` (recorded as a parse failure); the fenced block `P(V4|V2)` parses and grades **correct at 1.11e-16**. `random-0076` — still unparseable either way (the fenced block is the prompt's own back-door example copied verbatim, whose variables X, Y, Z are not in the graph); only the error text changes. All three replies are pro responses cut off at the 16,384-token ceiling. **No verdict changes, in either model, on any row** — confirmed by re-running the full score logic over all 600 rows per model. The shipped `results/` and metrics files were NOT overwritten. |
| Main-pool estimand counts after the extractor fix and with the shipped guards enforced | Category definitions are `run_idbench.py`'s own (lines 390–401): `true_positives` = scored, claimed identifiable, and truly identifiable; these partition into `numerically_checked` + `skipped_too_large` + `parse_failures`. **`estimand_correct_rate` = correct / checked, so parse failures and skipped instances are NOT in the denominator.** Flash: tp 299 = 174 checked + 125 skipped + 0 parse failures, **172/174 = 0.9885** correct, 2 refuted (`random-0229`, `random-0261`). Pro: tp 293 = 172 checked + 120 skipped + 1 parse failure (`random-0446`), **170/172 = 0.9884** correct, 2 refuted (`random-0049`, `random-0261`). Unchecked share of true positives: flash **125/299 = 0.4181**, pro **121/293 = 0.4130**. Shipped values were flash 177/179 = 0.9888 and pro 168/171 = 0.9825. |
| Flash's 5 over-cap graded estimands | The shipped flash file grades 5 instances whose enumeration exceeds `MAX_ENUM_BITS = 22`: `random-0262`, `random-0276`, `random-0278` (2^23) and `random-0283`, `random-0286` (2^25). They were graded before the guard was added (the guard exists because a worker died on dense instances); all 5 are correct at ~1e-15. Re-running `--stage score` today skips them, which is why flash's checked count falls 179 → 174 and correct 177 → 172 while the rate is unchanged at 0.9885. Pro has none: its run postdates the guard. |
| y0 estimand defects — **five**, not two | Rewritten 2026-09-24 (this row supersedes the count in the row above; it was itself briefly recorded as "three" earlier the same day, before the string-match rerun surfaced the last two). Five instances are numerically demonstrated, each confirmed by a **hand-coded evaluator written directly against the `Dist` API, independent of `estimand_eval.py` and the DSL parser**, in the style of `canonical.py`'s `est_tian_fig7`. Deviations are given two ways: **(g)** the shipped grader's protocol (seeds 101–102, `do(X=1)` only) and **(h)** the hand-coded protocol (seeds 101–105, both do-values); every expression integrates to 1.000000, so the error is in shape, not normalisation. (1) `napkin`. (2) Tikka & Karvanen Fig. 7 — 0.0086 (g, seed 101), see the worked example. (3) **`random-0229`**, main pool, `P(V6 \| do(V4))`, n=9 k=5: y0 emits `P(V6 \| V1)` although V6's parents are {V1, V2, V7}; **2.330e-02 (g), 2.330e-02 (h)**, 10/10 cells mismatch. (4) **`random-0285`**, main pool, `P(V0 \| do(V6))`, n=9 k=13: `Sum[V1,V4](P(V0\|V1) · P(V4\|V1,V6) · P(V1))`; **1.407e-03 (g), 8.116e-03 (h)**, 10/10 mismatch. (5) **`random-0287`**, main pool, `P(V6 \| do(V4))`, n=9 k=12: `Sum[V2,V3,V5](P(V6\|V2,V3,V5) · P(V2,V3,V5))`, which conditions on V2 and V5 but omits V4, the treatment, although V6's parents are {V3, V4}; **3.965e-02 (g), 6.880e-02 (h)** — the largest y0 deviation found in this work — 10/10 mismatch. All three main-pool cases are certified identifiable by both libraries, so the defect is in the returned expression, not the verdict; ananke exposes no expression and is untested in this respect. **On `random-0285` and `random-0287` both Gemini models produced estimands that verify at ~3e-16 while the library's did not**, which is the strongest available evidence that the numeric grader earns its cost: a syntactic comparison against y0 would have marked the models wrong and the library right. `results/01_canonical.json` additionally counts `tikka_fig8`, but that entry has `n_checks: 0` and was never evaluated; it is not among the five. |
| String-match counterfactual: would syntactic grading have worked? | Recomputed 2026-09-24 on the **final** correct-estimand sets (post extractor fix, guards as shipped): flash 172, pro 170. Every such estimand is compared with y0's expression for the same instance after canonicalising both (product factors sorted, vars and conditioners sorted within each probability term, sum ranges sorted; summation variables are the graph's own variables in both notations and so are not alpha-convertible). Instances whose y0 reference fails verification are excluded — the **same two for both models, `random-0285` and `random-0287`**, now catalogued as y0 defects in the row above. Flash: **170 compared, 48 identical (28.2%), 122 differ (71.8%)**. Pro: **168 compared, 46 identical (27.4%), 122 differ (72.6%)**. Kinds, flash / pro: model emits a bare `P(·)` where y0 emits a sum, 43 / 48; both sums differing inside, 68 / 63; both bare terms with different conditioning sets, 10 / 10; model a sum where y0 is bare, 1 / 1. Median rendered length: model 16 (flash) / 12 (pro) characters against 82 for y0. Typical pair (`random-0025`, `P(V3 \| do(V0))`): model `P(V3\|V0)`, y0 `P(V3\|V0,V1)`, both numerically exact. **A syntactic grader would have rejected about 72% of correct estimands.** Earlier figures of 70.9% / 72.3% on denominators of 175 / 166 came from the pre-fix sets and are superseded. Source: shipped `results/06_idbench__*__named.jsonl` and y0 0.2.11; the comparison script is not shipped. |
| Oracle condition, main pool | `--budget 15 --limit 150` for both models: every oracle prompt in the logs says "up to 15 times"; the 150 result rows per model are `pool[::2][:150]` of `07_repair_instances.jsonl` (every other instance); 144 distinct prompts reached the API because 6 of the 150 duplicate another instance in the subset. The budget was never exhausted: max calls used 13 (flash) and 6 (pro). Scale-grid oracle: same budget, n = 300. Confirmed 2026-09-15. |
| Scale-grid prompts | Byte-identical across flash, pro and gpt-5.5: all 600 expected prompts (`run_idbench.PROMPT` with the compact `run_repair.serialise`) appear with the same SHA in all three logs, 600 SHAs in common, no others, no multi-line prompts; output budget 32,768 for all three. The main pool is the case that differs (see §6 note on serialisation). Confirmed 2026-09-15. |
| Estimands unchecked | 40.1% (flash, 120/299) and 41.0% (pro, 120/293); the exact SCM check needs 2^(n+k) enumeration. |
| Verifier calibration | back-door and front-door reproduce to 2.2e-16; naive conditioning on the front-door graph is correctly rejected at **3.8e-2**. |
| Small-model ablation gaps | 0.5B-scrambled (0.4770), 0.5B-novel (0.4529) and 1.5B-novel (0.5363) **all exist**. The genuinely missing cells are **3B-scrambled and 3B-novel**, which were stopped mid-run. |
| `results/01_estimand_checks.json` magnitudes | Two runs must be distinguished. The **original** run (before 2026-08-17) drew its SCMs **unseeded** with a `make_scm` that was later lost; its failing-case magnitudes (7.54e-4, 2.42e-2) cannot be reproduced and are cited nowhere as of 2026-09-15. The **shipped** file (written 2026-08-17) was regenerated with the restored, seeded `make_scm` (seeds 101–105) and reproduces **byte for byte** in a fresh environment (checked 2026-09-14 during release verification): 13 match / 2 wrong, Fig. 7 max 0.0165 (seed 104), `napkin` max 3.58e-4. Its magnitudes are citable. The worked example in the row above fixes seed 101 so that the printed parameters and values can be recomputed by hand. |

---

## 6. Second vendor (paper §5.6) — `gpt-5.5-2026-04-23`

Added 2026-08-20. Same verdict task, same `PROMPT`, same `parse_verdict`, same
metric code: `src/run_vendor2.py` imports both from `run_idbench` rather than
re-specifying them, so the comparison is like-for-like by construction.

**Qualification, found 2026-09-15 from the logs: the graph serialisation is not
the same on the main pool.** `run_idbench.py` renders the graph with
`idbench.serialise` (one edge per line, with explanatory parentheticals);
`run_vendor2.py`, like `run_repair.py`, `run_scale.py`, `run_repeat.py` and
`run_justify.py`, imports the compact `run_repair.serialise` (one line per edge
type). The prompt template is identical, the graph block is not: the same
main-pool instance has prompt SHA `acb462da…` (537 tokens) in both Gemini
main-pool logs and `f43c4aea…` (493 tokens) in the gpt-5.5 main-pool log.
Consequences: "same prompt" for the main-pool vendor comparison means same
template, different serialisation; the designed repeat-sampling run used the
compact form while the 7/301 opportunistic flips in §2 come from the multi-line
main-pool prompts; the justification variant is one change relative to the
gpt-5.5 main-pool prompt and two relative to the Gemini main-pool prompts. On
the scale grid all three models received byte-identical prompts (§5 row).

| run | instances | calls | API errors | truncation | unparseable | wall clock | raw records |
|---|---|---|---|---|---|---|---|
| main pool | 600 | 579 | 0 | 0.0000 | 0.0000 | 2,392 s | `results/10_vendor2__gpt-5.5-2026-04-23__main__t32768.jsonl` |
| scale grid (n = 10..50) | 600 | 600 | 0 | 0.0000 | 0.0000 | 4,849 s | `results/10_vendor2__gpt-5.5-2026-04-23__scale__t32768.jsonl` |

Main pool used 579 calls for 600 instances: 10 were served from the pilot's cache
and the remainder from the pool's 8 duplicated `(graph, x, y)` keys (see §5).

Metrics: `results/10_vendor2_metrics__gpt-5.5-2026-04-23__{main,scale}__t32768.json`.
Verbatim prompts and responses: `logs/llm/vendor2_{main,scale}__gpt-5.5-2026-04-23.jsonl`.

### The pin is verifiable, not merely requested

The model was requested as the **dated snapshot** `gpt-5.5-2026-04-23`, and the
API **echoes the served model identifier** on every response. That echo is
recorded per call as `model_returned`:

> requested `gpt-5.5-2026-04-23` × 1189 calls; echoed `gpt-5.5-2026-04-23` × 1189
> calls. **Echo coverage 1189/1189.**

So for this vendor the pin can be checked from the logs after the fact, rather
than taken on trust.

**This does not extend to the Gemini runs.** The Gemini client logs the model
string that was *requested*; it does not capture a served-model identifier, because
`model_returned` was only added when the OpenAI client was written. The Gemini
figures therefore rest on the requested string alone, and
`gemini-3.1-pro-preview` is a floating preview name that can change without
notice. That asymmetry is a real reproducibility difference between the two
vendors' results and should be stated as such, not smoothed over.

### Headline figures

| | main pool | scale grid |
|---|---|---|
| accuracy | **0.9983** (599/600) | **0.9950** (597/600) |
| always-identifiable baseline | 0.5000 | 0.5000 |
| answer rate | 0.4983 | 0.5050 |
| false-claim rate | **0.0000** (0/300) | **0.0100** (3/300) |
| miss rate | 0.0033 | 0.0000 |

By family (main pool): published 0.9917 accuracy, 0.0000 false-claim, 0.0167 miss;
random **1.0000** accuracy, 0.0000 false-claim.

By size (scale grid) — accuracy / false-claim: n=10 1.0000 / 0.00; n=15 1.0000 /
0.00; n=20 0.9900 / 0.02; n=30 1.0000 / 0.00; n=40 1.0000 / 0.00; n=50 0.9800 /
0.04.

### What this changed in the paper

The accuracy–soundness decoupling **does not reproduce on this vendor**. Accuracy
holds at or near ceiling across a 5× size range and the false-claim rate never
exceeds 0.04, versus flash 0.2000 and pro 0.1224 at n=50. Three errors in 600 do
not form a trend (0, 0, 1, 0, 0, 2). §5.6 was rewritten around cross-model
variance rather than within-model degradation, and the negative result is stated
first. Gemini's degradation is real — truncation is 0.0000 there too — but it is
**model-specific, not a property of frontier models**.

### Refusal reasoning (extends §5.4)

Extracted from the main-pool records by the same script, `src/refusal_reasoning.py`,
into the same file, `results/06_refusal_reasoning.json`.

| | flash | pro | `gpt-5.5-2026-04-23` |
|---|---|---|---|
| correct refusals | 291 | 283 | **300** |
| length mean / median / p90 | 25 / 25 / 25 | 472.2 / 25 / 1933 | **25 / 25 / 25** |
| length min / max | 25 / 25 | 25 / 3180 | **25 / 25** |
| verdict-only, no justification | 291 (1.000) | 210 (0.742) | **300 (1.000)** |
| cites any obstruction term | 0 (0.000) | 72 (0.2544) | **0 (0.000)** |

`gpt-5.5` is identical to flash: every correct refusal is exactly 25 characters —
the bare `VERDICT: NOT IDENTIFIABLE` line — with zero variance and no obstruction
term anywhere in 300 replies. Two of three vendors emit no warrant at all, and the
silent one here is the *most accurate* model tested, so warrantlessness is not a
symptom of weakness. pro is the outlier, and is silent on 74.2% of its own correct
refusals.

**Scope limit.** This measures what models emit *under this prompt*, not what they
could produce. Both silent models are reasoning models spending internal tokens
(gpt-5.5 averaged 2,154 reasoning tokens per call on the pilot), so the reasoning
exists and is simply not surfaced. The claim is that the warrant is not available
to the user by default — not that the model has none. A prompt that asks for
justification was not run.
