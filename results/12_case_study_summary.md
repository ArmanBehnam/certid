# Real-world case study: candidates

Source of every number: `results/12_case_study_candidates.json`, produced by
`src/case_study.py`. Nothing here was run at scale; the largest computation is an
exhaustive frontier over k = 10 bidirected edges (985 oracle queries).

## Recommended: Robins, Hernán & Brumback (2000), Figure 1

*Marginal structural models and causal inference in epidemiology.* Epidemiology
11(5):550–560. Companion applied study in the same issue (Hernán, Brumback &
Robins, 561–570): the effect of zidovudine on survival in HIV-positive men.

**Provenance.** The figure was read directly from the scanned PDF (page 551,
rendered at 6× — `robins_fig1a.png` in the scratchpad), not from a summary. The
paper's prose defines the nodes and the differences between panels verbatim:
`L_k` = "the vector of all measured risk factors for the outcome", `U_k` = "all
unmeasured causal risk factors for Y", and "Figure 1b differs from Figure 1a only
in that the arrows from the unmeasured causal risk factors into the treatment
variables have been removed."

**Two edges I could not settle from the scan** — a direct `A0 → Y` and `L0 → U1`
— were evaluated as variants. **Every verdict and every frontier is identical
across all four variants**, so nothing below depends on them. (`A0 → Y` enters the
projected ADMG regardless, via `A0 → U1 → Y`.)

### Encoding (latent projection onto {L0, A0, L1, A1, Y})

Figure 1a (unmeasured confounding of treatment present):
- directed: L0→A0, L0→L1, L0→A1, L0→Y, A0→L1, A0→A1, A0→Y, L1→A1, L1→Y, A1→Y
- bidirected: **all 10 pairs** — U0 reaches every observed vertex, so it induces a
  complete bidirected graph.

Figure 1b (authors' working assumption, "no unmeasured confounders given L_k"):
- same directed edges
- bidirected: L0↔L1, L0↔Y, L1↔Y only

### Verdicts — both implementations agree on every query

| query | Fig 1a | Fig 1b |
|---|---|---|
| P(Y \| do(A0, A1)) — the authors' target | **not identifiable** | identifiable |
| P(Y \| do(A1)) | not identifiable | identifiable |
| P(Y \| do(A0)) | not identifiable | identifiable |

### Estimand check (Fig 1b, joint effect) — the authors' estimand is correct

The g-formula the MSM/IPTW literature targets,
`Σ_{l0,l1} P(y | l0,a0,l1,a1) P(l1 | l0,a0) P(l0)`, matches exact discrete-SCM
ground truth to **2.22e-16** over 5 random SCMs. The naive alternative the paper
warns against — treating L1 as an ordinary confounder,
`Σ_{l0,l1} P(y | l0,a0,l1,a1) P(l0,l1)` — is **wrong by 7.03e-3** on the same SCMs.
The paper's central methodological claim is numerically confirmed on its own graph.

### Frontier (Fig 1a) — what the authors assumed, and what they needed to

The authors' move from 1a to 1b deletes 7 bidirected edges: every edge incident to
a treatment. Under our framework that set is admissible but **not minimal**.

**Joint effect P(Y | do(A0,A1)): |F| = 5, sizes {6,6,6,6,7}.**
- **F1** = the authors' set minus `A0↔A1`. An unmeasured common cause of the two
  treatment decisions — physician prescribing style, say — that affects nothing
  else is harmless for the joint effect, because both A's are intervened on. The
  authors' assumption is one edge stronger than it needs to be.
- **F2–F5** are alternative routes that are *not* subsets of the authors' set: they
  retain some treatment confounding (e.g. F5 keeps `A0↔A1, A0↔L0, A1↔L0, A1↔L1`)
  and instead delete the covariate–outcome confounding `L0↔Y, L1↔Y, L0↔L1`.
- **Every element deletes both `A0↔Y` and `A1↔Y`.** Direct unmeasured confounding
  of treatment and outcome is a necessary assumption on every route.

**P(Y | do(A1)): |F| = 8, sizes {4,4,6,6,6,6,6,6}.** The two size-4 elements have
opposite semantics:
- F1 = `{A0↔A1, A1↔L0, A1↔L1, A1↔Y}` — "A1 is unconfounded given history"
- F8 = `{A0↔Y, A1↔Y, L0↔Y, L1↔Y}` — "the unmeasured factors do not directly affect Y"

Same size, so cardinality cannot separate them; choosing requires exactly the
domain judgement the paper is about.

**P(Y | do(A0)): |F| = 2, sizes {4,6}.** F1 = A0's four incident edges.

### Interpretive caveat that must appear in the paper

Frontier elements are statements at the ADMG level — which *pairwise confounding
relations* must be absent. They do not always correspond to erasing whole arrows
from the authors' DAG: F1 above keeps `A0↔A1` while dropping `A0↔L0`, yet in the
authors' DAG both arise from the single latent `U0`. Reading F1 back requires a
different latent structure (a latent touching only the two treatments). This is
the correct semantics for `Adm`, but it should be stated rather than left to the
reader.

---

## Alternatives considered

### Shrier & Platt (2008) — rejected: no latent variables
*Reducing bias through directed acyclic graphs.* BMC Med Res Methodol 8:70.
Verified from the PMC full text: the authors mark **no** variable as unmeasured in
Figure 2a, so every effect is identifiable by construction and the only
non-trivial question is adjustment-set validity — a back-door question, not an ID
question. Also: DAGitty's widely used transcription of this DAG disagrees with the
paper on node names (`TissueWeakness`, `PreGameProprioception` vs the paper's
`Minor Bruises`, `Pre-game Proprioception` appearing only in Fig 6), which is
itself a reason not to build on it.

### Carter et al. (2021) — rejected: assumptions are drawn, latents are not
*Mendelian randomisation for mediation analysis.* Eur J Epidemiol 36:465–478.
Figure 2 (read from the PMC image) is a schematic in which "No unmeasured
confounders" appears as annotation boxes on dashed lines. The latent confounders
are not nodes. Encoding them would be our inference, not the authors' statement.
Worth noting: if they *were* drawn, the exposure–mediator–outcome structure with
two latents gives a two-element, size-1 frontier — {X↔Y} (front-door) versus
{M↔Y} (exogenous exposure) — which is the paper's thesis in miniature.

### Not verified — offered if a genetic-epidemiology alternative is wanted
Burgess, Daniel, Butterworth & Thompson (2015), *Network Mendelian randomization*,
IJE. I believe its Figure 1 draws the confounder U as an explicit node affecting
exposure, mediator and outcome, which would give a non-trivial frontier. I have
**not** checked the figure and make no claim about its edges.

### Context
Tennant et al. (2021, IJE 50:620) report that **37% (53/144)** of applied DAGs in
health research include one or more unobserved variables — so a case study with
explicit latents is representative of a substantial minority of practice, not an
edge case.
