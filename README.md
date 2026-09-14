# Identifiability frontier benchmark

## What this is

This artifact is a benchmark and a verification harness for causal
identification. Each instance is an acyclic directed mixed graph (ADMG), a query
`P(y | do(x))`, and a label stating whether the query is identifiable from the
observational distribution. Labels are computed by the ID algorithm, run through
two independent implementations that are required to agree. For non-identifiable
instances the artifact also computes the frontier: every minimal set of
bidirected edges whose removal makes the query identifiable. A second component
grades estimands numerically. It builds an exact discrete structural causal model
over the graph, computes the true interventional distribution by enumeration, and
checks a candidate formula against it. The artifact contains the code, the
instances, the per-instance model responses, and the summary files behind every
number in the paper.

## Install

Python 3.12 is required. The pinned versions in `requirements.txt` are the ones
the reported numbers were produced with.

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux, macOS
pip install -r requirements.txt
pip install --no-deps ananke-causal==0.5.0
```

The second `pip install` is deliberate. `ananke-causal` declares `numpy<2` and
`pandas<2`, which have no wheels for Python 3.12 and fail to build. Its
identification code is correct against the modern versions, so it is installed
without its declared dependencies. Do not merge it into `requirements.txt`.

Verify the install:

```
python src/probe_implementations.py 200 50
```

This runs both implementations on six textbook cases and 200 random graphs and
prints the agreement count. It takes about 20 seconds and needs no key.

`requirements.txt` pins the packages the code imports. Their own dependencies
are resolved by pip at install time and may differ in patch version from the
original environment; none of the reported numbers depend on them.

For the local open-weights scorers (small-model table only):

```
pip install -r requirements-local-models.txt --extra-index-url https://download.pytorch.org/whl/cpu
python src/fetch_models.py
```

`fetch_models.py` downloads about 10 GB of weights into the Hugging Face cache at
the revision hashes recorded in `results/04_model_pins.json`.

For any stage that calls a hosted model, copy `.env.example` to `.env` and fill
in the keys. `.env` is ignored by git. The Gemini client reads `GEMINI_API_KEY`
from the environment; the OpenAI client reads `OPENAI_API_KEY` from the
environment or from `.env`.

## Two ways to reproduce a number

Every number in the paper can be recomputed without any API key. The model
responses are stored verbatim in `results/*.jsonl`, and the `score` and `report`
stages below read those files. This is the path a reviewer should use.

Re-running an `ask` stage sends new requests to a hosted model. It costs money,
takes hours for the larger runs, and does not return the same responses (see
"Reproducibility of API results" below). Nothing in the paper depends on
re-running an `ask` stage.

All commands are run from the repository root. Runtimes are wall clock on a
16-core CPU machine.

## Regenerating the instances

The instances ship in `data/` and `results/`. To rebuild them from the seeds:

```
python src/run_idbench.py --stage build                  # main pool, 600 instances, under 1 min plus first-run download
python src/run_scale.py --stage build --workers 6        # scale grid, 600 instances, about 1 min
python src/run_repair.py --stage frontiers --workers 12  # frontiers for the 300 non-identifiable, about 9 min
python src/run_phase3.py --per-network 40 --workers 14 --chunks-per-network 2   # semi-synthetic edge task, about 8 min
python src/run_novel.py                                  # novel-domain edge task, about 2 min
```

Each script writes to `results/` and overwrites the shipped file of the same
name. Generation is seeded; the seeds are constants at the top of each script.
In a fresh environment, `06_idbench_instances.jsonl` and
`08_scale_instances.jsonl` rebuilt byte for byte identical to the shipped files
(checked by SHA-256).

The published family and the semi-synthetic instances load five Bayesian
networks through `pgmpy.utils.get_example_model`, which downloads them from the
bnlearn repository on first use and caches them. The first run of
`run_idbench.py --stage build` or `run_phase3.py` therefore needs network access.
Later runs do not.

## Reproducing each result

Listed by result. Each line names the script, the file it writes, whether a
hosted-model key is needed, and the measured runtime. Scripts with a `--stage`
option run one stage per invocation; stages must run in the order shown.

**Implementation survey and cross-implementation agreement.**
`python src/probe_implementations.py` writes `results/00_implementations_probe.json`.
No key. About 40 s for the 20,000-instance cross-check.

**Canonical known-answer set.**
`python src/canonical.py` writes `results/01_canonical.json`. No key. 7 s.
`python src/check_estimands.py` writes `results/01_estimand_checks.json`. No key. About 1 min.

**Theorem checks A, B, C.**
`python src/verify.py` writes `results/01_verification.json`. No key. 93 s.

**Directed-edge monotonicity search (check D).**
`python src/check_d_exhaustive.py --n 4 --workers 14` then `--n 5 --workers 14`
write `results/01_checkD_n4.json` and `results/01_checkD_n5.json`. No key.
23 s and 30 min.

**Frontier structure.**
`python src/run_phase2.py --stage validate --instances 300 --workers 14`, 21 min.
`python src/run_phase2.py --stage grid --per-cell 500 --workers 14`, 134 min.
`python src/run_phase2.py --stage greedy-recall --instances 280 --workers 14`, 16 min.
`python src/run_phase2.py --stage dense-uncapped --per-cell 500 --workers 14`, 41 min.
`python src/analyse_phase2.py` and `python src/plot_phase2.py` produce
`results/02_frontier_derived.json` and `figures/02_frontier_distribution.*`.
No key for any of these.

**Semi-synthetic construction and the structural band.**
`python src/run_phase3.py --per-network 40 --workers 14 --chunks-per-network 2`, 8 min.
`python src/check_band.py results/03_instances.jsonl` writes `results/03_band_check.json`, under 1 min.
This script exits with code 3 when the structural AUC is outside the band it
tests for. The shipped build is outside the band (pooled AUC 0.6515), so exit
code 3 is the expected result and is not a failure of the script.
`python src/verify_phase3.py` re-verifies every instance against a fresh oracle.
No key.

**Small-model edge task.**
`python src/run_phase4.py --stage llm --condition published --model Qwen/Qwen2.5-0.5B-Instruct --threads 16`
and likewise for `scrambled`, `novel`, and the 1.5B and 3B models. Writes
`results/04_scores/*.json`. Needs the local weights, no API key. 6 to 35 min per
model and condition on CPU. Baselines: `python src/run_phase4.py --stage baselines`.

**Identifiability benchmark (verdict task).**
Build: `python src/run_idbench.py --stage build`. No key, under 1 min.
Ask: `python src/run_idbench.py --stage ask --model gemini-3.7-flash --condition named --concurrency 8`.
Gemini key. 5 min for flash, about 50 min for `gemini-3.1-pro-preview`.
Score: `python src/run_idbench.py --stage score --model gemini-3.7-flash --condition named --workers 10`.
No key. About 3 min. Reads the stored responses and writes
`results/06_idbench_metrics__<model>__named.json`.

**Second vendor.**
`python src/run_vendor2.py --stage ask --pool main --concurrency 8` and `--pool scale`.
OpenAI key. 40 min and 81 min.
`python src/run_vendor2.py --stage report --pool main` and `--pool scale`. No key, seconds.

**Repair benchmark.**
Frontiers: `python src/run_repair.py --stage frontiers --workers 12`. No key, 9 min.
Ask: `python src/run_repair.py --stage ask --model <model> --condition one_shot --max-tokens 32768 --concurrency 8`.
Conditions are `one_shot`, `all`, and `oracle` (add `--budget 15 --limit 150`).
Key required. 4 to 90 min per model and condition.
Report: `python src/run_repair.py --stage report --model <model> --condition <condition> --workers 10`.
No key, about 5 min. Writes `results/07_repair_metrics__<model>__<condition>.json`.

**Scale grid.**
Ask: `python src/run_scale.py --stage ask --model <model> --task verdict --concurrency 8` and
`--task repair --condition one_shot`, `--task repair --condition oracle --budget 15`.
Key required. 6 min to 2 h per run.
Report: `python src/run_scale.py --stage report --model <model> --task <task> [--condition <c>]`.
No key. Verdict reports take seconds; repair reports compute frontiers and take up to 10 min.
Figure data with bootstrap intervals: `python src/scale_figure_data.py` writes
`results/08_scale_figure.csv`. No key, about 1 min.

**Repeat sampling.**
`python src/run_repeat.py --stage ask --model <model> --instances 200`. Gemini key.
12 min for flash, 96 min for pro. The client is constructed with the response
cache disabled, so every sample is a fresh request.
`python src/run_repeat.py --stage report` writes `results/09_repeat_sampling.json`. No key.

**Justification prompt.**
`python src/run_justify.py --stage ask --model <model>` for each of the three
models. Key required. 4 to 35 min.
`python src/run_justify.py --stage report` writes `results/11_justify_prompt.json`. No key.

**Refusal reasoning.**
`python src/refusal_reasoning.py` writes `results/06_refusal_reasoning.json`
from the stored responses. No key, seconds.

**Case study.**
`python src/case_study.py` writes `results/12_case_study_candidates.json`. No key, about 1 min.

**Worked example, y0 estimand defect.**
`python src/worked_example_y0_fig7.py` writes `results/13_worked_example_y0_fig7.json`.
No key, under 10 s. One seeded SCM draw on the Tikka and Karvanen Figure 7 case:
the SCM parameters, the exact interventional law, the published estimand and the
expression `y0` returns, per outcome cell.

**Truncation audit.**
`python src/truncation_audit.py` writes `results/13_truncation_audit.json`. No key,
under 1 min. Joins every verdict row of the main pool, the scale grid, the
justification variant and the repeat-sampling study to its record in
`logs/llm/` and reports which responses were cut off by the output budget, by
which route each verdict was parsed, and the shipped metrics both as they stand
and with the truncated responses excluded. The shipped metrics files are not
changed.

## The two identification implementations

Labels come from `src/oracle.py`. It runs the same query through `y0` 0.2.11
(`y0.algorithm.identify.identify_outcomes`) and `ananke-causal` 0.5.0
(`ananke.identification.OneLineID`). If the two verdicts differ it writes both
graph encodings and both answers to `logs/` and raises. It never picks a winner.
Every result file that used the oracle records `disagreements` and
`backend_errors` in its `oracle` block; both are zero throughout.

To check agreement yourself:

```
python src/probe_implementations.py 20000 500
python src/run_known_answers.py
```

The first compares the two implementations on 20,000 random graphs. The second
compares both against verdicts and, where a paper states one, estimands taken
from the primary literature, listed with sources in `src/known_answers.py`.

Two limitations are recorded in `results/PROVENANCE.md`. `y0` returned a
numerically incorrect estimand on two of the known-answer cases; the artifact
never consumes a `y0` estimand for any reported number. And the estimand grader
checks `P(y | do(x=1))` only, on two random SCM draws, with an absolute
tolerance of 1e-9.

## Reproducibility of API results

Results from hosted models are not exactly reproducible, for two reasons.

Two of the three endpoints are floating aliases. `gemini-3.7-flash` and
`gemini-3.1-pro-preview` name whatever model the vendor serves under those
strings on the day of the call, and the Gemini API does not return a served-model
identifier. `gpt-5.5-2026-04-23` is a dated snapshot, and the OpenAI API echoes
it on every response; the echoed identifier is logged per call.

Verdicts are not stable under repetition at temperature zero. On 200 instances
with three fresh samples each, `gemini-3.7-flash` gave non-unanimous verdicts on
4.5% of instances and `gemini-3.1-pro-preview` on 2.5%. The measurement is in
`results/09_repeat_sampling.json`.

For this reason every hosted-model figure in the paper is derived from the
stored responses in `results/`, and the paper reports them as single samples.
`results/PROVENANCE.md` records which files back which numbers, which runs were
superseded, and why.

## Directory layout

```
README.md
LICENSE
requirements.txt                 core dependencies, pinned
requirements-local-models.txt    torch and transformers, pinned
.env.example                     names of the two API key variables
src/                             all code
  graphs.py                      ADMG representation and library adapters
  oracle.py                      two-implementation identification oracle
  frontier.py                    exhaustive, pruned, and greedy frontier enumeration
  scm.py, estimand_eval.py, estimand_dsl.py
                                 exact SCM ground truth and estimand grading
  generate.py, idbench.py, semisynthetic.py, phantom.py, novel_domains.py
                                 instance construction
  gemini_client.py, openai_client.py
                                 hosted-model clients; every call logged verbatim
  run_*.py                       experiment runners, one per result
  known_answers.py, canonical.py, check_estimands.py, verify.py, check_d_exhaustive.py
                                 verification of the oracle and of the paper's lemmas
  archive/                       the first, leaky semi-synthetic builder, kept for provenance
  thirdparty/                    probe scripts for a third implementation; needs its own environment
data/                            the instances, documented in data/FORMAT.md
results/                         per-instance records, metrics, summaries, PROVENANCE.md
  superseded/                    earlier runs referenced by PROVENANCE.md
  truncated_t8192/               repair runs at the token budget that truncated, kept for the record
logs/llm/                        verbatim request and response logs for every hosted-model call
figures/                         the frontier-distribution figure
```
