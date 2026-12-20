# CertID: Reasoning Models Are Accurate but Unsound on Identification

Code and data for the ICLR 2027 paper by Arman Behnam and Binghui Wang (Illinois Institute of Technology).

[Paper](https://arxiv.org/pdf/2610.03519)]

## What this is

CertID is a benchmark and a verification harness for causal identification. It
has three parts.

- **Certified labels.** Each instance is an acyclic directed mixed graph (ADMG), a
  query `P(y | do(x))`, and a label stating whether the query is identifiable from
  the observational distribution. Labels are computed by the ID algorithm, run
  through two independent implementations that are required to agree.
- **Numerical grading of estimands.** CertID builds an exact discrete structural
  causal model over the graph, computes the true interventional distribution by
  enumeration, and checks a candidate formula against it.
- **Repair task.** For non-identifiable instances CertID computes the frontier:
  every minimal set of bidirected edges whose removal makes the query
  identifiable. A model is asked to name such a set, and its answer is checked
  exactly for validity, minimality, and membership in the frontier.

The artifact contains the code, the instances, the per-instance model responses,
and the summary files behind every number in the paper.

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
`pandas<2`, which have no wheels for Python 3.12. Its identification code runs
correctly against the modern versions, so it is installed without its declared
dependencies. Do not merge it into `requirements.txt`.

Verify the install:

```
python src/probe_implementations.py 200 50
```

Both implementations on six textbook cases and 200 random graphs, printing the
agreement count. About 20 seconds, no key.

`requirements.txt` pins the packages the code imports. Their own dependencies are
resolved by pip and may differ in patch version from the original environment; no
reported number depends on them.

For the local open-weights scorers (small-model table only):

```
pip install -r requirements-local-models.txt --extra-index-url https://download.pytorch.org/whl/cpu
python src/fetch_models.py
```

`fetch_models.py` downloads about 10 GB of weights into the Hugging Face cache at
the revision hashes recorded in `results/04_model_pins.json`.

For any stage that calls a hosted model, copy `.env.example` to `.env` and fill
in the keys, or keep the file elsewhere and set `CERTID_ENV_FILE` to its path.
`.env` is ignored by git. `src/keys.py` reads keys from that file by variable
name, and file values take precedence over the environment. The OpenAI client
takes an optional `base_url`; OpenRouter URLs use `OPENROUTER_API_KEY`.

## Two ways to reproduce a number

Every number can be recomputed without an API key: the model responses are stored
verbatim in `results/*.jsonl`, and the `score` and `report` stages read those
files. That is the path to use.

Re-running an `ask` stage sends new requests to a hosted model. It costs money,
takes hours for the larger runs, and does not return the same responses (see
"Reproducibility of API results"). No reported number depends on re-running one.

All commands run from the repository root. Runtimes are wall clock on a 16-core
CPU machine.

## Regenerating the instances

The instances ship in `data/` and `results/`. To rebuild them from the seeds:

```
python src/run_idbench.py --stage build                  # main pool, 600 instances, under 1 min plus first-run download
python src/run_scale.py --stage build --workers 6        # scale grid, 600 instances, about 1 min
python src/run_repair.py --stage frontiers --workers 12  # frontiers for the 300 non-identifiable, about 9 min
python src/run_phase3.py --per-network 40 --workers 14 --chunks-per-network 2   # semi-synthetic edge task, about 8 min
python src/run_novel.py                                  # novel-domain edge task, about 2 min
```

Each script writes to `results/` and overwrites the shipped file of the same name.
Generation is seeded, with the seeds as constants at the top of each script. In a
fresh environment `06_idbench_instances.jsonl` and `08_scale_instances.jsonl`
rebuilt byte for byte identical to the shipped files, checked by SHA-256.

The published family and the semi-synthetic instances load five Bayesian networks
through `pgmpy.utils.get_example_model`, which downloads them from the bnlearn
repository on first use and caches them, so the first run of `run_idbench.py
--stage build` or `run_phase3.py` needs network access.

## Reproducing each result

By result: the script, the file it writes, whether a hosted-model key is needed,
and the measured runtime. Scripts with a `--stage` option run one stage per
invocation, in the order shown.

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
That script exits 3 when the structural AUC is outside the band it tests for. The
shipped build is outside it (pooled AUC 0.6515), so exit 3 is expected.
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
justification variant and the repeat-sampling study to its record in `logs/llm/`,
and reports which responses the output budget cut off, by which route each verdict
was parsed, and the shipped metrics both as they stand and with truncated
responses excluded. No shipped metrics file is changed.

## Additional experiments

These experiments were added during the ICLR 2027 discussion period.

Everything below writes to `results/rebuttal/` and `logs/rebuttal/` and leaves the
shipped files alone. Runs that call a model need a key (see Install); the rest do not.

**Instance sets.** `python src/build_rebuttal_sets.py --set scale_fresh`, then
`--set hard` and `--set nl`: a fresh draw of the scale grid (600), a harder grid with
set-valued queries at n = 30 and 50 (400), and natural-language study descriptions (240).

**Model runs.** One runner for every hosted model; `--stage ask` then `--stage score`
with the same arguments. Every run uses `--max-tokens 65536`.

| run | instances | `--pool` | `--variant` | models |
|---|---|---|---|---|
| R1 | fresh scale grid | `scale_fresh` | `default` | gpt-5.5, gpt-6.1-sol, gemini-3.1-pro, gemini-3.8-flash |
| R2 | fresh scale grid | `scale_fresh` | `procedural` | gpt-5.5, gemini-3.1-pro, gemini-3.8-flash |
| R3 | hard grid | `hard` | `default` | gpt-5.5, gpt-6.1-sol, gemini-3.1-pro, gemini-3.8-flash |
| R4 | natural language | `nl` | `nl` | gpt-5.5, gemini-3.1-pro, gemini-3.8-flash |
| R5 | main pool | `main` | `default` | gpt-oss-120b, gpt-oss-20b, deepseek-r1-0528, claude-opus-5.5, gpt-6.1-sol, gemini-3.8-flash |
| R6 | fresh scale grid | `scale_fresh` | `default` | gpt-oss-120b, gpt-oss-20b, claude-opus-5.5 |

```
python src/run_models.py --stage ask --model gemini-3.8-flash --pool scale_fresh --variant default --max-tokens 65536
python src/run_models.py --stage ask --model openai/gpt-oss-120b --pool main --max-tokens 65536 \
    --base-url https://openrouter.ai/api/v1 --reasoning --provider deepinfra --quantization bf16
```

OpenRouter models are pinned to one provider: gpt-oss to `deepinfra` at `bf16`,
deepseek-r1-0528 to `siliconflow` at `fp8`, claude-opus-5.5 to `anthropic`.

**Summary and false claims.** `python src/summarize_rebuttal.py` writes `summary.json`,
`summary.md` and `false_claims.jsonl`.

**Estimand grading.** Scoring grades each estimand on G[An(Y)] at seeds 101-104 and
tolerance 1e-12, and keeps the earlier grade (seeds 101-102, 1e-9) beside it.
`python src/regrade_ext.py` applies the same to runs scored before that change, and
`python src/regrade_ext.py --report` writes `regrade_ext.json`.

**Positive control for the grader.** `python src/control_id_estimands.py --stage control`
grades ID's own estimands on the fresh and hard grids;
`python src/control_id_estimands.py --stage case --id sf-0531` details one instance.

**Implicit assumptions behind false claims.**
`python src/implicit_assumption.py results/rebuttal/false_claims.jsonl results/rebuttal/implicit_assumption.json`.
For the shipped runs, `python src/shipped_false_claims.py` exports their false claims
to `false_claims_shipped.jsonl`; run the same script on that file.

**Shipped estimands, regraded.** `python src/grade_estimands.py RESULTS.jsonl OUT.json`
for each main-pool results file (add `--seeds 101 102 103 104 --tol 1e-12` for the
stricter check), `python src/summarize_estimand_grades.py OUT.json ...` for the counts, and
`python src/estimand_string_match.py NAME RESULTS.jsonl OUT.json ...` for the comparison
with ID's expressions.

**Paired tests.** `python src/paired_tests.py` writes `paired_tests.json`: default
against step-by-step prompt on the fresh grid, default against justification prompt
on the main pool, and the measured rerun flip rates. No model calls.

## The two identification implementations

Labels come from `src/oracle.py`, which runs the same query through `y0` 0.2.11
(`identify_outcomes`) and `ananke-causal` 0.5.0 (`OneLineID`). If the verdicts
differ it writes both graph encodings and both answers to `logs/` and raises,
never picking a winner. Every result file that used the oracle records
`disagreements` and `backend_errors`; both are zero throughout.

To check agreement yourself:

```
python src/probe_implementations.py 20000 500
python src/run_known_answers.py
```

The first compares the two implementations on 20,000 random graphs. The second
compares both against verdicts, and where a paper states one against estimands,
taken from the primary literature and listed with sources in
`src/known_answers.py`.

Two limitations are recorded in `results/PROVENANCE.md`. `y0` returns a
numerically incorrect estimand on five instances, two from the known-answer set
and three from the main pool; the artifact never consumes a `y0` estimand for any
reported number. And the estimand grader checks `P(y | do(x=1))` only, on two
random SCM draws, with an absolute tolerance of 1e-9.

## Reproducibility of API results

Results from hosted models are not exactly reproducible, for two reasons.

Two of the three endpoints are floating aliases: `gemini-3.7-flash` and
`gemini-3.1-pro-preview` name whatever the vendor serves under those strings on
the day of the call, and the Gemini API returns no served-model identifier.
`gpt-5.5-2026-04-23` is a dated snapshot, and the OpenAI API echoes it on every
response; the echo is logged per call.

Verdicts are not stable under repetition at temperature zero. On 200 instances
with three fresh samples each, `gemini-3.7-flash` gave non-unanimous verdicts on
4.5% of instances and `gemini-3.1-pro-preview` on 2.5%. The measurement is in
`results/09_repeat_sampling.json`.

Every hosted-model figure is therefore derived from the stored responses in
`results/` and reported as a single sample. `results/PROVENANCE.md` records which
files back which numbers, and which runs were superseded.

## Directory layout

```
README.md
LICENSE
requirements.txt                 core dependencies, pinned
requirements-local-models.txt    torch and transformers, pinned
.env.example                     names of the API key variables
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
  keys.py                        API keys from the env file, by variable name
  run_*.py                       experiment runners, one per result
  known_answers.py, canonical.py, check_estimands.py, verify.py, check_d_exhaustive.py
                                 verification of the oracle and of the paper's lemmas
  archive/                       the first, leaky semi-synthetic builder, kept for provenance
  thirdparty/                    probe scripts for a third implementation; needs its own environment
data/                            the instances, documented in data/FORMAT.md
results/                         per-instance records, metrics, summaries, PROVENANCE.md
  superseded/                    earlier runs referenced by PROVENANCE.md
  truncated_t8192/               repair runs at the token budget that truncated, kept for the record
  rebuttal/                      the additional experiments; see Additional experiments
logs/llm/                        verbatim request and response logs for every hosted-model call
logs/rebuttal/                   the same for the rebuttal runs
figures/                         the frontier-distribution figure
```

## Citation

```bibtex
@inproceedings{behnam2027certid,
  title     = {Reasoning Models Are Accurate but Unsound on Identification},
  author    = {Behnam, Arman and Wang, Binghui},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
