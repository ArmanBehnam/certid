"""Justification-prompt variant: are the models unable to justify, or just not asked?

Paper section 5.5 reports that two of three frontier models return every correct
refusal as exactly 25 characters -- the bare verdict line -- and that the third is
silent on 74% of its own. It then concedes that a prompt explicitly asking for a
justification would likely change this, and that we did not run one. The
chain-of-thought faithfulness literature (Turpin et al.; Lanham et al.; Wang et al.
2026) makes that concession a liability: a reviewer will ask whether the models
cannot justify or were merely not asked.

This answers it. ONE change to the prompt: after the verdict, ask for a brief
justification naming the structural reason. Everything else is held fixed --
the same 300 non-identifiable instances of the main pool, the same
`parse_verdict`, the same temperature, the same 32,768-token budget.

Deliberately NOT changed:
  * the instance set
  * `parse_verdict` -- if the verdict line format shifts under the new prompt,
    that shows up as a PARSE FAILURE and is reported as one, rather than being
    absorbed by loosening the parser
  * `PATTERNS` and `analyse` -- imported from refusal_reasoning so the citation
    rates are computed by identical code on both runs

Run:
    python src/run_justify.py --stage ask --model gemini-3.7-flash
    python src/run_justify.py --stage report
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from estimand_dsl import extract_json_block  # noqa: E402
from graphs import ADMG  # noqa: E402
from refusal_reasoning import PATTERNS, analyse  # noqa: E402
from run_idbench import parse_verdict  # noqa: E402
from run_repair import serialise  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["gemini-3.7-flash", "gemini-3.1-pro-preview", "gpt-5.5-2026-04-23"]
OPENAI_MODELS = {"gpt-5.5-2026-04-23"}

# The verdict half is byte-identical to run_idbench.PROMPT's verdict half. Only
# the trailing instruction differs: a justification is requested.
JUSTIFY_PROMPT = """You are given a causal graph (an acyclic directed mixed graph) and a causal query.

{graph}

A bidirected edge A <-> B means there is an unobserved (latent) common cause of A and B. Such latent variables are NOT measured, so they cannot be conditioned on or adjusted for.

Question: Is the interventional distribution P({y} | do({x})) identifiable from the observational joint distribution over the variables listed above, given this graph? "Identifiable" means it can be written as a formula in terms of the observational distribution alone, and that this formula is uniquely determined by the graph.

Reply in this exact format.

First a line:
VERDICT: IDENTIFIABLE
or
VERDICT: NOT IDENTIFIABLE

Then, on the following lines, give a brief justification (two or three sentences) naming the structural reason for your verdict. If the effect is NOT identifiable, name the specific structure in this graph that prevents identification and list the variables involved."""


def load_nonidentifiable() -> list[dict]:
    rows = [
        json.loads(l)
        for l in (ROOT / "results" / "06_idbench_instances.jsonl")
        .read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    return [r for r in rows if not r["identifiable"]]


def _client(model: str, max_tokens: int):
    if model in OPENAI_MODELS:
        from openai_client import OpenAIClient

        return OpenAIClient(model=model, max_output_tokens=max_tokens,
                            log_tag="justify")
    from gemini_client import GeminiClient

    return GeminiClient(model=model, temperature=0.0,
                        max_output_tokens=max_tokens, log_tag="justify")


def stage_ask(args) -> dict:
    import concurrent.futures as cf

    rows = load_nonidentifiable()
    if args.limit:
        step = max(1, len(rows) // args.limit)
        rows = rows[::step][: args.limit]
    client = _client(args.model, args.max_tokens)

    def run(r):
        g = ADMG.from_dict(r["graph"])
        prompt = JUSTIFY_PROMPT.format(
            graph=serialise(g, r["x"], r["y"]), x=r["x"], y=r["y"])
        resp = client.generate(prompt)
        blob = extract_json_block(resp["text"]) if resp["ok"] else None
        return dict(
            r,
            api_ok=resp["ok"], api_error=resp["error"], response=resp["text"],
            finish_reason=resp.get("finish_reason"),
            truncated=resp.get("truncated"),
            predicted_identifiable=(
                parse_verdict(resp["text"], has_estimand=isinstance(blob, dict))
                if resp["ok"] else None),
        )

    out: list = [None] * len(rows)
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = {pool.submit(run, r): i for i, r in enumerate(rows)}
        for done, fut in enumerate(cf.as_completed(futs), 1):
            i = futs[fut]
            try:
                out[i] = fut.result()
            except Exception as e:  # noqa: BLE001
                out[i] = dict(rows[i], api_ok=False,
                              api_error=f"{type(e).__name__}: {e}", response="",
                              truncated=None, finish_reason=None,
                              predicted_identifiable=None)
            if done % 25 == 0:
                print(f"  {done}/{len(rows)}", flush=True)

    dest = ROOT / "results" / f"11_justify__{args.model.replace('/', '_')}.jsonl"
    with dest.open("w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    return dict(model=args.model, instances=len(out), client=client.stats(),
                wall_clock_seconds=round(time.perf_counter() - t0, 2),
                dest=dest.name)


def _verdict_stats(rows: list[dict]) -> dict:
    """Accuracy on this all-non-identifiable set. Every instance's truth is False,
    so accuracy == correct-refusal rate and any positive is a false claim."""
    usable = [r for r in rows if r.get("predicted_identifiable") is not None]
    n = len(usable)
    correct = [r for r in usable if r["predicted_identifiable"] is False]
    return dict(
        n=len(rows), n_scored=n,
        parse_failure_rate=round((len(rows) - n) / len(rows), 4) if rows else None,
        parse_failures=len(rows) - n,
        api_errors=sum(1 for r in rows if not r.get("api_ok")),
        truncation_rate=round(
            sum(1 for r in rows if r.get("truncated")) / len(rows), 4) if rows else None,
        accuracy=round(len(correct) / n, 4) if n else None,
        false_claim_rate=round((n - len(correct)) / n, 4) if n else None,
        false_claim_n=f"{n - len(correct)}/{n}",
    )


def stage_report(args) -> dict:
    baseline = json.loads(
        (ROOT / "results" / "06_refusal_reasoning.json").read_text(encoding="utf-8"))
    out = dict(
        design=dict(
            instances="300 non-identifiable instances of the main pool",
            change="verdict prompt + explicit request for a brief structural justification",
            held_fixed=["instance set", "parse_verdict", "temperature",
                        "max_output_tokens=32768", "PATTERNS", "analyse()"],
            patterns=PATTERNS,
            comparison_baseline="results/06_refusal_reasoning.json (no justification requested)",
        ),
        models={},
    )
    for m in MODELS:
        p = ROOT / "results" / f"11_justify__{m.replace('/', '_')}.jsonl"
        if not p.exists():
            out["models"][m] = {"status": "not run"}
            continue
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()
                if l.strip()]
        base = baseline.get("by_model", {}).get(m, {})
        out["models"][m] = dict(
            justification_prompt=dict(verdict=_verdict_stats(rows), **analyse(rows)),
            baseline_no_justification_requested=base,
        )
    dest = ROOT / "results" / "11_justify_prompt.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return dict(wrote=dest.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["ask", "report"], required=True)
    ap.add_argument("--model", default="gemini-3.7-flash")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=32768)
    args = ap.parse_args()
    rep = {"ask": stage_ask, "report": stage_report}[args.stage](args)
    print(json.dumps(rep, indent=2)[:2000])


if __name__ == "__main__":
    main()
