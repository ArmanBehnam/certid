"""Paired verdict comparisons from stored results, with no new model calls.

fresh grid  default prompt (R1) against the step-by-step prompt (R2) on the same
            instances, for gpt-5.5, gemini-3.1-pro and gemini-3.8-flash: on the
            300 non-identifiable instances, claim-to-refusal and refusal-to-claim
            flips; on the 300 identifiable ones, miss-to-claim and claim-to-miss.
main pool   the justification prompt against the default prompt on the 300
            non-identifiable main-pool instances, for the three shipped models.
reruns      verdict flips between identical prompts: the opportunistic repeats
            in the main-pool Gemini call logs, and the designed three-sample
            repeat run.

Each paired comparison reports the two discordant counts and the exact
McNemar p-value (two-sided binomial test on the discordant pairs). Pairs where
either verdict is missing are counted and left out.

Run:
    python src/paired_tests.py
"""

from __future__ import annotations

import collections
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from estimand_dsl import extract_json_block  # noqa: E402
from run_idbench import parse_verdict  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "rebuttal"
FRESH = ["gpt-5.5-2026-04-23", "gemini-3.1-pro-preview", "gemini-3.8-flash"]
DEFAULT_MAIN = {
    "gemini-3.7-flash": RES / "06_idbench__gemini-3.7-flash__named.jsonl",
    "gemini-3.1-pro-preview": RES / "06_idbench__gemini-3.1-pro-preview__named.jsonl",
    "gpt-5.5-2026-04-23": RES / "10_vendor2__gpt-5.5-2026-04-23__main__t32768.jsonl",
}


def jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def iid(r: dict) -> str:
    return str(r.get("instance_id", r.get("instance_index")))


def mcnemar_exact(b: int, c: int) -> float:
    from scipy.stats import binomtest

    return 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)


def paired(a_rows: list[dict], b_rows: list[dict], identifiable: bool) -> dict:
    """Verdict changes from run a to run b on instances with the given label."""
    a = {iid(r): r.get("predicted_identifiable") for r in a_rows if r["identifiable"] == identifiable}
    b = {iid(r): r.get("predicted_identifiable") for r in b_rows if r["identifiable"] == identifiable}
    common = sorted(set(a) & set(b))
    both = [i for i in common if a[i] is not None and b[i] is not None]
    table = collections.Counter((a[i], b[i]) for i in both)
    claim_to_refusal, refusal_to_claim = table[(True, False)], table[(False, True)]
    return dict(
        instances=len(common), paired=len(both), missing_verdict=len(common) - len(both),
        claims_a=sum(a[i] for i in both), claims_b=sum(b[i] for i in both),
        both_claim=table[(True, True)], both_refuse=table[(False, False)],
        claim_to_refusal=claim_to_refusal, refusal_to_claim=refusal_to_claim,
        mcnemar_exact_p=mcnemar_exact(claim_to_refusal, refusal_to_claim),
        claim_to_refusal_ids=[i for i in both if a[i] and not b[i]],
        refusal_to_claim_ids=[i for i in both if b[i] and not a[i]],
    )


def fresh_grid() -> dict:
    out = {}
    for m in FRESH:
        r1 = jsonl(OUT / f"{m}__scale_fresh__default__t65536.jsonl")
        r2 = jsonl(OUT / f"{m}__scale_fresh__procedural__t65536.jsonl")
        out[m] = dict(non_identifiable=paired(r1, r2, False), identifiable=paired(r1, r2, True))
    return out


def justification() -> dict:
    return {m: dict(non_identifiable=paired(jsonl(p), jsonl(RES / f"11_justify__{m}.jsonl"), False))
            for m, p in DEFAULT_MAIN.items()}


def log_reruns() -> dict:
    """Identical main-pool prompts sent more than once, from the Gemini call logs."""
    out = {}
    for m in ("gemini-3.7-flash", "gemini-3.1-pro-preview"):
        groups = collections.defaultdict(list)
        for r in jsonl(ROOT / "logs" / "llm" / f"idbench_named__{m}.jsonl"):
            if r.get("ok"):
                groups[r["prompt_sha"]].append(r["text"])
        rep = {k: v for k, v in groups.items() if len(v) > 1}

        def verdict(t):
            return parse_verdict(t, has_estimand=isinstance(extract_json_block(t), dict))

        flipped = [k for k, v in rep.items() if len({verdict(t) for t in v}) > 1]
        out[m] = dict(unique_prompts=len(groups), repeated_prompts=len(rep),
                      text_differed=sum(len(set(v)) > 1 for v in rep.values()),
                      verdict_flipped=len(flipped),
                      flip_rate=len(flipped) / len(rep) if rep else None)
    return out


def repeat_sampling() -> dict:
    out = {}
    for m in ("gemini-3.7-flash", "gemini-3.1-pro-preview"):
        rows = jsonl(RES / f"09_repeat__{m}.jsonl")
        non_unanimous, pairs, flips = 0, 0, 0
        for r in rows:
            v = [s["predicted_identifiable"] for s in r["samples"]]
            non_unanimous += len(set(v)) > 1
            for x, y in itertools.combinations(v, 2):
                pairs += 1
                flips += x != y
        out[m] = dict(instances=len(rows), non_unanimous=non_unanimous,
                      non_unanimous_rate=non_unanimous / len(rows),
                      pairwise_flips=flips, pairs=pairs, pairwise_flip_rate=flips / pairs)
    return out


def main() -> None:
    rep = dict(fresh_grid_default_vs_procedural=fresh_grid(),
               main_pool_default_vs_justification=justification(),
               reruns=dict(main_pool_call_logs=log_reruns(), repeat_sampling=repeat_sampling()))
    (OUT / "paired_tests.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    for section, body in rep.items():
        print(section)
        for k, v in body.items():
            print(" ", k, json.dumps(v, default=str)[:600])


if __name__ == "__main__":
    main()
