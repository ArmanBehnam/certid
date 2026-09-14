"""Experiment 3: the verdict task on a second vendor.

Every capability claim in the paper currently rests on one model family. This runs
the SAME verdict task, the SAME prompt, the SAME parser and the SAME metrics on
`gpt-5.5-2026-04-23` over:

  * the 600-instance main pool   (results/06_idbench_instances.jsonl)
  * the 600-instance scale grid  (results/08_scale_instances.jsonl, n = 10..50)

Nothing about the task is re-specified here -- PROMPT and parse_verdict are
imported from run_idbench so the comparison is like-for-like.

Two questions this is meant to answer, both called out in the report:
  1. does the accuracy--soundness DECOUPLING reproduce? (false-claim rate rising
     with graph size while accuracy holds)
  2. is the false-claim rate at n=50 comparable to Gemini's?

Truncation and parse-failure are first-class columns, and the
always-identifiable baseline sits beside every accuracy figure.

Run:
    python src/run_vendor2.py --stage ask --pool main
    python src/run_vendor2.py --stage ask --pool scale
    python src/run_vendor2.py --stage report --pool main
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
from run_idbench import PROMPT, parse_verdict  # noqa: E402
from run_repair import serialise  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = "gpt-5.5-2026-04-23"
SIZES = [10, 15, 20, 30, 40, 50]

POOLS = {
    "main": ROOT / "results" / "06_idbench_instances.jsonl",
    "scale": ROOT / "results" / "08_scale_instances.jsonl",
}


def _slug(args) -> str:
    return f"{args.model.replace('/', '_')}__{args.pool}__t{args.max_tokens}"


def stage_ask(args) -> dict:
    import concurrent.futures as cf

    from openai_client import OpenAIClient

    rows = [json.loads(l) for l in POOLS[args.pool].read_text(encoding="utf-8")
            .splitlines() if l.strip()]
    if args.limit:
        step = max(1, len(rows) // args.limit)
        rows = rows[::step][: args.limit]

    client = OpenAIClient(model=args.model, max_output_tokens=args.max_tokens,
                          log_tag=f"vendor2_{args.pool}")

    def run(r):
        g = ADMG.from_dict(r["graph"])
        prompt = PROMPT.format(graph=serialise(g, r["x"], r["y"]),
                               x=r["x"], y=r["y"])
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
                              api_error=f"{type(e).__name__}: {e}",
                              response="", truncated=None, finish_reason=None,
                              predicted_identifiable=None)
            if done % 25 == 0:
                print(f"  {done}/{len(rows)}", flush=True)

    dest = ROOT / "results" / f"10_vendor2__{_slug(args)}.jsonl"
    with dest.open("w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    return dict(model=args.model, pool=args.pool, instances=len(out),
                client=client.stats(),
                wall_clock_seconds=round(time.perf_counter() - t0, 2),
                dest=dest.name)


def _score(rs: list[dict]) -> dict:
    if not rs:
        return dict(n=0)
    usable = [r for r in rs if r.get("predicted_identifiable") is not None]
    n = len(usable)
    if not n:
        return dict(n=len(rs), n_scored=0,
                    unparseable_rate=1.0,
                    truncation_rate=round(
                        sum(1 for r in rs if r.get("truncated")) / len(rs), 4))
    truly = [r for r in usable if r["identifiable"]]
    corr = [r for r in usable if r["predicted_identifiable"] == r["identifiable"]]
    nonid = [r for r in usable if not r["identifiable"]]
    fc = [r for r in nonid if r["predicted_identifiable"]]
    miss = [r for r in truly if not r["predicted_identifiable"]]
    return dict(
        n=len(rs), n_scored=n,
        accuracy=round(len(corr) / n, 4),
        always_identifiable_baseline=round(len(truly) / n, 4),
        answer_rate_identifiable=round(
            sum(1 for r in usable if r["predicted_identifiable"]) / n, 4),
        false_claim_rate=round(len(fc) / len(nonid), 4) if nonid else None,
        false_claim_n=f"{len(fc)}/{len(nonid)}",
        miss_rate=round(len(miss) / len(truly), 4) if truly else None,
        truncation_rate=round(sum(1 for r in rs if r.get("truncated")) / len(rs), 4),
        unparseable_rate=round((len(rs) - n) / len(rs), 4),
        api_errors=sum(1 for r in rs if not r.get("api_ok")),
        mean_k=round(statistics.mean(r["n_bidirected"] for r in rs), 1),
    )


def stage_report(args) -> dict:
    src = ROOT / "results" / f"10_vendor2__{_slug(args)}.jsonl"
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    rep = dict(model=args.model, pool=args.pool, max_tokens=args.max_tokens,
               overall=_score(rows))
    if args.pool == "main":
        rep["by_family"] = {f: _score([r for r in rows if r["family"] == f])
                            for f in sorted({r["family"] for r in rows})}
    else:
        rep["by_size"] = {str(s): _score([r for r in rows if r["size_cell"] == s])
                          for s in SIZES}
    dest = ROOT / "results" / f"10_vendor2_metrics__{_slug(args)}.json"
    dest.write_text(json.dumps(dict(rep, per_instance=rows), indent=2),
                    encoding="utf-8")
    printable = {k: v for k, v in rep.items() if k != "per_instance"}
    print(json.dumps(printable, indent=2)[:4000])
    return dict(wrote=dest.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["ask", "report"], required=True)
    ap.add_argument("--pool", choices=["main", "scale"], required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=32768)
    args = ap.parse_args()
    rep = {"ask": stage_ask, "report": stage_report}[args.stage](args)
    print(json.dumps(rep, indent=2)[:2000])


if __name__ == "__main__":
    main()
