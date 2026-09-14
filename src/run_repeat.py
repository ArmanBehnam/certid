"""Designed repeat-sampling: how stable is a temperature-0 verdict?

Paper section 5.3 currently reports 7 verdict flips out of 301 repeated prompts
(2.33%). That set is OPPORTUNISTIC -- those prompts happened to be issued twice
during development, typically after an error or a resumed run, so the repeated
subset is not random and may correlate with difficulty. A reviewer can fairly
object to it.

This replaces it with a designed measurement:
  * 200 instances from the main pool, stratified 100 identifiable / 100 not
  * 3 samples per instance per model, temperature 0
  * FRESH calls -- the client is constructed with use_cache=False, so repeats of
    an identical prompt are not served from the response cache. Without that the
    three samples would be identical by construction and measure nothing.

Reported:
  * fraction of instances whose 3 samples are not unanimous, with bootstrap CI
  * pairwise verdict flip rate (comparable to the opportunistic 2.33%)
  * whether disagreement concentrates in any difficulty stratum
  * accuracy of 3-sample majority vote vs single-sample accuracy

Run:
    python src/run_repeat.py --stage ask --model gemini-3.7-flash
    python src/run_repeat.py --stage report
"""

from __future__ import annotations

import argparse
import json
import random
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
SEED = 20260819
N_INSTANCES = 200
N_SAMPLES = 3
MODELS = ["gemini-3.7-flash", "gemini-3.1-pro-preview"]


def select_instances(n: int = N_INSTANCES) -> list[dict]:
    """Stratified: n/2 identifiable, n/2 not, sampled with a fixed seed."""
    rows = [
        json.loads(l)
        for l in (ROOT / "results" / "06_idbench_instances.jsonl")
        .read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    rng = random.Random(SEED)
    idf = [r for r in rows if r["identifiable"]]
    non = [r for r in rows if not r["identifiable"]]
    rng.shuffle(idf)
    rng.shuffle(non)
    return idf[: n // 2] + non[: n // 2]


def stage_ask(args) -> dict:
    import concurrent.futures as cf

    from gemini_client import GeminiClient

    rows = select_instances(args.instances)
    client = GeminiClient(
        model=args.model, temperature=0.0, max_output_tokens=args.max_tokens,
        log_tag=f"repeat_s{N_SAMPLES}", use_cache=False,       # <-- fresh calls
    )
    jobs = [(i, r, s) for i, r in enumerate(rows) for s in range(args.samples)]

    def run(job):
        i, r, s = job
        g = ADMG.from_dict(r["graph"])
        prompt = PROMPT.format(graph=serialise(g, r["x"], r["y"]),
                               x=r["x"], y=r["y"])
        resp = client.generate(prompt)
        blob = extract_json_block(resp["text"]) if resp["ok"] else None
        return i, s, dict(
            sample=s, api_ok=resp["ok"], api_error=resp["error"],
            finish_reason=resp.get("finish_reason"),
            truncated=resp.get("truncated"),
            predicted_identifiable=(
                parse_verdict(resp["text"], has_estimand=isinstance(blob, dict))
                if resp["ok"] else None),
            response_len=len(resp["text"] or ""),
        )

    out = {i: dict(rows[i], samples=[None] * args.samples) for i in range(len(rows))}
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = {pool.submit(run, j): j for j in jobs}
        for done, fut in enumerate(cf.as_completed(futs), 1):
            i, s, rec = fut.result()
            out[i]["samples"][s] = rec
            if done % 50 == 0:
                print(f"  {done}/{len(jobs)}", flush=True)

    dest = ROOT / "results" / f"09_repeat__{args.model.replace('/', '_')}.jsonl"
    with dest.open("w", encoding="utf-8") as fh:
        for i in range(len(rows)):
            fh.write(json.dumps(out[i]) + "\n")
    return dict(model=args.model, instances=len(rows), samples_each=args.samples,
                calls=client.stats()["calls"], errors=client.stats()["errors"],
                cache_disabled=not client.use_cache,
                wall_clock_seconds=round(time.perf_counter() - t0, 2),
                dest=dest.name)


def _bootstrap(flags: list[int], n_boot: int = 10000, seed: int = SEED):
    """Percentile bootstrap over instances."""
    if not flags:
        return None, None
    rng = random.Random(seed)
    n = len(flags)
    means = []
    for _ in range(n_boot):
        means.append(sum(flags[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4)


def _summarise(rows: list[dict]) -> dict:
    usable, not_unanimous, pair_flips, pair_total = [], [], 0, 0
    maj_correct = single_correct = single_total = 0
    for r in rows:
        vs = [s["predicted_identifiable"] for s in r["samples"] if s]
        if any(v is None for v in vs) or len(vs) < 2:
            continue
        usable.append(r)
        nu = int(len(set(vs)) > 1)
        not_unanimous.append(nu)
        for a in range(len(vs)):
            for b in range(a + 1, len(vs)):
                pair_total += 1
                pair_flips += int(vs[a] != vs[b])
        maj = sum(vs) * 2 > len(vs)
        maj_correct += int(maj == r["identifiable"])
        # single-sample accuracy: average over the individual samples
        single_correct += sum(int(v == r["identifiable"]) for v in vs)
        single_total += len(vs)
    n = len(usable)
    lo, hi = _bootstrap(not_unanimous)
    return dict(
        instances_usable=n,
        frac_not_unanimous=round(sum(not_unanimous) / n, 4) if n else None,
        frac_not_unanimous_ci95=[lo, hi],
        n_not_unanimous=sum(not_unanimous),
        pairwise_flip_rate=round(pair_flips / pair_total, 4) if pair_total else None,
        pairwise_flips=f"{pair_flips}/{pair_total}",
        majority_vote_accuracy=round(maj_correct / n, 4) if n else None,
        single_sample_accuracy=round(single_correct / single_total, 4)
        if single_total else None,
        majority_minus_single=round(
            maj_correct / n - single_correct / single_total, 4)
        if n and single_total else None,
    )


def stage_report(args) -> dict:
    rep = dict(design=dict(
        instances=N_INSTANCES, samples=N_SAMPLES, seed=SEED,
        cache="disabled (use_cache=False): every sample is a fresh API call",
        note=("replaces the opportunistic 7/301 = 2.33% figure, which came from "
              "prompts repeated for operational reasons rather than by design"),
    ))
    for m in MODELS:
        p = ROOT / "results" / f"09_repeat__{m.replace('/', '_')}.jsonl"
        if not p.exists():
            rep[m] = {"status": "not run"}
            continue
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()
                if l.strip()]
        d = _summarise(rows)
        d["by_label"] = {
            ("identifiable" if lab else "not_identifiable"): _summarise(
                [r for r in rows if r["identifiable"] is lab])
            for lab in (True, False)
        }
        d["by_family"] = {
            fam: _summarise([r for r in rows if r["family"] == fam])
            for fam in sorted({r["family"] for r in rows})
        }
        # difficulty strata: bidirected-edge count
        def bucket(r):
            k = r["n_bidirected"]
            return "k<=5" if k <= 5 else ("6<=k<=12" if k <= 12 else "k>=13")
        d["by_k_stratum"] = {
            b: _summarise([r for r in rows if bucket(r) == b])
            for b in ["k<=5", "6<=k<=12", "k>=13"]
        }
        d["n_truncated_samples"] = sum(
            1 for r in rows for s in r["samples"] if s and s.get("truncated"))
        rep[m] = d
    dest = ROOT / "results" / "09_repeat_sampling.json"
    dest.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2)[:4000])
    return dict(wrote=dest.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["ask", "report"], required=True)
    ap.add_argument("--model", default="gemini-3.7-flash")
    ap.add_argument("--instances", type=int, default=N_INSTANCES)
    ap.add_argument("--samples", type=int, default=N_SAMPLES)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=32768)
    args = ap.parse_args()
    rep = {"ask": stage_ask, "report": stage_report}[args.stage](args)
    print(json.dumps(rep, indent=2)[:2000])


if __name__ == "__main__":
    main()
