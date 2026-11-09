"""The verdict task on any hosted model: OpenAI direct, OpenRouter, Gemini direct.

The default variant is the task exactly as run on gpt-5.5-2026-04-23 by
run_vendor2: run_idbench.PROMPT with run_repair's compact serialisation, and
parse_verdict with the any-JSON estimand rule. `--stage verify` regenerates
prompts and checks them byte for byte against the prompts in the GPT-5.5 logs.

Sampling: nothing beyond the output budget is sent to OpenAI-compatible
endpoints; Gemini gets temperature 0, as in the original protocol. What was sent
is recorded on every call.

Scoring reuses run_vendor2's metrics and adds the numeric estimand check from
run_idbench for every claimed-identifiable response on an identifiable instance.

Run:
    python src/run_models.py --stage verify --pool main
    python src/run_models.py --stage ask --pool main --model openai/gpt-oss-120b \
        --base-url https://openrouter.ai/api/v1 --ids results/rebuttal/pilot_ids.txt
    python src/run_models.py --stage score (same arguments as ask)
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from estimand_dsl import DSLParseError, extract_json_block, parse  # noqa: E402
from graphs import ADMG  # noqa: E402
from run_idbench import PROMPT, check_estimand, parse_verdict  # noqa: E402
from run_repair import serialise  # noqa: E402
from run_vendor2 import POOLS, SIZES, _score  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "rebuttal"
LOGS = ROOT / "logs" / "rebuttal"
OPENROUTER_URL = "https://openrouter.ai/api/v1"
VARIANTS = {"default": PROMPT}
GPT55 = {
    "main": (ROOT / "logs" / "llm" / "vendor2_main__gpt-5.5-2026-04-23.jsonl",
             ROOT / "results" / "10_vendor2__gpt-5.5-2026-04-23__main__t32768.jsonl"),
    "scale": (ROOT / "logs" / "llm" / "vendor2_scale__gpt-5.5-2026-04-23.jsonl",
              ROOT / "results" / "10_vendor2__gpt-5.5-2026-04-23__scale__t32768.jsonl"),
}


def jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def iid(r: dict) -> str:
    return str(r["instance_id"] if "instance_id" in r else r["instance_index"])


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def build_prompt(r: dict, variant: str) -> str:
    g = ADMG.from_dict(r["graph"])
    return VARIANTS[variant].format(graph=serialise(g, r["x"], r["y"]), x=r["x"], y=r["y"])


def api(args) -> str:
    if args.base_url:
        return "openrouter" if "openrouter.ai" in args.base_url else "openai_compatible"
    return "gemini" if args.model.startswith("gemini") else "openai"


def slug(args) -> str:
    s = f"{args.model.replace('/', '_')}__{args.pool}__{args.variant}__t{args.max_tokens}"
    if args.provider:
        s += "__" + args.provider.replace("/", "_")
    return s


def load_rows(args, default_limit: int = 0) -> list[dict]:
    rows = jsonl(POOLS[args.pool])
    if args.ids:
        want = [l.strip() for l in Path(args.ids).read_text(encoding="utf-8").splitlines()
                if l.strip()]
        by_id = {iid(r): r for r in rows}
        missing = [w for w in want if w not in by_id]
        if missing:
            raise SystemExit(f"ids not in the {args.pool} pool: {missing[:5]}")
        rows = [by_id[w] for w in want]
    limit = args.limit or default_limit
    if limit:
        step = max(1, len(rows) // limit)
        rows = rows[::step][:limit]
    return rows


def verdict_route(text: str, has_estimand: bool):
    """parse_verdict's answer and the branch of it that decided."""
    v = parse_verdict(text, has_estimand=has_estimand)
    if v is None:
        return None, None
    up = text.upper()
    idx = up.find("VERDICT")
    window = up[idx:idx + 120] if idx >= 0 else up
    if "IDENTIFIABLE" in window:
        return v, "verdict_line" if idx >= 0 else "whole_text"
    return v, "estimand_block"


def model_limits(args) -> tuple[int | None, list | None]:
    """Maximum output tokens for the model, and OpenRouter's endpoint list."""
    a = api(args)
    if a == "openrouter":
        import httpx

        r = httpx.get(f"{OPENROUTER_URL}/models/{args.model}/endpoints", timeout=60)
        r.raise_for_status()
        eps = [dict(provider=e.get("provider_name"), tag=e.get("tag"),
                    quantization=e.get("quantization"),
                    context_length=e.get("context_length"),
                    max_completion_tokens=e.get("max_completion_tokens"))
               for e in r.json()["data"]["endpoints"]]
        pool = eps
        if args.provider:
            pool = [e for e in eps if args.provider in (e["tag"], (e["tag"] or "").split("/")[0])]
            if not pool:
                raise SystemExit(f"no OpenRouter endpoint matches provider {args.provider!r}")
        caps = [e["max_completion_tokens"] for e in pool if e["max_completion_tokens"]]
        return (max(caps) if caps else None), eps
    if a == "gemini":
        from google import genai

        from keys import get_key

        client = genai.Client(api_key=get_key("GEMINI_API_KEY"))
        return client.models.get(model=args.model).output_token_limit, None
    return None, None


def make_client(args, budget: int):
    tag = f"rebuttal_{args.pool}_{args.variant}"
    if api(args) == "gemini":
        from gemini_client import GeminiClient

        return GeminiClient(model=args.model, temperature=0.0, max_output_tokens=budget,
                            log_tag=tag, request_timeout_s=600.0, use_cache=False,
                            log_dir=LOGS / "llm")
    from openai_client import OpenAIClient

    extra = None
    if args.provider:
        extra = {"provider": {"order": [args.provider], "allow_fallbacks": False}}
    return OpenAIClient(model=args.model, max_output_tokens=budget, log_tag=tag,
                        use_cache=False, base_url=args.base_url, extra_body=extra,
                        log_dir=LOGS / "llm")


def stage_verify(args) -> dict:
    log, rows_file = GPT55[args.pool]
    # Many responses are identical, so a log record is tied to an instance by
    # asking whether the instance's stored response is a logged reply to its prompt.
    replies: dict[str, set] = collections.defaultdict(set)
    for r in jsonl(log):
        if r.get("prompt"):
            replies[sha256(r["prompt"])].add(r.get("text"))
    response_by_id = {iid(r): r.get("response") for r in jsonl(rows_file)}
    checks = []
    for r in load_rows(args, default_limit=20):
        h = sha256(build_prompt(r, "default"))
        checks.append(dict(instance_id=iid(r), sha256=h, in_log=h in replies,
                           same_instance=response_by_id.get(iid(r)) in replies.get(h, ())))
    whole_pool = [sha256(build_prompt(r, "default")) in replies for r in jsonl(POOLS[args.pool])]
    rep = dict(pool=args.pool, log=log.name, distinct_logged_prompts=len(replies),
               checked=len(checks), matched=sum(c["in_log"] for c in checks),
               matched_same_instance=sum(c["same_instance"] for c in checks),
               whole_pool_matched=f"{sum(whole_pool)}/{len(whole_pool)}",
               checks=checks)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"prompt_check__{args.pool}.json").write_text(
        json.dumps(rep, indent=2), encoding="utf-8")
    return {k: v for k, v in rep.items() if k != "checks"}


def stage_ask(args) -> dict:
    import concurrent.futures as cf

    rows = load_rows(args)
    cap, endpoints = model_limits(args)
    budget = min(args.max_tokens, cap) if cap else args.max_tokens
    LOGS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{slug(args)}.jsonl"
    done = {r["instance_id"] for r in jsonl(log) if r.get("ok")} if log.exists() else set()
    todo = [r for r in rows if iid(r) not in done]

    client = make_client(args, budget)
    sent = client.params()
    lock = threading.Lock()

    def run(r):
        prompt = build_prompt(r, args.variant)
        t0 = time.perf_counter()
        resp = client.generate(prompt)
        u = resp.get("usage") or {}
        rec = dict(
            instance_id=iid(r), pool=args.pool, variant=args.variant, model=args.model,
            api=api(args), base_url=args.base_url, provider_pinned=args.provider,
            prompt_sha256=sha256(prompt), sampling=sent,
            ok=resp["ok"], error=resp["error"],
            model_returned=resp.get("model_returned"), provider=resp.get("provider"),
            finish_reason=resp.get("finish_reason"), truncated=resp.get("truncated"),
            input_tokens=u.get("prompt_tokens"), output_tokens=u.get("output_tokens"),
            reasoning_tokens=u.get("reasoning_tokens", u.get("thoughts_tokens")),
            output_includes_reasoning=api(args) != "gemini",
            cost=u.get("cost"), latency_s=resp.get("seconds"),
            wall_s=round(time.perf_counter() - t0, 3), attempt=resp.get("attempt"),
            utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            text=resp["text"],
        )
        with lock:
            with log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    t0 = time.perf_counter()
    n_ok = 0
    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [pool.submit(run, r) for r in todo]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            n_ok += bool(fut.result()["ok"])
            if i % 10 == 0:
                print(f"  {i}/{len(todo)}", flush=True)

    meta_path = RESULTS / f"runs__{slug(args)}.json"
    runs = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else []
    runs.append(dict(
        utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        model=args.model, api=api(args), base_url=args.base_url,
        provider_pinned=args.provider, pool=args.pool, variant=args.variant,
        max_tokens_requested=args.max_tokens, model_max_output=cap, budget_sent=budget,
        sampling=sent, instances=len(rows), already_done=len(rows) - len(todo),
        asked=len(todo), ok=n_ok, openrouter_endpoints=endpoints,
        wall_clock_seconds=round(time.perf_counter() - t0, 2)))
    meta_path.write_text(json.dumps(runs, indent=2), encoding="utf-8")
    return {k: v for k, v in runs[-1].items() if k != "openrouter_endpoints"}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 1) if xs else None


def stage_score(args) -> dict:
    import concurrent.futures as cf

    log = LOGS / f"{slug(args)}.jsonl"
    latest: dict[str, dict] = {}
    for rec in jsonl(log):
        if rec["ok"] or not latest.get(rec["instance_id"], {}).get("ok"):
            latest[rec["instance_id"]] = rec
    rows = []
    for r in load_rows(args):
        rec = latest.get(iid(r))
        if rec is None:
            continue
        g = ADMG.from_dict(r["graph"])
        text = rec["text"] if rec["ok"] else ""
        blob = extract_json_block(text) if rec["ok"] else None
        v, route = verdict_route(text, isinstance(blob, dict)) if rec["ok"] else (None, None)
        node, perr = None, None
        if v is True:
            if blob is None:
                perr = "no JSON object found"
            else:
                try:
                    node = parse(blob, list(g.vertices))
                except DSLParseError as e:
                    perr = str(e)
        rows.append(dict(
            r, api_ok=rec["ok"], api_error=rec["error"], response=text,
            finish_reason=rec["finish_reason"], truncated=rec["truncated"],
            predicted_identifiable=v, verdict_route=route,
            verdict_from_estimand_fallback=route == "estimand_block",
            estimand_node=node, estimand_parse_error=perr, estimand_check=None,
            model_returned=rec["model_returned"], provider=rec["provider"],
            input_tokens=rec["input_tokens"], output_tokens=rec["output_tokens"],
            reasoning_tokens=rec["reasoning_tokens"], cost=rec["cost"],
            latency_s=rec["latency_s"], prompt_sha256=rec["prompt_sha256"]))

    jobs = [i for i, r in enumerate(rows)
            if r["identifiable"] and r["predicted_identifiable"] and r["estimand_node"]]
    if jobs:
        with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(check_estimand, rows[i], rows[i]["estimand_node"]): i
                    for i in jobs}
            for fut in cf.as_completed(futs):
                try:
                    res = fut.result()
                except Exception as e:  # noqa: BLE001
                    res = dict(checked=False, reason=f"worker failed: {type(e).__name__}: {e}")
                rows[futs[fut]]["estimand_check"] = res

    tp = [r for r in rows if r["identifiable"] and r["predicted_identifiable"]]
    checked = [r for r in tp if (r["estimand_check"] or {}).get("checked")]
    out_tok = [(r["output_tokens"] or 0) + (r["reasoning_tokens"] or 0)
               if api(args) == "gemini" else r["output_tokens"] for r in rows]
    costs = [r["cost"] for r in rows if r["cost"] is not None]
    rep = dict(
        model=args.model, api=api(args), base_url=args.base_url,
        provider_pinned=args.provider, pool=args.pool, variant=args.variant,
        max_tokens=args.max_tokens, log=log.name,
        overall=_score(rows),
        verdict_routes=dict(collections.Counter(str(r["verdict_route"]) for r in rows)),
        truncated=sum(1 for r in rows if r["truncated"]),
        unparseable_verdict=sum(1 for r in rows if r["api_ok"] and r["predicted_identifiable"] is None),
        estimand=dict(
            true_positives=len(tp),
            parse_failures=sum(1 for r in tp if r["estimand_parse_error"]),
            numerically_checked=len(checked),
            numerically_correct=sum(1 for r in checked if r["estimand_check"]["correct"]),
            not_checked=collections.Counter(
                (r["estimand_check"] or {}).get("reason", "no estimand")
                for r in tp if not (r["estimand_check"] or {}).get("checked")).most_common(),
        ),
        usage=dict(
            mean_input_tokens=_mean(r["input_tokens"] for r in rows),
            mean_output_tokens_incl_reasoning=_mean(out_tok),
            mean_reasoning_tokens=_mean(r["reasoning_tokens"] for r in rows),
            mean_latency_s=_mean(r["latency_s"] for r in rows),
            cost_reported=round(sum(costs), 6) if costs else None,
            calls_with_cost=len(costs),
        ),
        served_models=dict(collections.Counter(str(r["model_returned"]) for r in rows)),
        providers=dict(collections.Counter(str(r["provider"]) for r in rows)),
    )
    if args.pool == "main":
        rep["by_family"] = {f: _score([r for r in rows if r["family"] == f])
                            for f in sorted({r["family"] for r in rows})}
    else:
        rep["by_size"] = {str(s): _score([r for r in rows if r["size_cell"] == s])
                          for s in SIZES}
    rep["by_n_vertices"] = {str(n): _score([r for r in rows if r["n_vertices"] == n])
                            for n in sorted({r["n_vertices"] for r in rows})}
    with (RESULTS / f"{slug(args)}.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    (RESULTS / f"metrics__{slug(args)}.json").write_text(
        json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["verify", "ask", "score"], required=True)
    ap.add_argument("--pool", choices=["main", "scale"], required=True)
    ap.add_argument("--model", default="gpt-5.5-2026-04-23")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--provider", default=None, help="OpenRouter provider slug to pin")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="default")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default=None, help="file of instance ids, one per line")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8, help="processes for the estimand check")
    args = ap.parse_args()
    if args.provider and api(args) != "openrouter":
        ap.error("--provider needs an OpenRouter --base-url")
    rep = {"verify": stage_verify, "ask": stage_ask, "score": stage_score}[args.stage](args)
    print(json.dumps(rep, indent=2)[:4000])


if __name__ == "__main__":
    main()
