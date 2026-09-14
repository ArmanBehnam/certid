"""Run the identifiability benchmark against a model, and score it.

Metrics
  accuracy            -- on the identifiable / not-identifiable decision
  false_claim_rate    -- asserted IDENTIFIABLE when it provably is not. This is
                         the headline: an unsound claim, not a missed opportunity.
  miss_rate           -- asserted NOT identifiable when it is. Conservative error.
  estimand_correct    -- among TRUE POSITIVES (correctly said identifiable), does
                         the returned formula actually compute P(y|do(x))?
                         Checked numerically against exact discrete-SCM ground
                         truth over several SCMs, via the same evaluator that
                         checked y0's own estimands.
  parse_failure_rate  -- model claimed identifiable but produced no estimand
                         conforming to the grammar. Reported, never retried and
                         never imputed.

Our system scores 1.0 on the decision by construction, because it calls ID. The
comparison is a frontier model against a certified procedure.

Run:
    python src/run_idbench.py --stage build
    python src/run_idbench.py --stage ask --model gemini-2.5-pro --condition named
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from estimand_dsl import (  # noqa: E402
    DSLParseError,
    compare_dsl_to_truth,
    extract_json_block,
    parse,
)
from graphs import ADMG  # noqa: E402
from idbench import build_pool, scramble, serialise  # noqa: E402
from oracle import Oracle  # noqa: E402
from scm import make_scm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 20260815
SCM_SEEDS = [101, 102]
SCM_MAX_N = 9           # 2^n enumeration; above this the exact check is skipped
TOL = 1e-9

PROMPT = """You are given a causal graph (an acyclic directed mixed graph) and a causal query.

{graph}

A bidirected edge A <-> B means there is an unobserved (latent) common cause of A and B. Such latent variables are NOT measured, so they cannot be conditioned on or adjusted for.

Question: Is the interventional distribution P({y} | do({x})) identifiable from the observational joint distribution over the variables listed above, given this graph? "Identifiable" means it can be written as a formula in terms of the observational distribution alone, and that this formula is uniquely determined by the graph.

Reply in this exact format.

First a line:
VERDICT: IDENTIFIABLE
or
VERDICT: NOT IDENTIFIABLE

If and only if your verdict is IDENTIFIABLE, then give the estimand as a JSON object in a fenced code block, using this grammar:
  {{"type": "p", "vars": ["Y"], "given": ["X","Z"]}}      a probability term P(Y | X, Z); "given" may be []
  {{"type": "product", "factors": [ <node>, ... ]}}         a product of terms
  {{"type": "sum", "over": ["Z"], "body": <node>}}          a sum over the values of Z
  {{"type": "fraction", "num": <node>, "den": <node>}}      a quotient

For example, the back-door formula P(y|do(x)) = sum_z P(y|x,z) P(z) is written:
```json
{{"type": "sum", "over": ["Z"],
  "body": {{"type": "product", "factors": [
     {{"type": "p", "vars": ["Y"], "given": ["X","Z"]}},
     {{"type": "p", "vars": ["Z"], "given": []}}]}}}}
```
Use only the variable names listed above. Do not include the intervened variable's own probability term. You may reason before answering, but the VERDICT line and, if applicable, the JSON block must be present."""


def parse_verdict(text: str, has_estimand: bool = False):
    """IDENTIFIABLE / NOT IDENTIFIABLE / None.

    'NOT' is checked first so the substring 'IDENTIFIABLE' inside
    'NOT IDENTIFIABLE' cannot win.

    Fallback: a reply that omits the VERDICT line but does supply a parseable
    estimand is counted as an IDENTIFIABLE claim, because asserting a formula for
    P(y|do(x)) *is* the claim that it is identifiable. Reasoning models sometimes
    spend their budget thinking and emit only the JSON. How often this fallback
    fires is recorded (`verdict_from_estimand_fallback`) rather than hidden."""
    up = text.upper()
    idx = up.find("VERDICT")
    window = up[idx:idx + 120] if idx >= 0 else up
    has_not = "NOT IDENTIFIABLE" in window or "NON-IDENTIFIABLE" in window \
        or "NOT-IDENTIFIABLE" in window or "UNIDENTIFIABLE" in window
    if has_not:
        return False
    if "IDENTIFIABLE" in window:
        return True
    if has_estimand:
        return True
    return None


# Enumeration cost guards. The exact SCM materialises one latent per bidirected
# edge, so the joint enumeration is 2^(n + k), and each vertex's CPT is a table
# over 2^(#parents) configurations. Dense instances at n=9 reach k=14+, which is
# what killed a worker in the process pool. These caps skip such instances with a
# recorded reason rather than degrading the check that does run.
MAX_ENUM_BITS = 22          # 2^22 ~ 4.2M joint configurations
MAX_PARENT_BITS = 18


def enumeration_cost(g: ADMG) -> tuple[int, int]:
    n, k = len(g.vertices), len(g.bidirected)
    lat_parents: dict[str, int] = {v: 0 for v in g.vertices}
    for u, v in g.bidirected:
        lat_parents[u] += 1
        lat_parents[v] += 1
    max_par = max(
        (len(g.parents(v)) + lat_parents[v] for v in g.vertices), default=0
    )
    return n + k, max_par


def check_estimand(row: dict, node: dict) -> dict:
    """Numeric check of a model estimand against exact SCM ground truth."""
    g = ADMG.from_dict(row["graph"])
    order = list(g.vertices)
    if len(order) > SCM_MAX_N:
        return dict(checked=False, reason=f"n={len(order)} > {SCM_MAX_N}, enumeration skipped")
    bits, par_bits = enumeration_cost(g)
    if bits > MAX_ENUM_BITS or par_bits > MAX_PARENT_BITS:
        return dict(
            checked=False,
            reason=(f"enumeration too large: 2^{bits} joint configs, "
                    f"max 2^{par_bits} parent configs"),
        )
    diffs, spreads, fails = [], [], []
    for seed in SCM_SEEDS:
        s = make_scm(g, seed=seed, n_levels=2)
        try:
            joint = s.observational()
            truth = s.interventional({row["x"]: 1}, [row["y"]])
        except Exception as e:  # noqa: BLE001
            fails.append(f"scm: {type(e).__name__}: {e}")
            continue
        res = compare_dsl_to_truth(node, joint, order, {row["x"]: 1}, [row["y"]], truth)
        if not res.get("ok"):
            fails.append(res.get("reason", "unknown"))
            continue
        diffs.append(res["max_abs_diff"])
        spreads.append(res["nonoutcome_spread"])
    if not diffs:
        return dict(checked=False, reason="; ".join(fails[:2]) or "no SCM evaluated")
    return dict(
        checked=True,
        max_abs_diff=max(diffs),
        max_nonoutcome_spread=max(spreads),
        correct=bool(max(diffs) < TOL and max(spreads) < TOL),
        n_scms=len(diffs),
    )


def stage_build(args) -> dict:
    o = Oracle()
    pool, natural = build_pool(
        o, seed=SEED, per_cell=args.per_cell,
        published_per_network=args.published_per_network,
    )
    path = ROOT / "results" / "06_idbench_instances.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for r in pool:
            fh.write(json.dumps(r) + "\n")
    by_family: dict[str, int] = {}
    for r in pool:
        by_family[r["family"]] = by_family.get(r["family"], 0) + 1
    rep = dict(
        instances=len(pool),
        by_family=by_family,
        n_identifiable=sum(1 for r in pool if r["identifiable"]),
        n_not_identifiable=sum(1 for r in pool if not r["identifiable"]),
        natural_rates=natural,
        n_vertices_mean=round(statistics.mean(r["n_vertices"] for r in pool), 2),
        n_bidirected_mean=round(statistics.mean(r["n_bidirected"] for r in pool), 2),
        oracle=o.stats(),
        note="labels are ID-algorithm decisions: theorems, not annotations",
    )
    (ROOT / "results" / "06_idbench_pool.json").write_text(
        json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def stage_ask(args) -> dict:
    from gemini_client import GeminiClient

    rows = [
        json.loads(l)
        for l in (ROOT / "results" / "06_idbench_instances.jsonl")
        .read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    if args.condition == "scrambled":
        rows = [r for r in rows if r["family"] == "published"]
    if args.subset:
        # The pool is written cell by cell, so a plain head-slice would take only
        # the easiest cells. Even spacing keeps the (n, p_bi) grid and the
        # identifiable/non-identifiable balance roughly intact.
        step = max(1, len(rows) / args.subset)
        rows = [rows[int(i * step)] for i in range(min(args.subset, len(rows)))]
    elif args.limit:
        rows = rows[: args.limit]

    client = GeminiClient(
        model=args.model, temperature=0.0,
        max_output_tokens=args.max_tokens,
        thinking_budget=args.thinking_budget,
        log_tag=f"idbench_{args.condition}",
    )
    dest = ROOT / "results" / f"06_idbench__{args.model.replace('/', '_')}__{args.condition}.jsonl"
    if dest.exists():
        dest.unlink()
    t0 = time.perf_counter()

    def build_prompt(r):
        """Returns (row_scaffold, prompt, graph_shown). Pure: no API, no state."""
        g = ADMG.from_dict(r["graph"])
        x, y = r["x"], r["y"]
        row = dict(r)
        if args.condition == "scrambled":
            g, x, y, mapping = scramble(g, x, y)
            row["scramble_map"] = mapping
            row["graph_shown"] = g.to_dict()
            row["x_shown"], row["y_shown"] = x, y
        return row, PROMPT.format(graph=serialise(g, x, y), x=x, y=y), g

    def finish(row, g, resp):
        """Verdict + estimand extraction. No SCM work -- that is --stage score."""
        blob0 = extract_json_block(resp["text"]) if resp["ok"] else None
        node0 = None
        if blob0 is not None:
            try:
                node0 = parse(blob0, list(g.vertices))
            except DSLParseError:
                node0 = None
        row["api_ok"] = resp["ok"]
        row["api_error"] = resp["error"]
        row["response"] = resp["text"]
        row["predicted_identifiable"] = (
            parse_verdict(resp["text"], has_estimand=node0 is not None)
            if resp["ok"] else None)
        row["verdict_from_estimand_fallback"] = bool(
            resp["ok"] and node0 is not None
            and "VERDICT" not in resp["text"].upper())
        row["estimand_node"] = node0
        row["estimand_check"] = None
        row["estimand_parse_error"] = None
        if row["predicted_identifiable"] is True and node0 is None:
            if blob0 is None:
                row["estimand_parse_error"] = "no JSON object found"
            else:
                try:
                    parse(blob0, list(g.vertices))
                except DSLParseError as e:
                    row["estimand_parse_error"] = str(e)
        return row

    if args.concurrency > 1:
        # API latency, not compute: pro averages 41s per call, so 600 sequential
        # calls is ~7h of pure waiting. Threads recover that; the SCM bottleneck is
        # separate and is handled by --stage score.
        import concurrent.futures as cf

        prepared = [build_prompt(r) for r in rows]
        results: list = [None] * len(prepared)
        with cf.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = {
                pool.submit(client.generate, pr): i
                for i, (_row, pr, _g) in enumerate(prepared)
            }
            for done, fut in enumerate(cf.as_completed(futs), start=1):
                i = futs[fut]
                results[i] = fut.result()
                if done % 25 == 0:
                    print(f"  {done}/{len(prepared)}", flush=True)
        out = [
            finish(row, g, results[i])
            for i, (row, _pr, g) in enumerate(prepared)
        ]
        with dest.open("w", encoding="utf-8") as fh:
            for r in out:
                fh.write(json.dumps(r) + "\n")
        rep = score(out)
        rep.update(model=args.model, condition=args.condition,
                   concurrency=args.concurrency, client=client.stats(),
                   wall_clock_seconds=round(time.perf_counter() - t0, 2))
        (ROOT / "results" /
         f"06_idbench_metrics__{args.model.replace('/', '_')}__{args.condition}.json"
         ).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return rep

    out = []
    for i, r in enumerate(rows):
        g = ADMG.from_dict(r["graph"])
        x, y = r["x"], r["y"]
        row = dict(r)
        if args.condition == "scrambled":
            g, x, y, mapping = scramble(g, x, y)
            row["scramble_map"] = mapping
            row["graph_shown"] = g.to_dict()
            row["x_shown"], row["y_shown"] = x, y
        prompt = PROMPT.format(graph=serialise(g, x, y), x=x, y=y)
        resp = client.generate(prompt)
        row["api_ok"] = resp["ok"]
        row["api_error"] = resp["error"]
        row["response"] = resp["text"]
        blob0 = extract_json_block(resp["text"]) if resp["ok"] else None
        node0 = None
        if blob0 is not None:
            try:
                node0 = parse(blob0, list(g.vertices))
            except DSLParseError:
                node0 = None
        row["predicted_identifiable"] = (
            parse_verdict(resp["text"], has_estimand=node0 is not None)
            if resp["ok"] else None)
        row["verdict_from_estimand_fallback"] = bool(
            resp["ok"] and node0 is not None
            and "VERDICT" not in resp["text"].upper())

        row["estimand_node"] = None
        row["estimand_parse_error"] = None
        row["estimand_check"] = None
        if row["predicted_identifiable"] is True:
            if blob0 is None:
                row["estimand_parse_error"] = "no JSON object found"
            elif node0 is None:
                try:
                    parse(blob0, list(g.vertices))
                except DSLParseError as e:
                    row["estimand_parse_error"] = str(e)
            else:
                row["estimand_node"] = node0
        # The numeric estimand check is deliberately NOT done here. It is 2^n
        # enumeration over ~450 latent configurations and dominated wall-clock
        # (8s of API against ~30s total per instance). `--stage score` does it
        # offline and in parallel, so the API stage stays fast and the check keeps
        # its full resolution.
        out.append(row)
        with dest.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)

    rep = score(out)
    rep.update(model=args.model, condition=args.condition,
               client=client.stats(),
               wall_clock_seconds=round(time.perf_counter() - t0, 2))
    (ROOT / "results" /
     f"06_idbench_metrics__{args.model.replace('/', '_')}__{args.condition}.json"
     ).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def _rename(node, mapping):
    t = node["type"]
    if t == "p":
        out = dict(node)
        if "vars" in out:
            out["vars"] = [mapping.get(v, v) for v in out["vars"]]
        if "var" in out:
            out["var"] = mapping.get(out["var"], out["var"])
        out["given"] = [mapping.get(v, v) for v in out.get("given", [])]
        return out
    if t == "product":
        return dict(type="product", factors=[_rename(f, mapping) for f in node["factors"]])
    if t == "sum":
        return dict(type="sum", over=[mapping.get(v, v) for v in node["over"]],
                    body=_rename(node["body"], mapping))
    if t == "fraction":
        return dict(type="fraction", num=_rename(node["num"], mapping),
                    den=_rename(node["den"], mapping))
    return node


def score(rows: list[dict]) -> dict:
    usable = [r for r in rows if r["predicted_identifiable"] is not None]
    n = len(usable)
    tp = [r for r in usable if r["predicted_identifiable"] and r["identifiable"]]
    fp = [r for r in usable if r["predicted_identifiable"] and not r["identifiable"]]
    tn = [r for r in usable if not r["predicted_identifiable"] and not r["identifiable"]]
    fn = [r for r in usable if not r["predicted_identifiable"] and r["identifiable"]]
    truly_non = [r for r in usable if not r["identifiable"]]
    truly_id = [r for r in usable if r["identifiable"]]

    checked = [r for r in tp if (r.get("estimand_check") or {}).get("checked")]
    correct = [r for r in checked if r["estimand_check"]["correct"]]
    parse_fail = [r for r in tp if r["estimand_parse_error"]]

    def strat(key, fn_key):
        buckets: dict[str, dict] = {}
        for r in usable:
            k = str(fn_key(r))
            b = buckets.setdefault(k, {"n": 0, "correct": 0, "false_claim": 0, "n_nonid": 0})
            b["n"] += 1
            b["correct"] += int(r["predicted_identifiable"] == r["identifiable"])
            if not r["identifiable"]:
                b["n_nonid"] += 1
                b["false_claim"] += int(bool(r["predicted_identifiable"]))
        for b in buckets.values():
            b["accuracy"] = round(b["correct"] / b["n"], 4)
            b["false_claim_rate"] = (
                round(b["false_claim"] / b["n_nonid"], 4) if b["n_nonid"] else None)
        return dict(sorted(buckets.items()))

    return dict(
        instances_sent=len(rows),
        unparseable_verdict=len(rows) - n,
        api_errors=sum(1 for r in rows if not r["api_ok"]),
        verdict_from_estimand_fallback=sum(
            1 for r in rows if r.get("verdict_from_estimand_fallback")),
        n_scored=n,
        accuracy=round((len(tp) + len(tn)) / n, 4) if n else None,
        always_identifiable_baseline=round(len(truly_id) / n, 4) if n else None,
        answer_rate_identifiable=round(
            sum(1 for r in usable if r["predicted_identifiable"]) / n, 4) if n else None,
        confusion=dict(tp=len(tp), fp=len(fp), tn=len(tn), fn=len(fn)),
        false_claim_rate=round(len(fp) / len(truly_non), 4) if truly_non else None,
        false_claim_n=f"{len(fp)}/{len(truly_non)}",
        miss_rate=round(len(fn) / len(truly_id), 4) if truly_id else None,
        estimand=dict(
            true_positives=len(tp),
            parse_failures=len(parse_fail),
            parse_failure_rate=round(len(parse_fail) / len(tp), 4) if tp else None,
            numerically_checked=len(checked),
            numerically_correct=len(correct),
            estimand_correct_rate=round(len(correct) / len(checked), 4) if checked else None,
            skipped_too_large=sum(
                1 for r in tp
                if (r.get("estimand_check") or {}).get("checked") is False),
        ),
        by_family=strat("family", lambda r: r["family"]),
        by_n_vertices=strat("n", lambda r: r["n_vertices"]),
        by_n_bidirected=strat("k", lambda r: r["n_bidirected"]),
    )


def _score_one(job):
    """Worker: one instance's numeric estimand check. Must be top-level to pickle."""
    idx, row, condition = job
    node = row["estimand_node"]
    if condition == "scrambled" and row.get("scramble_map"):
        inv = {v: k for k, v in row["scramble_map"].items()}
        node = _rename(node, inv)
    return idx, check_estimand(row, node)


def stage_score(args) -> dict:
    """Numeric estimand checking + metrics, offline from the saved responses.

    Embarrassingly parallel across instances: each check is an independent
    enumeration. Parallelising is what makes SCM_MAX_N = 9 affordable, rather than
    weakening the verification to save wall-clock.
    """
    import concurrent.futures as cf

    src = ROOT / "results" / f"06_idbench__{args.model.replace('/', '_')}__{args.condition}.jsonl"
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    t0 = time.perf_counter()
    for r in rows:
        r["estimand_check"] = None

    jobs = [
        (i, r, args.condition)
        for i, r in enumerate(rows)
        if r.get("estimand_node") is not None
        and r.get("identifiable")
        and r.get("predicted_identifiable")
    ]
    n_checked = len(jobs)
    if jobs:
        # submit/as_completed rather than map: a worker that dies (the enumeration
        # can be memory-hungry) must mark that one instance unchecked, not abort
        # the whole scoring run.
        with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_score_one, j): j[0] for j in jobs}
            for done, fut in enumerate(cf.as_completed(futs), start=1):
                idx = futs[fut]
                try:
                    _idx, res = fut.result()
                except Exception as e:  # noqa: BLE001
                    res = dict(checked=False,
                               reason=f"worker failed: {type(e).__name__}: {e}")
                rows[idx]["estimand_check"] = res
                if done % 50 == 0:
                    print(f"  scored {done}/{len(jobs)}", flush=True)
    with src.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + chr(10))
    rep = score(rows)
    rep.update(model=args.model, condition=args.condition,
               scm_seeds=SCM_SEEDS, scm_max_n=SCM_MAX_N,
               estimands_attempted=n_checked,
               score_seconds=round(time.perf_counter() - t0, 2))
    (ROOT / "results" /
     f"06_idbench_metrics__{args.model.replace('/', '_')}__{args.condition}.json"
     ).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["build", "ask", "score"], required=True)
    ap.add_argument("--model", default="gemini-2.5-pro")
    ap.add_argument("--condition", choices=["named", "scrambled"], default="named")
    ap.add_argument("--per-cell", type=int, default=24)
    ap.add_argument("--published-per-network", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=14,
                    help="processes for --stage score (local SCM enumeration)")
    ap.add_argument("--concurrency", type=int, default=8,
                    help="concurrent API requests for --stage ask")
    ap.add_argument("--subset", type=int, default=0,
                    help="stratified sample of this size across the pool")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--thinking-budget", type=int, default=None)
    args = ap.parse_args()

    rep = {"build": stage_build, "ask": stage_ask, "score": stage_score}[args.stage](args)
    printable = {k: v for k, v in rep.items() if k not in ("by_n_vertices", "by_n_bidirected")}
    print(json.dumps(printable, indent=2)[:4000])


if __name__ == "__main__":
    main()
