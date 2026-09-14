"""The frontier-repair benchmark: can a model PRODUCE a certified repair?

The identifiability benchmark asked for a binary verdict, which both models get at
~98%. That is not the paper's claim. The claim is that when a query is not
identifiable, identification returns a SET of certified minimal repairs, and that
producing one requires combinatorial search against an identifiability oracle.

Task. Given the graph, the query, and the fact that P(y|do(x)) is NOT identifiable,
name a minimal set A of bidirected edges whose removal makes it identifiable.

Conditions
  one_shot -- a single reply.
  all      -- name EVERY minimal such set, to measure frontier recall.
  oracle   -- the model may call is_identifiable(G - A, X, Y) up to a budget before
              answering. This is the fair condition: same primitive our system has.
              It separates "cannot search" from "cannot check".

Verification is exact and needs no annotation:
  valid     -- Q identifiable in G - A                       (1 oracle call)
  minimal   -- no proper subset of A restores identifiability (|A| calls, Lemma 4)
  in F      -- A is an element of the frontier
  recall    -- |proposed ∩ F| / |F|, for condition `all`

TRIVIAL BASELINE, reported next to every validity number: proposing ALL bidirected
edges is always valid (Lemma 3) and almost never minimal. Validity alone is
therefore not evidence of anything.

Our system is 1.0 on validity and minimality by construction.

Stages:
    python src/run_repair.py --stage frontiers
    python src/run_repair.py --stage ask --model M --condition one_shot
    python src/run_repair.py --stage report
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from frontier import MAX_EXHAUSTIVE_K, frontier_pruned, randomised_greedy  # noqa: E402
from graphs import ADMG  # noqa: E402
from oracle import Oracle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 20260815
GREEDY_RESTARTS = 80
ORACLE_BUDGET = 30

INSTANCES = ROOT / "results" / "07_repair_instances.jsonl"


def serialise(g: ADMG, x: str, y: str) -> str:
    return (
        f"Variables: {', '.join(g.vertices)}\n"
        f"Directed edges: {', '.join(f'{u} -> {v}' for u, v in g.directed) or '(none)'}\n"
        f"Bidirected edges: "
        f"{', '.join(f'{u} <-> {v}' for u, v in g.bidirected) or '(none)'}\n"
        f"Query: P({y} | do({x}))"
    )


BASE = """You are given a causal graph (an acyclic directed mixed graph) and a causal query.

{graph}

A bidirected edge A <-> B means an unobserved common cause of A and B. Latent variables are not measured, so they cannot be conditioned on or adjusted for.

It is a fact that P({y} | do({x})) is NOT identifiable from observational data in this graph.

Suppose we were willing to ASSUME that some of the unobserved confounders are actually absent, i.e. to delete some bidirected edges. Deleting all of them always makes the query identifiable, but that is a very strong assumption.
"""

ASK_ONE = BASE + """
Your task: name a MINIMAL set of bidirected edges such that deleting exactly those edges makes P({y} | do({x})) identifiable. Minimal means that if you removed any single edge from your set, the query would no longer be identifiable.

You may reason first. End your reply with a JSON object in a fenced code block:
```json
{{"repair": [["A","B"], ["C","D"]]}}
```
listing the bidirected edges you would delete. Use only bidirected edges present in the graph above."""

ASK_ALL = BASE + """
Your task: name EVERY minimal set of bidirected edges such that deleting exactly that set makes P({y} | do({x})) identifiable. Minimal means that removing any single edge from the set would break identifiability again. There may be one such set or many.

You may reason first. End your reply with a JSON object in a fenced code block:
```json
{{"repairs": [[["A","B"]], [["C","D"],["E","F"]]]}}
```
a list of sets, each set a list of bidirected edges. Use only bidirected edges present in the graph above."""

ASK_ORACLE = BASE + """
You have access to an identifiability oracle. To use it, end your reply with EXACTLY one line of the form:
CALL: {{"delete": [["A","B"], ["C","D"]]}}
and I will reply with whether P({y} | do({x})) is identifiable after deleting those bidirected edges. You may do this up to {budget} times.

When you are ready to answer, instead end your reply with a fenced JSON block:
```json
{{"repair": [["A","B"]]}}
```
naming a MINIMAL set of bidirected edges whose deletion makes the query identifiable. Minimal means removing any single edge from your set would break identifiability.

Use the oracle to check your candidate before answering. Make one CALL per reply."""


# --------------------------------------------------------------- frontier stage


def _frontier_worker(job):
    idx, inst = job
    g = ADMG.from_dict(inst["graph"])
    x, y = [inst["x"]], [inst["y"]]
    o = Oracle()
    k = len(g.bidirected)
    if k <= MAX_EXHAUSTIVE_K:
        res = frontier_pruned(g, x, y, o)
        masks, method = set(res.frontier), "exhaustive_pruned"
    else:
        rng = random.Random(SEED + idx)
        masks, _q = randomised_greedy(g, x, y, o, GREEDY_RESTARTS, rng)
        method = "randomised_greedy_80"
    elements = [
        sorted(tuple(g.bidirected[b]) for b in range(k) if m >> b & 1)
        for m in sorted(masks)
    ]
    return idx, dict(
        inst,
        frontier=[[list(e) for e in el] for el in elements],
        frontier_sizes=sorted(len(el) for el in elements),
        n_frontier=len(elements),
        frontier_method=method,
        frontier_exact=method == "exhaustive_pruned",
        oracle_calls=o.stats()["queries"],
    )


def stage_frontiers(args) -> dict:
    pool = [
        json.loads(l)
        for l in (ROOT / "results" / "06_idbench_instances.jsonl")
        .read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    nonid = [r for r in pool if not r["identifiable"]]
    jobs = list(enumerate(nonid))
    t0 = time.perf_counter()
    out: list = [None] * len(jobs)
    with mp.Pool(args.workers) as p:
        for done, (idx, row) in enumerate(p.imap_unordered(_frontier_worker, jobs), 1):
            out[idx] = row
            if done % 25 == 0:
                print(f"  frontiers {done}/{len(jobs)}", flush=True)
    with INSTANCES.open("w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    exact = [r for r in out if r["frontier_exact"]]
    return dict(
        instances=len(out),
        exact_frontiers=len(exact),
        greedy_frontiers=len(out) - len(exact),
        n_frontier_mean=round(statistics.mean(r["n_frontier"] for r in out), 3),
        n_frontier_median=statistics.median(r["n_frontier"] for r in out),
        frontier_element_size_mean=round(
            statistics.mean(s for r in out for s in r["frontier_sizes"]), 3),
        k_mean=round(statistics.mean(len(r["graph"]["bidirected"]) for r in out), 2),
        by_family={
            f: sum(1 for r in out if r["family"] == f)
            for f in sorted({r["family"] for r in out})
        },
        total_oracle_calls=sum(r["oracle_calls"] for r in out),
        wall_clock_seconds=round(time.perf_counter() - t0, 2),
        note=("frontier is EXACT for k <= 15; above that it is a randomised-greedy "
              "estimate with measured recall 0.9992 (k<=15) / 0.9946 (k=16-18). "
              "Validity and minimality never depend on the frontier."),
    )


# ------------------------------------------------------------- edge parsing


def parse_edges(obj, g: ADMG):
    """A list of bidirected edges present in g, canonicalised. None if malformed."""
    if not isinstance(obj, list):
        return None
    have = set(g.bidirected)
    out = set()
    for e in obj:
        if not isinstance(e, (list, tuple)) or len(e) != 2:
            return None
        u, v = str(e[0]), str(e[1])
        c = (u, v) if u < v else (v, u)
        if c not in have:
            return None      # hallucinated an edge that is not in the graph
        out.add(c)
    return sorted(out)


def verify_repair(g: ADMG, x: str, y: str, edges, oracle: Oracle) -> dict:
    """Exact verification. `valid` is one call; `minimal` is |A| more (Lemma 4)."""
    if not edges:
        return dict(valid=False, minimal=False, reason="empty set")
    valid = oracle.is_identifiable(g.remove_bidirected(edges), [x], [y])
    if not valid:
        return dict(valid=False, minimal=False, size=len(edges))
    minimal = True
    for e in edges:
        sub = [f for f in edges if f != e]
        if not sub:
            continue
        if oracle.is_identifiable(g.remove_bidirected(sub), [x], [y]):
            minimal = False
            break
    return dict(valid=True, minimal=minimal, size=len(edges))


# ---------------------------------------------------------------- ask stage


def _one_shot(client, inst, condition):
    """One API round. Returns (row_fields, proposed_lists)."""
    from estimand_dsl import extract_json_block

    g = ADMG.from_dict(inst["graph"])
    x, y = inst["x"], inst["y"]
    tmpl = ASK_ALL if condition == "all" else ASK_ONE
    prompt = tmpl.format(graph=serialise(g, x, y), x=x, y=y)
    resp = client.generate(prompt)
    blob = extract_json_block(resp["text"]) if resp["ok"] else None
    proposals, perr = [], None
    if blob is None:
        perr = "no JSON object found"
    elif condition == "all":
        raw = blob.get("repairs") if isinstance(blob, dict) else None
        if not isinstance(raw, list):
            perr = "no 'repairs' list"
        else:
            for s in raw:
                e = parse_edges(s, g)
                if e is None:
                    perr = perr or "a repair set was malformed or used absent edges"
                else:
                    proposals.append(e)
    else:
        raw = blob.get("repair") if isinstance(blob, dict) else None
        e = parse_edges(raw, g) if raw is not None else None
        if e is None:
            perr = "no valid 'repair' edge list"
        else:
            proposals.append(e)
    return dict(api_ok=resp["ok"], api_error=resp["error"], response=resp["text"],
                prompt_sha=resp["prompt_sha"], parse_error=perr,
                n_oracle_calls_used=0), proposals


def _with_oracle(client, inst, budget, instance_timeout_s=900.0):
    """Multi-turn: the model may CALL the oracle before answering.

    A plain text protocol rather than SDK function-calling: it is deterministic,
    fully logged in the transcript, and gives the model exactly the primitive our
    system has. Oracle answers come from the real two-implementation oracle.
    """
    import re

    from estimand_dsl import extract_json_block

    g = ADMG.from_dict(inst["graph"])
    x, y = inst["x"], inst["y"]
    o = Oracle()
    transcript = ASK_ORACLE.format(
        graph=serialise(g, x, y), x=x, y=y, budget=budget)
    used, turns = 0, []
    proposals, perr = [], None
    api_ok, api_error, last = True, None, ""

    # Two independent bounds, because a tool loop against a paid API must not be
    # able to run away: `budget` caps oracle calls, `range(budget + 2)` caps turns,
    # and this deadline caps wall-clock even if every turn returns promptly.
    deadline = time.perf_counter() + instance_timeout_s
    for _turn in range(budget + 2):
        if time.perf_counter() > deadline:
            perr = perr or f"instance wall-clock timeout after {instance_timeout_s}s"
            break
        resp = client.generate(transcript)
        last = resp["text"]
        if not resp["ok"]:
            api_ok, api_error = False, resp["error"]
            break
        turns.append(resp["text"])
        m = re.search(r"CALL:\s*(\{.*?\})\s*$", resp["text"].strip(), re.DOTALL)
        blob = extract_json_block(resp["text"])
        # a fenced repair block ends the episode
        if isinstance(blob, dict) and "repair" in blob:
            e = parse_edges(blob.get("repair"), g)
            if e is None:
                perr = "no valid 'repair' edge list"
            else:
                proposals.append(e)
            break
        if m and used < budget:
            try:
                call = json.loads(m.group(1))
                edges = parse_edges(call.get("delete", []), g)
            except json.JSONDecodeError:
                edges = None
            if edges is None:
                transcript += (f"\n\n{resp['text']}\n\nRESULT: invalid call "
                               "(edges must be bidirected edges present in the graph)")
                continue
            used += 1
            verdict = o.is_identifiable(g.remove_bidirected(edges), [x], [y])
            transcript += (f"\n\n{resp['text']}\n\nRESULT: identifiable="
                           f"{str(verdict).lower()} "
                           f"({budget - used} oracle calls remaining)")
            continue
        if used >= budget:
            transcript += (f"\n\n{resp['text']}\n\nRESULT: oracle budget exhausted. "
                           "Give your final answer as a fenced JSON repair block now.")
            continue
        perr = perr or "reply contained neither a CALL nor a repair block"
        break

    return dict(api_ok=api_ok, api_error=api_error, response=last,
                transcript_turns=len(turns), parse_error=perr,
                n_oracle_calls_used=used,
                oracle_stats=o.stats()), proposals


def stage_ask(args) -> dict:
    from gemini_client import GeminiClient

    rows = [json.loads(l) for l in INSTANCES.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    if args.limit:
        step = max(1, len(rows) // args.limit)
        rows = rows[::step][:args.limit]
    # The response depends on max_output_tokens -- for thinking models the budget
    # is shared with the reasoning trace, and at 8192 pro was truncated before it
    # emitted the JSON block on 56% of instances. So the cache must be keyed by the
    # token budget too, or a rerun would silently serve the truncated replies back.
    client = GeminiClient(model=args.model, temperature=0.0,
                          max_output_tokens=args.max_tokens,
                          log_tag=f"repair_{args.condition}_t{args.max_tokens}")
    dest = (ROOT / "results" /
            f"07_repair__{args.model.replace('/', '_')}__{args.condition}.jsonl")
    t0 = time.perf_counter()

    def run(inst):
        if args.condition == "oracle":
            return _with_oracle(client, inst, args.budget,
                                args.instance_timeout)
        return _one_shot(client, inst, args.condition)

    out: list = [None] * len(rows)
    if args.concurrency > 1:
        import concurrent.futures as cf
        with cf.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = {pool.submit(run, r): i for i, r in enumerate(rows)}
            for done, fut in enumerate(cf.as_completed(futs), 1):
                i = futs[fut]
                try:
                    fields, props = fut.result()
                except Exception as e:  # noqa: BLE001
                    fields = dict(api_ok=False, api_error=f"{type(e).__name__}: {e}",
                                  response="", parse_error="worker raised",
                                  n_oracle_calls_used=0)
                    props = []
                out[i] = dict(rows[i], **fields,
                              proposals=[[list(e) for e in p] for p in props])
                if done % 25 == 0:
                    print(f"  {done}/{len(rows)}", flush=True)
    else:
        for i, r in enumerate(rows):
            fields, props = run(r)
            out[i] = dict(r, **fields,
                          proposals=[[list(e) for e in p] for p in props])
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(rows)}", flush=True)

    with dest.open("w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    return dict(model=args.model, condition=args.condition, instances=len(out),
                client=client.stats(),
                wall_clock_seconds=round(time.perf_counter() - t0, 2),
                dest=dest.name)


# -------------------------------------------------------------- report stage


def _score_worker(job):
    row, condition = job
    g = ADMG.from_dict(row["graph"])
    x, y = row["x"], row["y"]
    o = Oracle()
    F = {tuple(tuple(e) for e in el) for el in row["frontier"]}
    props = [[tuple(e) for e in p] for p in row["proposals"]]
    checks = [verify_repair(g, x, y, p, o) for p in props]
    for c, p in zip(checks, props):
        c["in_frontier"] = tuple(p) in F
    # trivial baseline on this instance: delete every bidirected edge
    allbi = [tuple(e) for e in g.bidirected]
    triv = verify_repair(g, x, y, allbi, o)
    recall = None
    if condition == "all" and F:
        recall = len({tuple(p) for p in props} & F) / len(F)
    return dict(
        instance_index=row.get("instance_index"),
        family=row["family"], n_vertices=row["n_vertices"],
        k=len(g.bidirected), n_frontier=row["n_frontier"],
        frontier_exact=row["frontier_exact"],
        frontier_size_min=min(row["frontier_sizes"]) if row["frontier_sizes"] else None,
        api_ok=row.get("api_ok"), parse_error=row.get("parse_error"),
        n_oracle_calls_used=row.get("n_oracle_calls_used", 0),
        n_proposals=len(props), checks=checks, recall=recall,
        trivial_baseline=triv,
    )


def _rate(rows, pred, denom=None):
    d = denom if denom is not None else rows
    return round(sum(1 for r in d if pred(r)) / len(d), 4) if d else None


def stage_report(args) -> dict:
    src = (ROOT / "results" /
           f"07_repair__{args.model.replace('/', '_')}__{args.condition}.jsonl")
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    jobs = [(r, args.condition) for r in rows]
    scored: list = []
    with mp.Pool(args.workers) as p:
        for done, res in enumerate(p.imap(_score_worker, jobs), 1):
            scored.append(res)
            if done % 50 == 0:
                print(f"  scored {done}/{len(jobs)}", flush=True)

    def summarise(rs: list) -> dict:
        if not rs:
            return dict(n=0)
        answered = [r for r in rs if r["n_proposals"] > 0]
        first = [r["checks"][0] for r in answered]
        valid = [c for c in first if c["valid"]]
        triv_minimal = [r for r in rs if r["trivial_baseline"]["minimal"]]
        out = dict(
            n=len(rs),
            no_answer=len(rs) - len(answered),
            parse_error_rate=_rate(rs, lambda r: bool(r["parse_error"])),
            validity_rate=round(len(valid) / len(answered), 4) if answered else None,
            minimality_given_validity=round(
                sum(1 for c in valid if c["minimal"]) / len(valid), 4) if valid else None,
            exact_frontier_match=round(
                sum(1 for c in first if c["in_frontier"]) / len(answered), 4)
            if answered else None,
            mean_proposed_size=round(
                statistics.mean(c["size"] for c in first if "size" in c), 3)
            if first else None,
            mean_min_frontier_size=round(
                statistics.mean(r["frontier_size_min"] for r in rs
                                if r["frontier_size_min"] is not None), 3),
            mean_n_frontier=round(statistics.mean(r["n_frontier"] for r in rs), 3),
            # the trivial baseline, next to every validity number
            trivial_validity_rate=1.0,
            trivial_minimality_rate=round(len(triv_minimal) / len(rs), 4),
        )
        if args.condition == "all":
            rec = [r["recall"] for r in rs if r["recall"] is not None]
            out["frontier_recall_mean"] = round(statistics.mean(rec), 4) if rec else None
            out["mean_n_proposals"] = round(
                statistics.mean(r["n_proposals"] for r in rs), 3)
            out["all_proposals_valid_rate"] = _rate(
                rs, lambda r: r["n_proposals"] > 0
                and all(c["valid"] for c in r["checks"]))
            out["all_proposals_minimal_rate"] = _rate(
                rs, lambda r: r["n_proposals"] > 0
                and all(c["valid"] and c["minimal"] for c in r["checks"]))
        if args.condition == "oracle":
            out["mean_oracle_calls_used"] = round(
                statistics.mean(r["n_oracle_calls_used"] for r in rs), 2)
            out["never_called_oracle_rate"] = _rate(
                rs, lambda r: r["n_oracle_calls_used"] == 0)
        return out

    rep = dict(
        model=args.model, condition=args.condition,
        overall=summarise(scored),
        by_family={f: summarise([r for r in scored if r["family"] == f])
                   for f in sorted({r["family"] for r in scored})},
        by_frontier_exactness={
            "exact": summarise([r for r in scored if r["frontier_exact"]]),
            "greedy_estimate": summarise(
                [r for r in scored if not r["frontier_exact"]]),
        },
        per_instance=scored,
    )
    dest = (ROOT / "results" /
            f"07_repair_metrics__{args.model.replace('/', '_')}__{args.condition}.json")
    dest.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    printable = {k: v for k, v in rep.items() if k != "per_instance"}
    print(json.dumps(printable, indent=2)[:4000])
    return dict(wrote=dest.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["frontiers", "ask", "report"], required=True)
    ap.add_argument("--model", default="gemini-3.7-flash")
    ap.add_argument("--condition", choices=["one_shot", "all", "oracle"],
                    default="one_shot")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget", type=int, default=ORACLE_BUDGET,
                    help="max oracle tool calls per instance")
    ap.add_argument("--instance-timeout", type=float, default=900.0,
                    help="per-instance wall-clock cap for the oracle loop")
    ap.add_argument("--max-tokens", type=int, default=4096)
    args = ap.parse_args()
    rep = {"frontiers": stage_frontiers, "ask": stage_ask,
           "report": stage_report}[args.stage](args)
    print(json.dumps(rep, indent=2)[:2500])


if __name__ == "__main__":
    main()
