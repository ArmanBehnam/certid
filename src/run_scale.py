"""The scale experiment: does a capability boundary appear as graphs get larger?

Every previous number is at mean 8.85 vertices. Identification is polynomial, so
certified labels stay free at any size, making scale the one untested axis on which
a boundary could still exist.

DENSITY. Holding p_bi constant would put 315 bidirected edges on an n=50 graph,
which is not "comparable density" in any useful sense -- everything would be
non-identifiable. Instead EDGES PER VERTEX are held constant, which is both the
meaningful notion here and how real graphs scale (bounded degree, not bounded
density):

    p_dir = 3.1 / (n - 1)      -> ~1.55 directed edges per vertex
    p_bi  = 2.0 / (n - 1)      -> ~1.0 bidirected edges per vertex

At n=9 that reproduces the existing pool (measured: 1.54 directed/vertex,
k/n = 1.016, p_bi 0.257). Both p_bi and k/n are reported per size so the choice
is visible rather than buried.

TASKS. Verdict and repair (one-shot and oracle) only.
  * asked-for-all is dropped: recall was the least informative cell per token.
  * the numeric estimand check is dropped: it needs 2^(n+k) enumeration, was
    already unverifiable on 42% of true positives at n~9, and would degrade to
    near-zero coverage here. Reporting it on a shrinking checkable subset would be
    worse than not reporting it.

TRUNCATION is a first-class column. `finish_reason == MAX_TOKENS` is recorded per
instance. An accuracy collapse that coincides with rising truncation is a context
limitation, not a capability boundary, and the table must let the reader tell.

Stages:
    python src/run_scale.py --stage build
    python src/run_scale.py --stage ask --model M --task verdict
    python src/run_scale.py --stage ask --model M --task repair --condition oracle
    python src/run_scale.py --stage report --model M --task verdict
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

from estimand_dsl import extract_json_block  # noqa: E402
from frontier import randomised_greedy  # noqa: E402
from generate import ancestor_pairs, random_admg  # noqa: E402
from graphs import ADMG  # noqa: E402
from oracle import Oracle  # noqa: E402
from run_idbench import PROMPT as VERDICT_PROMPT  # noqa: E402
from run_idbench import parse_verdict  # noqa: E402
from run_repair import ASK_ONE, ASK_ORACLE, parse_edges, serialise, verify_repair  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 20260818
SIZES = [10, 15, 20, 30, 40, 50]
PER_SIZE = 100
GREEDY_RESTARTS = 40      # frontier estimate only; validity/minimality are exact
FRONTIER_MAX_K = 25       # above this the greedy frontier estimate is skipped, not degraded
INSTANCES = ROOT / "results" / "08_scale_instances.jsonl"


def density_for(n: int) -> tuple[float, float]:
    """Edges per vertex held constant across sizes."""
    return 3.1 / (n - 1), 2.0 / (n - 1)


# ------------------------------------------------------------------- build


def _build_worker(job):
    n, count, seed = job
    rng = random.Random(seed)
    o = Oracle()
    p_dir, p_bi = density_for(n)
    want = count // 2
    got = {True: [], False: []}
    drawn = natural_id = natural_tot = 0
    while (len(got[True]) < want or len(got[False]) < want) and drawn < 20000:
        drawn += 1
        g = random_admg(rng, n, p_dir, p_bi)
        pairs = ancestor_pairs(g)
        if not pairs:
            continue
        # The graph is presented WHOLE -- no An(Y) restriction. Restricting was sound
        # (ID line 2) but it collapsed the sizes this experiment exists to test:
        # size_cell 30 came back at mean 11.0 vertices, so it measured n~11.
        # Y is also chosen among vertices with LARGE ancestor sets, so the relevant
        # subproblem grows with n rather than staying small inside a big graph.
        anc = {v: len(g.ancestors([v])) for v in g.vertices}
        best = sorted(anc.values(), reverse=True)
        cutoff = best[max(0, len(best) // 4 - 1)] if best else 0
        big = [(a, b) for a, b in pairs if anc[b] >= cutoff]
        if not big:
            continue
        x, y = big[rng.randrange(len(big))]
        if not g.bidirected:
            continue
        idf = o.is_identifiable(g, [x], [y])
        natural_tot += 1
        natural_id += int(idf)
        if len(got[idf]) >= want:
            continue
        got[idf].append(dict(
            size_cell=n, identifiable=idf, x=x, y=y, graph=g.to_dict(),
            n_vertices=len(g.vertices), n_bidirected=len(g.bidirected),
            n_directed=len(g.directed), p_dir=round(p_dir, 4), p_bi=round(p_bi, 4),
            n_relevant=anc[y],
            n_bidirected_relevant=len(
                g.induced_subgraph(g.ancestors([y])).bidirected),
        ))
    rows = got[True] + got[False]
    # Frontiers are NOT computed here. At n=50 with k~50, randomised greedy is
    # ~2000 ID calls per instance on a 50-vertex graph, which made the build run
    # for over half an hour. It is needed only for the repair task's
    # exact-frontier-match column, so it moved to the report stage, where it runs
    # in parallel and only over instances actually asked.
    return dict(n=n, rows=rows, drawn=drawn,
                natural_identifiable_rate=round(natural_id / natural_tot, 4)
                if natural_tot else None,
                natural_sample=natural_tot, oracle=o.stats())


def stage_build(args) -> dict:
    jobs = [(n, args.per_size, SEED + 13 * i) for i, n in enumerate(SIZES)]
    t0 = time.perf_counter()
    with mp.Pool(min(len(jobs), args.workers)) as p:
        parts = p.map(_build_worker, jobs)
    rows = [r for part in parts for r in part["rows"]]
    with INSTANCES.open("w", encoding="utf-8") as fh:
        for i, r in enumerate(rows):
            fh.write(json.dumps(dict(r, instance_index=i)) + "\n")
    return dict(
        instances=len(rows), sizes=SIZES,
        by_size={
            str(part["n"]): dict(
                n=len(part["rows"]),
                identifiable=sum(1 for r in part["rows"] if r["identifiable"]),
                natural_identifiable_rate=part["natural_identifiable_rate"],
                natural_sample=part["natural_sample"],
                mean_vertices=round(statistics.mean(
                    r["n_vertices"] for r in part["rows"]), 2),
                mean_bidirected=round(statistics.mean(
                    r["n_bidirected"] for r in part["rows"]), 2),
                mean_directed=round(statistics.mean(
                    r["n_directed"] for r in part["rows"]), 2),
                # An(Y) size: the part of the graph that actually bears on the query
                mean_relevant_vertices=round(statistics.mean(
                    r["n_relevant"] for r in part["rows"]), 2),
                mean_relevant_bidirected=round(statistics.mean(
                    r["n_bidirected_relevant"] for r in part["rows"]), 2),
                k_over_n=round(statistics.mean(
                    r["n_bidirected"] / r["n_vertices"] for r in part["rows"]), 3),
                p_bi=round(density_for(part["n"])[1], 4),
                drawn=part["drawn"],
            )
            for part in parts
        },
        wall_clock_seconds=round(time.perf_counter() - t0, 2),
        note=("density held at ~1.55 directed and ~1.0 bidirected edges per vertex; "
              "frontiers are randomised-greedy ESTIMATES at these sizes, so "
              "exact-frontier-match is estimate-dependent while validity and "
              "minimality remain exact oracle checks"),
    )


# --------------------------------------------------------------------- ask


def _verdict_one(client, inst):
    g = ADMG.from_dict(inst["graph"])
    prompt = VERDICT_PROMPT.format(
        graph=serialise(g, inst["x"], inst["y"]), x=inst["x"], y=inst["y"])
    resp = client.generate(prompt)
    blob = extract_json_block(resp["text"]) if resp["ok"] else None
    pred = (parse_verdict(resp["text"], has_estimand=isinstance(blob, dict))
            if resp["ok"] else None)
    return dict(api_ok=resp["ok"], api_error=resp["error"], response=resp["text"],
                finish_reason=resp.get("finish_reason"),
                truncated=resp.get("truncated"),
                predicted_identifiable=pred)


def _repair_one(client, inst, condition, budget, instance_timeout_s=900.0):
    import re

    g = ADMG.from_dict(inst["graph"])
    x, y = inst["x"], inst["y"]
    if condition == "one_shot":
        prompt = ASK_ONE.format(graph=serialise(g, x, y), x=x, y=y)
        resp = client.generate(prompt)
        blob = extract_json_block(resp["text"]) if resp["ok"] else None
        edges = parse_edges(blob.get("repair"), g) if isinstance(blob, dict) else None
        return dict(api_ok=resp["ok"], api_error=resp["error"],
                    response=resp["text"], finish_reason=resp.get("finish_reason"),
                    truncated=resp.get("truncated"),
                    parse_error=None if edges else "no valid 'repair' edge list",
                    proposal=[list(e) for e in edges] if edges else None,
                    n_oracle_calls_used=0)

    o = Oracle()
    transcript = ASK_ORACLE.format(graph=serialise(g, x, y), x=x, y=y, budget=budget)
    used, edges, perr = 0, None, None
    api_ok, api_error, last, trunc, fr = True, None, "", False, None
    # oracle-call cap, turn cap, and wall-clock cap -- all three independent
    deadline = time.perf_counter() + instance_timeout_s
    for _turn in range(budget + 2):
        if time.perf_counter() > deadline:
            perr = perr or f"instance wall-clock timeout after {instance_timeout_s}s"
            break
        resp = client.generate(transcript)
        last, fr = resp["text"], resp.get("finish_reason")
        trunc = trunc or bool(resp.get("truncated"))
        if not resp["ok"]:
            api_ok, api_error = False, resp["error"]
            break
        blob = extract_json_block(resp["text"])
        if isinstance(blob, dict) and "repair" in blob:
            edges = parse_edges(blob.get("repair"), g)
            if edges is None:
                perr = "no valid 'repair' edge list"
            break
        m = re.search(r"CALL:\s*(\{.*?\})\s*$", resp["text"].strip(), re.DOTALL)
        if m and used < budget:
            try:
                call = json.loads(m.group(1))
                dele = parse_edges(call.get("delete", []), g)
            except json.JSONDecodeError:
                dele = None
            if dele is None:
                transcript += (f"\n\n{resp['text']}\n\nRESULT: invalid call "
                               "(edges must be bidirected edges present in the graph)")
                continue
            used += 1
            v = o.is_identifiable(g.remove_bidirected(dele), [x], [y])
            transcript += (f"\n\n{resp['text']}\n\nRESULT: identifiable="
                           f"{str(v).lower()} ({budget - used} calls remaining)")
            continue
        if used >= budget:
            transcript += (f"\n\n{resp['text']}\n\nRESULT: budget exhausted. Give "
                           "your final answer as a fenced JSON repair block now.")
            continue
        perr = perr or "reply contained neither a CALL nor a repair block"
        break
    return dict(api_ok=api_ok, api_error=api_error, response=last,
                finish_reason=fr, truncated=trunc, parse_error=perr,
                proposal=[list(e) for e in edges] if edges else None,
                n_oracle_calls_used=used)


def stage_ask(args) -> dict:
    import concurrent.futures as cf

    from gemini_client import GeminiClient

    rows = [json.loads(l) for l in INSTANCES.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    if args.task == "repair":
        rows = [r for r in rows if not r["identifiable"]]
    if args.limit:
        step = max(1, len(rows) // args.limit)
        rows = rows[::step][:args.limit]

    tag = (f"scale_{args.task}"
           + (f"_{args.condition}" if args.task == "repair" else "")
           + f"_t{args.max_tokens}")
    client = GeminiClient(model=args.model, temperature=0.0,
                          max_output_tokens=args.max_tokens, log_tag=tag)

    def run(inst):
        if args.task == "verdict":
            return _verdict_one(client, inst)
        return _repair_one(client, inst, args.condition, args.budget,
                           args.instance_timeout)

    out: list = [None] * len(rows)
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = {pool.submit(run, r): i for i, r in enumerate(rows)}
        for done, fut in enumerate(cf.as_completed(futs), 1):
            i = futs[fut]
            try:
                out[i] = dict(rows[i], **fut.result())
            except Exception as e:  # noqa: BLE001
                out[i] = dict(rows[i], api_ok=False,
                              api_error=f"{type(e).__name__}: {e}",
                              response="", truncated=None, finish_reason=None,
                              predicted_identifiable=None, proposal=None,
                              parse_error="worker raised", n_oracle_calls_used=0)
            if done % 25 == 0:
                print(f"  {done}/{len(rows)}", flush=True)

    dest = ROOT / "results" / f"08_scale__{_slug(args)}.jsonl"
    with dest.open("w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    return dict(model=args.model, task=args.task, condition=args.condition,
                instances=len(out), client=client.stats(),
                wall_clock_seconds=round(time.perf_counter() - t0, 2),
                dest=dest.name)


def _slug(args) -> str:
    m = args.model.replace("/", "_")
    return (f"{m}__{args.task}"
            + (f"_{args.condition}" if args.task == "repair" else "")
            + f"__t{args.max_tokens}")


# ------------------------------------------------------------------ report


def _repair_score_worker(row):
    g = ADMG.from_dict(row["graph"])
    o = Oracle()
    prop = [tuple(e) for e in (row.get("proposal") or [])]
    chk = verify_repair(g, row["x"], row["y"], prop, o) if prop else None
    n_frontier = None
    if chk is not None:
        # Frontier estimate computed here, not at build time (see _build_worker).
        # Capped by k: at k=50 this is 40 restarts x 50 edges = ~2000 ID calls on a
        # 50-vertex graph. VALIDITY and MINIMALITY are exact oracle checks and are
        # never skipped; only `in_frontier` -- which is a greedy ESTIMATE at these
        # sizes regardless -- is left unmeasured, and its coverage is reported.
        if len(g.bidirected) <= FRONTIER_MAX_K:
            rr = random.Random(SEED + 977 * (row.get("instance_index") or 0))
            masks, _q = randomised_greedy(
                g, [row["x"]], [row["y"]], o, GREEDY_RESTARTS, rr)
            F = {
                tuple(sorted(tuple(g.bidirected[b])
                             for b in range(len(g.bidirected)) if m >> b & 1))
                for m in masks
            }
            n_frontier = len(F)
            chk["in_frontier"] = tuple(sorted(prop)) in F
        else:
            chk["in_frontier"] = None
    return dict(size_cell=row["size_cell"], n_vertices=row["n_vertices"],
                k=row["n_bidirected"], n_frontier=n_frontier,
                truncated=row.get("truncated"), api_ok=row.get("api_ok"),
                parse_error=row.get("parse_error"),
                n_oracle_calls_used=row.get("n_oracle_calls_used", 0),
                check=chk)


def stage_report(args) -> dict:
    src = ROOT / "results" / f"08_scale__{_slug(args)}.jsonl"
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines()
            if l.strip()]

    if args.task == "repair":
        with mp.Pool(args.workers) as p:
            scored = p.map(_repair_score_worker, rows)

        def summarise(rs):
            if not rs:
                return dict(n=0)
            answered = [r for r in rs if r["check"] is not None]
            valid = [r for r in answered if r["check"]["valid"]]
            return dict(
                n=len(rs),
                truncation_rate=round(
                    sum(1 for r in rs if r["truncated"]) / len(rs), 4),
                no_answer_rate=round((len(rs) - len(answered)) / len(rs), 4),
                validity_rate=round(len(valid) / len(answered), 4) if answered else None,
                minimality_given_validity=round(
                    sum(1 for r in valid if r["check"]["minimal"]) / len(valid), 4)
                if valid else None,
                exact_frontier_match_estimate=round(
                    sum(1 for r in answered if r["check"]["in_frontier"])
                    / max(1, sum(1 for r in answered
                                 if r["check"]["in_frontier"] is not None)), 4)
                if any(r["check"]["in_frontier"] is not None for r in answered)
                else None,
                frontier_match_coverage=round(
                    sum(1 for r in answered if r["check"]["in_frontier"] is not None)
                    / len(answered), 4) if answered else None,
                mean_oracle_calls=round(statistics.mean(
                    r["n_oracle_calls_used"] for r in rs), 2),
                mean_frontier_estimate=round(statistics.mean(
                    r["n_frontier"] for r in rs
                    if r["n_frontier"] is not None), 2)
                if any(r["n_frontier"] is not None for r in rs) else None,
                mean_k=round(statistics.mean(r["k"] for r in rs), 1),
            )
    else:
        scored = rows

        def summarise(rs):
            if not rs:
                return dict(n=0)
            usable = [r for r in rs if r.get("predicted_identifiable") is not None]
            truly = [r for r in usable if r["identifiable"]]
            correct = [r for r in usable
                       if r["predicted_identifiable"] == r["identifiable"]]
            nonid = [r for r in usable if not r["identifiable"]]
            fc = [r for r in nonid if r["predicted_identifiable"]]
            return dict(
                n=len(rs),
                truncation_rate=round(
                    sum(1 for r in rs if r.get("truncated")) / len(rs), 4),
                unparseable_rate=round((len(rs) - len(usable)) / len(rs), 4),
                n_scored=len(usable),
                accuracy=round(len(correct) / len(usable), 4) if usable else None,
                always_identifiable_baseline=round(
                    len(truly) / len(usable), 4) if usable else None,
                answer_rate_identifiable=round(sum(
                    1 for r in usable if r["predicted_identifiable"]) / len(usable), 4)
                if usable else None,
                false_claim_rate=round(len(fc) / len(nonid), 4) if nonid else None,
                mean_k=round(statistics.mean(r["n_bidirected"] for r in rs), 1),
            )

    rep = dict(
        model=args.model, task=args.task, condition=args.condition,
        max_tokens=args.max_tokens,
        overall=summarise(scored),
        by_size={str(s): summarise([r for r in scored if r["size_cell"] == s])
                 for s in SIZES},
    )
    dest = ROOT / "results" / f"08_scale_metrics__{_slug(args)}.json"
    dest.write_text(json.dumps(dict(rep, per_instance=scored), indent=2),
                    encoding="utf-8")
    print(json.dumps(rep, indent=2)[:5000])
    return dict(wrote=dest.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["build", "ask", "report"], required=True)
    ap.add_argument("--model", default="gemini-3.7-flash")
    ap.add_argument("--task", choices=["verdict", "repair"], default="verdict")
    ap.add_argument("--condition", choices=["one_shot", "oracle"], default="one_shot")
    ap.add_argument("--per-size", type=int, default=PER_SIZE)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget", type=int, default=15,
                    help="max oracle tool calls per instance")
    ap.add_argument("--instance-timeout", type=float, default=900.0,
                    help="per-instance wall-clock cap for the oracle loop")
    ap.add_argument("--max-tokens", type=int, default=32768)
    args = ap.parse_args()
    rep = {"build": stage_build, "ask": stage_ask, "report": stage_report}[args.stage](args)
    print(json.dumps(rep, indent=2)[:3000])


if __name__ == "__main__":
    main()
