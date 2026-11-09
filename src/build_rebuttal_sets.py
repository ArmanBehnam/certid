"""Instance sets for the rebuttal runs. No API calls.

scale_fresh  run_scale's generator and cells with a new seed; the original seed is
             rebuilt in memory and compared with results/08_scale_instances.jsonl
             to confirm the generator is unchanged.
hard         n in {30, 50} at the scale-grid densities, multi-variable queries
             (|X|, |Y|) in {1, 2}^2 with |An(Y)| in [20, 40], balanced by rejection.
nl           240 main-pool instances whose graph is given as a study description.

Every label is the two-oracle verdict; a disagreement raises and stops the build.

Run:
    python src/build_rebuttal_sets.py --set scale_fresh
    python src/build_rebuttal_sets.py --set hard
    python src/build_rebuttal_sets.py --set nl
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

from generate import random_admg  # noqa: E402
from graphs import ADMG  # noqa: E402
from oracle import Oracle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "rebuttal"
SCALE_FRESH_SEED = 20261108
HARD_SEED = 20261109
NL_SEED = 20261110
HARD_SIZES = [30, 50]
HARD_CELLS = [(1, 1), (1, 2), (2, 1), (2, 2)]
HARD_PER_LABEL = 25
HARD_ANC = (20, 40)
MAX_DRAWS = 200000

DIRECTED = (
    "{A} directly affects {B}.",
    "{B} is directly influenced by {A}.",
    "Changes in {A} directly cause changes in {B}.",
)
BIDIRECTED = (
    "{A} and {B} share an unmeasured common cause.",
    "Some unrecorded factor influences both {A} and {B}.",
    "{A} and {B} are confounded by a factor that was not measured.",
)
CLOSING = ("There are no other direct effects and no other unmeasured common causes "
           "among these variables.")


def jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def vkey(v: str) -> tuple:
    return (0, int(v[1:]), v) if v[:1] == "V" and v[1:].isdigit() else (1, 0, v)


def study_description(row: dict) -> str:
    """The graph as prose; phrasing and order seeded by the instance id."""
    g = ADMG.from_dict(row["graph"])
    rng = random.Random(str(row["instance_id"]))
    sents = [rng.choice(DIRECTED).format(A=u, B=v) for u, v in g.directed]
    sents += [rng.choice(BIDIRECTED).format(A=u, B=v) for u, v in g.bidirected]
    rng.shuffle(sents)
    head = f"Study description: The study records the following variables: {', '.join(g.vertices)}."
    return " ".join([head] + sents + [CLOSING])


# ------------------------------------------------------------------ scale_fresh


def build_scale_fresh(workers: int) -> dict:
    from run_scale import SEED, SIZES, _build_worker

    fresh = [(n, 100, SCALE_FRESH_SEED + 13 * i) for i, n in enumerate(SIZES)]
    orig = [(n, 100, SEED + 13 * i) for i, n in enumerate(SIZES)]
    with mp.Pool(min(workers, len(fresh) + len(orig))) as p:
        parts = p.map(_build_worker, fresh + orig)
    fresh_parts, orig_parts = parts[:len(SIZES)], parts[len(SIZES):]

    shipped = [{k: v for k, v in r.items() if k != "instance_index"}
               for r in jsonl(ROOT / "results" / "08_scale_instances.jsonl")]
    rebuilt = [r for part in orig_parts for r in part["rows"]]
    reproduces = rebuilt == shipped

    rows = [r for part in fresh_parts for r in part["rows"]]
    rows = [dict(r, instance_index=i, instance_id=f"sf-{i:04d}") for i, r in enumerate(rows)]
    write_jsonl(OUT / "scale_fresh_instances.jsonl", rows)
    return dict(
        set="scale_fresh", instances=len(rows),
        seeds={str(n): s for n, _, s in fresh},
        original_seed_rebuild_matches_08=reproduces,
        by_size={str(part["n"]): dict(
            n=len(part["rows"]),
            identifiable=sum(r["identifiable"] for r in part["rows"]),
            natural_identifiable_rate=part["natural_identifiable_rate"],
            natural_sample=part["natural_sample"], drawn=part["drawn"],
            n_relevant_range=[min(r["n_relevant"] for r in part["rows"]),
                              max(r["n_relevant"] for r in part["rows"])],
            mean_relevant_bidirected=round(statistics.mean(
                r["n_bidirected_relevant"] for r in part["rows"]), 2),
            oracle=part["oracle"],
        ) for part in fresh_parts},
    )


# ------------------------------------------------------------------------ hard


def _hard_worker(job):
    n, nx, ny, seed = job
    rng = random.Random(seed)
    o = Oracle()
    p_dir, p_bi = 3.1 / (n - 1), 2.0 / (n - 1)
    got = {True: [], False: []}
    drawn = natural_id = natural_tot = 0
    while min(len(got[True]), len(got[False])) < HARD_PER_LABEL and drawn < MAX_DRAWS:
        drawn += 1
        g = random_admg(rng, n, p_dir, p_bi)
        if not g.bidirected:
            continue
        anc = {v: len(g.ancestors([v])) for v in g.vertices}
        best = sorted(anc.values(), reverse=True)
        cutoff = best[max(0, len(best) // 4 - 1)]
        top = [v for v in g.vertices if anc[v] >= cutoff]
        if len(top) < ny:
            continue
        ys = sorted(rng.sample(top, ny), key=vkey)
        a = set(g.ancestors(ys))
        if not HARD_ANC[0] <= len(a) <= HARD_ANC[1]:
            continue
        pool = sorted(a - set(ys), key=vkey)
        if len(pool) < nx:
            continue
        xs = sorted(rng.sample(pool, nx), key=vkey)
        idf = o.is_identifiable(g, xs, ys)
        natural_tot += 1
        natural_id += int(idf)
        if len(got[idf]) >= HARD_PER_LABEL:
            continue
        got[idf].append(dict(
            n_cell=n, cell=f"{nx}x{ny}", identifiable=idf, x=xs, y=ys, graph=g.to_dict(),
            n_vertices=n, n_directed=len(g.directed), n_bidirected=len(g.bidirected),
            p_dir=round(p_dir, 4), p_bi=round(p_bi, 4), n_relevant=len(a),
            n_bidirected_relevant=len(g.induced_subgraph(a).bidirected),
        ))
    return dict(n=n, cell=f"{nx}x{ny}", seed=seed, rows=got[True] + got[False],
                drawn=drawn, complete=min(len(got[True]), len(got[False])) >= HARD_PER_LABEL,
                natural_identifiable_rate=round(natural_id / natural_tot, 4) if natural_tot else None,
                natural_sample=natural_tot, oracle=o.stats())


def build_hard(workers: int) -> dict:
    jobs, i = [], 0
    for n in HARD_SIZES:
        for nx, ny in HARD_CELLS:
            jobs.append((n, nx, ny, HARD_SEED + 13 * i))
            i += 1
    with mp.Pool(min(workers, len(jobs))) as p:
        parts = p.map(_hard_worker, jobs)
    rows = [r for part in parts for r in part["rows"]]
    rows = [dict(r, instance_id=f"hard-{i:04d}") for i, r in enumerate(rows)]
    write_jsonl(OUT / "hard_instances.jsonl", rows)
    return dict(
        set="hard", instances=len(rows),
        by_cell={f"n{part['n']}_{part['cell']}": dict(
            seed=part["seed"], n=len(part["rows"]), complete=part["complete"],
            identifiable=sum(r["identifiable"] for r in part["rows"]),
            natural_identifiable_rate=part["natural_identifiable_rate"],
            natural_sample=part["natural_sample"], drawn=part["drawn"],
            n_relevant_range=[min(r["n_relevant"] for r in part["rows"]),
                              max(r["n_relevant"] for r in part["rows"])] if part["rows"] else None,
            bidirected_relevant_range=[min(r["n_bidirected_relevant"] for r in part["rows"]),
                                       max(r["n_bidirected_relevant"] for r in part["rows"])]
            if part["rows"] else None,
            oracle=part["oracle"],
        ) for part in parts},
    )


# -------------------------------------------------------------------------- nl


def build_nl() -> dict:
    rows = jsonl(ROOT / "results" / "06_idbench_instances.jsonl")
    o = Oracle()
    rng = random.Random(NL_SEED)
    pick = [r for r in rows if r["family"] == "published"]
    for label in (True, False):
        cands = sorted((r for r in rows if r["family"] == "random" and r["identifiable"] is label),
                       key=lambda r: r["instance_id"])
        pick += rng.sample(cands, 60)
    pick.sort(key=lambda r: r["instance_id"])
    out = []
    for r in pick:
        g = ADMG.from_dict(r["graph"])
        if o.is_identifiable(g, [r["x"]], [r["y"]]) != r["identifiable"]:
            raise RuntimeError(f"label mismatch on {r['instance_id']}")
        out.append(dict(r, study_description=study_description(r)))
    write_jsonl(OUT / "nl_instances.jsonl", out)
    by = {}
    for r in out:
        b = by.setdefault(r["family"], {"n": 0, "identifiable": 0})
        b["n"] += 1
        b["identifiable"] += int(r["identifiable"])
    return dict(set="nl", instances=len(out), seed=NL_SEED, by_family=by,
                labels_rechecked=o.stats())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["scale_fresh", "hard", "nl"], required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if args.set == "scale_fresh":
        rep = build_scale_fresh(args.workers)
    elif args.set == "hard":
        rep = build_hard(args.workers)
    else:
        rep = build_nl()
    rep["seconds"] = round(time.perf_counter() - t0, 1)
    (OUT / f"instances__{args.set}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2)[:6000])


if __name__ == "__main__":
    main()
