"""Phase 4 scoring runner. Scoring is expensive; evaluation is cheap.

This script only PRODUCES SCORES and writes them to results/04_scores/. All
metrics are computed separately by report_phase4.py, so the evaluation can be
re-run and revised without paying for inference again.

Conditions:
  published  -- the five published networks (results/03_instances.jsonl)
  scrambled  -- same structure, variable names replaced by V1..Vn (ablation)
  novel      -- hand-authored domains (results/05_novel_instances.jsonl)

Run:
    python src/run_phase4.py --stage baselines --condition published
    python src/run_phase4.py --stage llm --condition published --model Qwen/Qwen2.5-0.5B-Instruct
    python src/run_phase4.py --stage cot --condition published --model ... --subsample 150
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from edge_task import build_edge_items, load_instances, scramble  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCORE_DIR = ROOT / "results" / "04_scores"
SEED = 20260815


def get_items(condition: str, instances_path: Path | None = None) -> list[dict]:
    """Edge items for a condition.

    `instances_path` MUST be passed to reproduce the Table 6 cells. The default
    (`results/03_instances.jsonl`) was overwritten by the option-3 rebuild: the
    original cells were computed on the superseded 600-instance construction
    (2775 edge items), whereas the file now holds the shipped 200-instance build
    (927 items). Scoring one cell against a different instance set than the rest
    of its column silently produces a non-comparable number -- which is exactly
    what happened to the 3B scrambled cell on first run.
    """
    if condition == "novel":
        return build_edge_items(
            load_instances(instances_path
                           or ROOT / "results" / "05_novel_instances.jsonl"))
    items = build_edge_items(load_instances(instances_path))
    if condition == "scrambled":
        return scramble(items, seed=SEED)
    if condition == "published":
        return items
    raise ValueError(condition)


def save(condition: str, scorer: str, items: list[dict], scores: list[float],
         meta: dict, seconds: float) -> Path:
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    safe = scorer.replace("/", "_")
    path = SCORE_DIR / f"{condition}__{safe}.json"
    path.write_text(json.dumps(dict(
        condition=condition, scorer=scorer, meta=meta, seed=SEED,
        seconds=round(seconds, 2),
        item_ids=[it["item_id"] for it in items],
        labels=[it["is_spurious"] for it in items],
        scores=scores,
    ), indent=1), encoding="utf-8")
    print(f"wrote {path}  ({len(scores)} scores, {seconds:.1f}s)")
    return path


def stage_baselines(condition: str, instances_path=None) -> None:
    from scoring import embedding_scorer, random_scorer, structural_scorer_loo

    items = get_items(condition, instances_path)
    print(f"[{condition}] {len(items)} edge items")

    t = time.perf_counter()
    save(condition, "random", items, random_scorer(items, seed=SEED),
         dict(seed=SEED), time.perf_counter() - t)

    t = time.perf_counter()
    save(condition, "structural", items, structural_scorer_loo(items, seed=SEED),
         dict(fit="logistic regression, leave-one-network-out, graph features only"),
         time.perf_counter() - t)

    pins = json.loads((ROOT / "results" / "04_model_pins.json").read_text(encoding="utf-8"))
    emb_id = "sentence-transformers/all-MiniLM-L6-v2"
    rev = pins.get(emb_id, {}).get("revision")
    t = time.perf_counter()
    scores, meta = embedding_scorer(items, emb_id, revision=rev)
    save(condition, "embedding", items, scores, meta, time.perf_counter() - t)


def stage_llm(condition: str, model_id: str, batch_size: int, dtype: str,
              threads: int, instances_path=None) -> None:
    from scoring import LocalLM, llm_binary_scorer

    pins = json.loads((ROOT / "results" / "04_model_pins.json").read_text(encoding="utf-8"))
    if model_id not in pins or "revision" not in pins[model_id]:
        sys.exit(f"{model_id} not pinned; run src/fetch_models.py first")
    items = get_items(condition, instances_path)
    short = model_id.split("/")[-1]
    print(f"[{condition}] {len(items)} items, model {short}", flush=True)

    t0 = time.perf_counter()
    lm = LocalLM(model_id, pins[model_id]["revision"], dtype=dtype, num_threads=threads)
    print(f"  loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    t = time.perf_counter()
    scores, meta = llm_binary_scorer(items, lm, tag=f"{condition}__{short}__binary",
                                     batch_size=batch_size)
    meta["dtype"] = dtype
    meta["threads"] = threads
    save(condition, f"llm_binary__{short}", items, scores, meta, time.perf_counter() - t)


def stage_cot(condition: str, model_id: str, subsample: int, dtype: str,
              threads: int, instances_path=None) -> None:
    """Chain-of-thought on a SUBSAMPLE only. Generation on CPU is the slow path."""
    import random

    from scoring import LocalLM, llm_cot_scorer

    pins = json.loads((ROOT / "results" / "04_model_pins.json").read_text(encoding="utf-8"))
    items = get_items(condition, instances_path)

    # subsample over DISTINCT prompts, stratified by network and label, so the
    # subsample is not dominated by whichever pairs happen to repeat most
    by_key: dict[tuple, list[int]] = {}
    for i, it in enumerate(items):
        by_key.setdefault((it["network"], it["u"], it["v"]), []).append(i)
    keys = sorted(by_key)
    rng = random.Random(SEED)
    strata: dict[tuple, list] = {}
    for k in keys:
        rep = items[by_key[k][0]]
        strata.setdefault((rep["network"], rep["label"]), []).append(k)
    chosen: list = []
    per = max(1, subsample // max(1, len(strata)))
    for s in sorted(strata):
        pool = strata[s]
        rng.shuffle(pool)
        chosen.extend(pool[:per])
    chosen = chosen[:subsample]
    idx = [by_key[k][0] for k in chosen]
    sub_items = [items[i] for i in idx]

    short = model_id.split("/")[-1]
    print(f"[{condition}] CoT subsample {len(sub_items)} distinct prompts "
          f"(of {len(keys)}), model {short}", flush=True)
    lm = LocalLM(model_id, pins[model_id]["revision"], dtype=dtype, num_threads=threads)
    t = time.perf_counter()
    scores, meta = llm_cot_scorer(sub_items, lm, tag=f"{condition}__{short}__cot")
    meta["subsample_size"] = len(sub_items)
    meta["n_distinct_prompts_total"] = len(keys)
    meta["stratified_by"] = "network x label"
    save(condition, f"llm_cot__{short}", sub_items, scores, meta, time.perf_counter() - t)


def _inst(args):
    return Path(args.instances) if args.instances else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["baselines", "llm", "cot"], required=True)
    ap.add_argument("--instances", type=str, default=None,
                    help="instance jsonl to build edge items from; REQUIRED to "
                         "reproduce Table 6 (use results/superseded/03_instances.jsonl)")
    ap.add_argument("--condition", choices=["published", "scrambled", "novel"],
                    required=True)
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dtype", type=str, default="float32")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--subsample", type=int, default=150)
    args = ap.parse_args()

    if args.stage == "baselines":
        stage_baselines(args.condition, _inst(args))
    elif args.stage == "llm":
        if not args.model:
            sys.exit("--model required")
        stage_llm(args.condition, args.model, args.batch_size, args.dtype,
                  args.threads, _inst(args))
    else:
        if not args.model:
            sys.exit("--model required")
        stage_cot(args.condition, args.model, args.subsample, args.dtype,
                  args.threads, _inst(args))


if __name__ == "__main__":
    main()
