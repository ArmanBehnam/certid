"""Phase 4 evaluation: edge-level AUC and instance-level gating.

Two levels, as specified:

  EDGE     ROC-AUC for spurious-vs-real. Threshold-free, so it measures whether
           the domain knowledge is present at all, independent of calibration.
           Read against the label-ambiguity ceiling (results/04_edge_dataset.json),
           not against 1.0.

  INSTANCE gating accuracy, abstention precision/recall, and the false-accept
           rate. The threshold is calibrated LEAVE-ONE-NETWORK-OUT: fit on four
           networks, apply to the held-out fifth, rotate. That both prevents leakage
           and tests whether a threshold transfers across domains.

Bootstrap CIs resample INSTANCES (not edges), because instances are the
independent unit -- edges within an instance share a graph.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------- AUC


def roc_auc(scores: list[float], labels: list[int]) -> float | None:
    """AUC with `spurious` (label 1) as the positive class. Ties count 0.5."""
    import bisect

    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = sorted(s for s, y in zip(scores, labels) if y == 0)
    if not pos or not neg:
        return None
    wins = ties = 0
    for s in pos:
        wins += bisect.bisect_left(neg, s)
        ties += bisect.bisect_right(neg, s) - bisect.bisect_left(neg, s)
    return (wins + 0.5 * ties) / (len(pos) * len(neg))


def bootstrap_ci(values_fn, groups: list, n_boot: int = 2000, seed: int = 20260815,
                 alpha: float = 0.05):
    """Percentile CI resampling `groups` (instances) with replacement."""
    import random

    rng = random.Random(seed)
    n = len(groups)
    if n == 0:
        return (None, None)
    stats = []
    for _ in range(n_boot):
        sample = [groups[rng.randrange(n)] for _ in range(n)]
        v = values_fn(sample)
        if v is not None:
            stats.append(v)
    if not stats:
        return (None, None)
    stats.sort()
    lo = stats[int((alpha / 2) * len(stats))]
    hi = stats[min(len(stats) - 1, int((1 - alpha / 2) * len(stats)))]
    return (round(lo, 4), round(hi, 4))


def edge_auc_with_ci(items: list[dict], scores: list[float], n_boot: int = 2000) -> dict:
    """AUC pooled and per network, with instance-resampled CIs."""
    by_inst: dict[int, list[tuple[float, int]]] = {}
    for it, s in zip(items, scores):
        by_inst.setdefault(it["instance_index"], []).append((s, it["is_spurious"]))
    groups = list(by_inst.values())

    def auc_of(sample_groups):
        sc, lb = [], []
        for g in sample_groups:
            for s, y in g:
                sc.append(s)
                lb.append(y)
        return roc_auc(sc, lb)

    point = auc_of(groups)
    lo, hi = bootstrap_ci(auc_of, groups, n_boot=n_boot)

    per_net = {}
    for net in sorted({it["network"] for it in items}):
        idx = [i for i, it in enumerate(items) if it["network"] == net]
        sub_items = [items[i] for i in idx]
        sub_scores = [scores[i] for i in idx]
        g2: dict[int, list] = {}
        for it, s in zip(sub_items, sub_scores):
            g2.setdefault(it["instance_index"], []).append((s, it["is_spurious"]))
        gg = list(g2.values())
        p = auc_of(gg)
        l2, h2 = bootstrap_ci(auc_of, gg, n_boot=max(500, n_boot // 4))
        per_net[net] = dict(auc=round(p, 4) if p is not None else None,
                            ci=[l2, h2], n_edges=len(sub_items))
    return dict(auc=round(point, 4) if point is not None else None,
                ci=[lo, hi], n_edges=len(items), by_network=per_net)


# ---------------------------------------------------- LOO gating pipeline


def _scores_by_instance(items: list[dict], scores: list[float]) -> dict:
    out: dict[int, dict] = {}
    for it, s in zip(items, scores):
        out.setdefault(it["instance_index"], {})[(it["u"], it["v"])] = s
    return out


def _candidate_thresholds(scores: list[float], max_candidates: int = 120) -> list[float]:
    uniq = sorted(set(scores))
    if len(uniq) < 2:
        return [uniq[0] if uniq else 0.0]
    mids = [(uniq[i] + uniq[i + 1]) / 2 for i in range(len(uniq) - 1)]
    mids = [uniq[0] - 1.0] + mids + [uniq[-1] + 1.0]
    if len(mids) <= max_candidates:
        return mids
    step = len(mids) / max_candidates
    return [mids[int(i * step)] for i in range(max_candidates)]


def loo_gating(instances: list[dict], items: list[dict], scores: list[float],
               n_boot: int = 2000) -> dict:
    """Calibrate the threshold on four networks, evaluate on the fifth, rotate."""
    from gating import gate_all, gating_metrics

    sbi = _scores_by_instance(items, scores)
    nets = sorted({inst["network"] for inst in instances})
    idx_by_net = {n: [i for i, inst in enumerate(instances) if inst["network"] == n]
                  for n in nets}

    all_decisions = []
    per_net = {}
    for held in nets:
        train_idx = [i for n in nets if n != held for i in idx_by_net[n]]
        test_idx = idx_by_net[held]
        train_scores = [s for it, s in zip(items, scores)
                        if it["network"] != held]
        best_t, best_acc = None, -1.0
        for t in _candidate_thresholds(train_scores):
            d = gate_all([instances[i] for i in train_idx],
                         {j: sbi[i] for j, i in enumerate(train_idx)}, t)
            acc = sum(x["correct"] for x in d) / max(1, len(d))
            if acc > best_acc:
                best_acc, best_t = acc, t
        d_test = gate_all([instances[i] for i in test_idx],
                          {j: sbi[i] for j, i in enumerate(test_idx)}, best_t)
        for x, i in zip(d_test, test_idx):
            x["instance_index"] = i
        all_decisions.extend(d_test)
        per_net[held] = dict(threshold=round(best_t, 6),
                             train_accuracy=round(best_acc, 4),
                             **gating_metrics(d_test))

    pooled = gating_metrics(all_decisions)

    def acc_of(sample):
        return sum(x["correct"] for x in sample) / len(sample) if sample else None

    def far_of(sample):
        return (sum(1 for x in sample if x["action"] == "accept"
                    and x["accepted_deletes_real"]) / len(sample)) if sample else None

    pooled["accuracy_ci"] = bootstrap_ci(acc_of, all_decisions, n_boot=n_boot)
    pooled["false_accept_rate_ci"] = bootstrap_ci(far_of, all_decisions, n_boot=n_boot)
    thresholds = [per_net[n]["threshold"] for n in nets]
    pooled["threshold_spread"] = dict(
        min=min(thresholds), max=max(thresholds),
        mean=round(statistics.mean(thresholds), 6),
        stdev=round(statistics.pstdev(thresholds), 6),
    )
    return dict(pooled=pooled, by_network=per_net, decisions=all_decisions)


# ------------------------------------------------------- ranking (secondary)


def ranking_metrics(instances: list[dict], items: list[dict], scores: list[float]) -> dict:
    """Secondary table. Only MIXED instances (some correct and some wrong element)
    can discriminate; the rest score identically under any ordering."""
    sbi = _scores_by_instance(items, scores)
    p1, rr, r3 = [], [], []
    n_mixed = 0
    for i, inst in enumerate(instances):
        fr = inst["frontier"]
        if len(fr) < 2:
            continue
        real = {tuple(sorted(e)) for e in inst["real_edges"]}
        correct = [not any(tuple(sorted(e)) in real for e in elem) for elem in fr]
        if not (any(correct) and not all(correct)):
            continue
        n_mixed += 1
        es = sbi[i]
        # rank elements by their weakest edge, same rule the gate uses
        order = sorted(range(len(fr)),
                       key=lambda j: min(es[tuple(sorted(e))] for e in fr[j]),
                       reverse=True)
        ranked = [correct[j] for j in order]
        p1.append(1.0 if ranked[0] else 0.0)
        first = next((r + 1 for r, c in enumerate(ranked) if c), None)
        rr.append(1.0 / first if first else 0.0)
        r3.append(1.0 if any(ranked[:3]) else 0.0)
    return dict(
        n_discriminative_instances=n_mixed,
        precision_at_1=round(statistics.mean(p1), 4) if p1 else None,
        mrr=round(statistics.mean(rr), 4) if rr else None,
        recall_at_3=round(statistics.mean(r3), 4) if r3 else None,
        p_at_1_ci=bootstrap_ci(
            lambda s: statistics.mean(s) if s else None, p1, n_boot=2000),
    )


def load_items(path: Path | None = None) -> list[dict]:
    path = path or ROOT / "results" / "04_edge_items.jsonl"
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
